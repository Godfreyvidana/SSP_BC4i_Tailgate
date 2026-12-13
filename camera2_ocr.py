# -*- coding: utf-8 -*-
"""
camera2_ocr.py  â  Panel Vision  |  Vidana Consulting Pvt Ltd
==============================================================
Camera-2 serial number pipeline.

Flow
ââââ
 1. SSP_TAILGATE_SERIAL.pt runs on EVERY incoming Camera-2 frame (always-on).
 2. When serial class is detected â green bbox drawn for UI via
    get_annotated_frame().  No detection â clean frame, no overlay.
 3. Capture slots (Ã3) filled only when YOLO returns a real detection
    and the crop passes minimum sharpness.  NO fixed-ROI fallback.
 4. 3 unannotated raw frames + crops saved to panel folder.
 5. Full preprocessing pipeline (CLAHE, blackhat, tophat, bilateralâ¦)
    applied to each crop â EasyOCR â voting â serial.
 6. Confirmed serial written to serial_ocr_result.txt and PDF.

GPU/CPU backend
âââââââââââââââ
 SSP_TAILGATE_SERIAL.pt uses PyTorch on CUDA GPU (automatic fallback to CPU).
 app_vision.py also uses GPU/CPU for SSP_TAILGATE_SEQ_PLANT2-V1.pt.
 No Hailo hardware required.
"""

print("\n" + "="*62)
print(">>> [SYSTEM] Camera2OCR v3.2 (ROUND_ROBIN + YOLO-only) <<<")
print("="*62 + "\n")

import os
import sys
import re
import shutil
import json
import concurrent.futures

def _get_app_config() -> dict:
    cfg_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")
    if os.path.isfile(cfg_file):
        try:
            with open(cfg_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            pass
    return {}

# FIX: CPU threads for PaddleOCR and PyTorch from config.json (Option 3)
_cfg_init = _get_app_config()
_cpu_threads = str(_cfg_init.get('ocr_cpu_threads', 4))
os.environ['OMP_NUM_THREADS']        = _cpu_threads
os.environ['OPENBLAS_NUM_THREADS']   = _cpu_threads
os.environ['MKL_NUM_THREADS']        = _cpu_threads
os.environ['VECLIB_MAXIMUM_THREADS'] = _cpu_threads
os.environ['NUMEXPR_NUM_THREADS']    = _cpu_threads

FFMPEG_BIN = shutil.which('ffmpeg') or (r'C:\ffmpeg\bin\ffmpeg.exe' if os.path.isfile(r'C:\ffmpeg\bin\ffmpeg.exe') else 'ffmpeg')

import cv2
import socket
from urllib.parse import urlparse
import threading
import time
import subprocess
import platform
import numpy as np
import select
from datetime import datetime
from collections import Counter
import queue as _queue_mod

# ââ Serial number correction maps (from video_test_03_cv2.py) ââ
import string as _string

_REPL_DIGITS = {
    '/':'7', '|':'1', 'I':'1', 'i':'1',
    ' ':'_', 'J':'1', ':':'_', '*':'_', ';':'_',
}
_REPL_CHAR = {'4':'A', '^':'A', 'a':'A', '8':'B'}

def _get_extra_ocr_settings():
    """Load timing & voting quorum for model/Screw_Hardness OCR from config.json."""
    cfg = _get_app_config()
    try:
        win_secs = max(0.2, float(cfg.get("extra_ocr_capture_window_secs", 2.5)))
    except Exception:
        win_secs = 2.5
    try:
        interval_secs = max(0.05, float(cfg.get("extra_ocr_sample_interval_secs", 0.25)))
    except Exception:
        interval_secs = 0.25
    try:
        cand_count = max(1, int(cfg.get("extra_ocr_candidate_count", 5)))
    except Exception:
        cand_count = 5
    try:
        min_votes = max(1, int(cfg.get("extra_ocr_min_votes", 3)))
    except Exception:
        min_votes = 3
    return win_secs, interval_secs, cand_count, min_votes


def _get_side_switch_settings() -> tuple[float, float]:
    """Load Right->Left transition absence & cooldown timings from config.json."""
    cfg = _get_app_config()
    try:
        absence_secs = max(0.2, float(cfg.get("side_switch_absence_secs", 0.8)))
    except Exception:
        absence_secs = 0.8
    try:
        cooldown_secs = max(0.2, float(cfg.get("side_switch_cooldown_secs", 1.5)))
    except Exception:
        cooldown_secs = 1.5
    return absence_secs, cooldown_secs


_MODEL_QXI_3CH_RE = re.compile(r'^[OQ0][XK][I1L]$')
_MODEL_QXI_2CH_RE = re.compile(r'^[OQ]X$')
_HARDNESS_NUM_RE = re.compile(r'^\d+(?:\.\d+)?$')


def _rotate_crop_deg(img_bgr: np.ndarray, base_rot: int = 0, tilt_deg: float = 0.0) -> np.ndarray:
    """Rotate a crop by 0/90/180/270 plus optional small tilt angle using border replication."""
    out = img_bgr
    if base_rot == 180:
        out = cv2.rotate(out, cv2.ROTATE_180)
    elif base_rot == 90:
        out = cv2.rotate(out, cv2.ROTATE_90_CLOCKWISE)
    elif base_rot == 270:
        out = cv2.rotate(out, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if abs(tilt_deg) > 0.1:
        h, w = out.shape[:2]
        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), tilt_deg, 1.0)
        out = cv2.warpAffine(out, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)
    return out


def _enhance_extra_crop_clahe(img_bgr: np.ndarray) -> np.ndarray:
    """Return 3-channel CLAHE + unsharp-masked image for embossed metal markings."""
    gray_ex = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    clahe_ex = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(6, 6)).apply(gray_ex)
    blur_ex = cv2.GaussianBlur(clahe_ex, (0, 0), 1.3)
    shp_ex = np.clip(cv2.addWeighted(clahe_ex, 2.0, blur_ex, -1.0, 0), 0, 255).astype(np.uint8)
    return cv2.cvtColor(shp_ex, cv2.COLOR_GRAY2BGR)


def normalize_ocr_field_value(field_key: str, txt: str) -> str:
    """Normalize extracted OCR values for 'model' (incl. RTL/180 QXI->QXI) and 'Screw_Hardness' (b/d/e/o->8)."""
    cleaned = re.sub(r'\s+', ' ', str(txt or '')).strip().strip("'`\"|:")
    if not cleaned:
        return ''
    fk_low = str(field_key or '').strip().lower()
    if fk_low == 'model':
        compact = re.sub(r'[^A-Za-z0-9]', '', cleaned).upper()
        if not compact:
            return ''
        # Metal hinge stamps appear reversed RTL ('IXQ'/'IXO') or rotated 180 deg ('QXI'/'OXI'/'QX'/'OX')
        rev = compact[::-1]
        for s in (compact, rev):
            if _MODEL_QXI_3CH_RE.fullmatch(s):
                return 'QXI'
        for s in (compact, rev):
            if _MODEL_QXI_2CH_RE.fullmatch(s):
                return 'QXI'
        return cleaned.upper()
    if fk_low in ('screw_hardness', 'screw-hardness'):
        cleaned = re.sub(r'^[^\w.]+|[^\w.]+$', '', cleaned)
        cleaned = re.sub(r'[bBdDeEoO]', '8', cleaned)
        cleaned = cleaned.strip('.')
        if cleaned == '0':
            return '8'
        return cleaned
    return cleaned


def extract_extra_field_from_crop(
    field_name: str,
    crp: np.ndarray,
    ocr_fn,
    idx: int = 1,
    save_debug: bool = True,
    crop_prefix: str = "",
) -> tuple[str, float]:
    """Run multi-orientation/RTL OCR with tiered early exit for 'model' and 'Screw_Hardness'."""
    if crp is None or crp.size == 0:
        return '', 0.0
    ch, cw = crp.shape[:2]
    inp = cv2.resize(crp, (cw * 2, ch * 2), interpolation=cv2.INTER_CUBIC) if ch < 40 else crp
    lbl_prefix = crop_prefix or field_name
    if save_debug:
        _save_temp_extra_crop(f"{lbl_prefix}_c{idx}_raw", inp)

    shp_ex = _enhance_extra_crop_clahe(inp)
    if save_debug:
        _save_temp_extra_crop(f"{lbl_prefix}_c{idx}_enh", shp_ex)

    ih, iw = inp.shape[:2]
    fk_low = str(field_name or '').strip().lower()

    if fk_low == 'model':
        ctr_sub = inp[int(ih * 0.28):int(ih * 0.76), int(iw * 0.25):int(iw * 0.78)]
        ctr_inp = (
            cv2.resize(ctr_sub, (ctr_sub.shape[1] * 2, ctr_sub.shape[0] * 2), interpolation=cv2.INTER_CUBIC)
            if (ctr_sub.size > 0 and min(ctr_sub.shape[:2]) < 140)
            else ctr_sub
        )
        probes = [
            (inp, 0, 0.0),
            (inp, 180, 0.0),
            (inp, 180, 6.0),
            (inp, 180, -6.0),
            (shp_ex, 180, 0.0),
            (shp_ex, 180, 6.0),
            (shp_ex, 180, -6.0),
            (shp_ex, 0, 0.0),
        ]
        if ctr_inp is not None and ctr_inp.size > 0:
            probes.extend([(ctr_inp, 180, 0.0), (ctr_inp, 0, 0.0)])

        best_txt, best_sc, best_rank = '', 0.0, (-1, -1, -1, 0.0)
        for base_img, brot, tdeg in probes:
            cand_img = _rotate_crop_deg(base_img, brot, tdeg)
            res = ocr_fn(cand_img)
            raw_txt = (res[3] if len(res) > 3 else res[0]) or res[0]
            sc = float(res[1]) if len(res) > 1 else 0.0
            norm_txt = normalize_ocr_field_value(field_name, raw_txt)
            norm_compact = re.sub(r'[^A-Za-z0-9]', '', norm_txt)
            raw_compact = re.sub(r'[^A-Za-z0-9]', '', str(raw_txt or ''))
            if len(norm_compact) < 2:
                continue
            is_qxi = 1 if norm_txt == 'QXI' else 0
            raw_3plus = 1 if len(raw_compact) >= 3 else 0
            norm_3plus = 1 if len(norm_compact) >= 3 else 0
            rank = (raw_3plus, norm_3plus, is_qxi, sc)
            if rank > best_rank:
                best_txt, best_sc, best_rank = norm_txt, sc, rank
            # Fast early exit on strong full read (>=3 raw chars like OXI, IXO, QXI, SU2I)
            # or unambiguous QXI match after checking raw@0/raw@180
            if raw_3plus and (sc >= 0.50 or (is_qxi and sc >= 0.45)):
                return norm_txt, sc
            if is_qxi and sc >= 0.56 and base_img is not inp:
                return norm_txt, sc
        return best_txt, best_sc

    # Screw_Hardness / bolt-head stamps: test upright, 180/90/270 rotations, and inner bolt core
    core_sub = inp[int(ih * 0.26):int(ih * 0.74), int(iw * 0.26):int(iw * 0.74)]
    core_inp = (
        cv2.resize(core_sub, (int(core_sub.shape[1] * 2.5), int(core_sub.shape[0] * 2.5)), interpolation=cv2.INTER_CUBIC)
        if (core_sub.size > 0 and min(core_sub.shape[:2]) < 120)
        else core_sub
    )
    probes = [
        (inp, 0, 0.0),
        (inp, 180, 0.0),
        (shp_ex, 180, 0.0),
        (shp_ex, 0, 0.0),
        (inp, 90, 0.0),
        (inp, 270, 0.0),
    ]
    if core_inp is not None and core_inp.size > 0:
        core_shp = _enhance_extra_crop_clahe(core_inp)
        probes.extend([
            (core_inp, 180, 0.0),
            (core_shp, 180, 0.0),
            (core_inp, 90, 0.0),
            (core_inp, 270, 0.0),
            (core_inp, 0, 0.0),
        ])

    best_txt, best_sc, best_rank = '', 0.0, (-1, 0.0)
    for base_img, brot, tdeg in probes:
        cand_img = _rotate_crop_deg(base_img, brot, tdeg)
        res = ocr_fn(cand_img)
        raw_txt = (res[3] if len(res) > 3 else res[0]) or res[0]
        sc = float(res[1]) if len(res) > 1 else 0.0
        norm_txt = normalize_ocr_field_value(field_name, raw_txt)
        if not norm_txt or not any(c.isalnum() for c in norm_txt):
            continue
        is_num = 1 if _HARDNESS_NUM_RE.fullmatch(norm_txt) else 0
        rank = (is_num, sc)
        if rank > best_rank:
            best_txt, best_sc, best_rank = norm_txt, sc, rank
        if is_num and sc >= 0.38:
            return norm_txt, sc
    return best_txt, best_sc


def _apply_corrections(s: str):
    """Exact port of reference validate_serial_strict() + correct_serial()."""
    if len(s) not in (6, 10):
        return None

    # ââ Extract positions based on format ââââââââââââââââââââ
    if len(s) == 6:
        day_s, letter_s, code_s = s[0:2], s[2], s[3:6]
    else:  # 10-char
        # Default: DD + MMYY (skip) + Letter + 3digits
        day_s, letter_s, code_s = s[0:2], s[6], s[7:10]

    # ââ Digit corrections for day and code âââââââââââââââââââ
    def fix_digits(t):
        return (t.replace('l','1').replace('L','1')
                 .replace('i','1').replace('I','1')
                 .replace('O','0').replace('o','0')
                 .replace('/','7').replace('|','1').replace('A','4').replace('a','4'))

    day_s  = fix_digits(day_s.upper())
    code_s = fix_digits(code_s.upper())

    # ââ Validate day (01-31) ââââââââââââââââââââââââââââââââââ
    try:
        day_int = int(day_s)
        if not (1 <= day_int <= 31): return None
    except ValueError: return None

    # ââ Validate code (3 digits) ââââââââââââââââââââââââââââââ
    if not (code_s.isdigit() and len(code_s) == 3): return None

    # ââ Letter corrections (exact from reference) âââââââââââââ
    letter_s = letter_s.upper()
    if   letter_s == '4':            letter_s = 'A'
    elif letter_s in ('3', '8'):     letter_s = 'B'
    elif letter_s == '^':            letter_s = 'A'
    elif letter_s == 'O':            letter_s = 'A'
    elif letter_s == 'a':            letter_s = 'A'
    if letter_s not in _string.ascii_uppercase:
        return None

    if len(s) == 10 and s[2:6].isdigit():
        mm_val = int(s[2:4])
        if 1 <= mm_val <= 12:
            return day_s + s[2:6] + letter_s + code_s

    # ââ Build final 10-char serial with system month/year âââââ
    from datetime import datetime as _dt
    _now = _dt.now()
    mm = f'{_now.month:02d}'
    yy = f'{_now.year % 100:02d}'
    return day_s + mm + yy + letter_s + code_s

def _correct_serial(raw: str):
    """
    Clean OCR noise then extract valid 9digit+1letter serial.
    Handles: embedded spaces/punctuation, 1-2 extra chars at start/end.
    Ported from video_test_03_cv2.py â proven working on Pi.
    """
    s = raw.strip().strip("'`\"")
    for k, v in _REPL_DIGITS.items():
        s = s.replace(k, v)
    s = re.sub(r'[^A-Za-z0-9]', '', s)
    if not (9 <= len(s) <= 12):
        return None
    if len(s) == 10:
        return _apply_corrections(s)
    if len(s) == 11:
        return _apply_corrections(s[1:]) or _apply_corrections(s[:-1])
    if len(s) == 12:
        return (_apply_corrections(s[2:]) or _apply_corrections(s[:-2]) or
                _apply_corrections(s[1:-1]))
    return None


def _normalize_serial_candidate(raw: str, score: float = 0.0):
    """Try strict serial correction first, then accept clean alphanumeric serials."""
    strict = _correct_serial(raw)
    if strict:
        return strict
    cleaned = re.sub(r'[^A-Za-z0-9\-]', '', str(raw or '')).strip('-').upper()
    if len(cleaned) >= 5 and any(c.isdigit() for c in cleaned) and score >= 0.35:
        return cleaned
    return None

# â”€â”€ OCR engines â€” EasyOCR only â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# -- OCR engines -- MICROSERVICE MODE -------------------------------------------
# PaddleOCR now runs in a SEPARATE PROCESS (ocr_service.py, port 5001).
# camera2_ocr.py sends crops via HTTP POST to that service.
# This eliminates GIL contention so the live video feed NEVER freezes
# while OCR is running.
# -------------------------------------------------------------------------------
_TESSERACT_OK = False
_PADDLE_OK    = False   # Disabled: PaddleOCR moved to ocr_service.py (port 5001)

OCR_SERVICE_URL = "http://127.0.0.1:5001"   # microservice base URL

try:
    import requests as _requests_mod
    _REQUESTS_OK = True
    print("[CAM2] requests library OK -- OCR microservice mode active (port 5001)")
except ImportError:
    _REQUESTS_OK = False
    print("[CAM2] WARNING: requests not installed -- OCR microservice unavailable")


# ═══════════════════════════════════════════════════════════════════════════
# TEMPORARY DEBUG CROP SAVING (model & Screw_Hardness only — remove later)
# ═══════════════════════════════════════════════════════════════════════════
TEMP_SAVE_EXTRA_OCR_CROPS = True
TEMP_OCR_CROP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "temp_ocr_crops")
_temp_crop_counter = 0
_temp_crop_lock = threading.Lock()


def _save_temp_extra_crop(label: str, img_bgr):
    """TEMPORARY: Save model / Screw_Hardness crops sent to OCR into temp_ocr_crops/."""
    global _temp_crop_counter
    if not TEMP_SAVE_EXTRA_OCR_CROPS or img_bgr is None or getattr(img_bgr, 'size', 0) == 0:
        return
    try:
        os.makedirs(TEMP_OCR_CROP_DIR, exist_ok=True)
        safe_lbl = re.sub(r'[^A-Za-z0-9_-]', '_', str(label or 'crop'))
        with _temp_crop_lock:
            _temp_crop_counter += 1
            idx = _temp_crop_counter
            files = sorted(
                (os.path.join(TEMP_OCR_CROP_DIR, f) for f in os.listdir(TEMP_OCR_CROP_DIR) if f.endswith('.jpg')),
                key=os.path.getmtime,
            )
            for old_f in files[:-199]:
                try:
                    os.remove(old_f)
                except Exception:
                    pass
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        out_path = os.path.join(TEMP_OCR_CROP_DIR, f"{ts}_{idx:04d}_{safe_lbl}.jpg")
        cv2.imwrite(out_path, img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
    except Exception as _te:
        print(f"[TEMP-CROP] Save warning ({label}): {_te}", flush=True)
# ═══ END TEMPORARY DEBUG CROP SAVING ═══════════════════════════════════════


_local_paddle_lock = threading.Lock()
_local_paddle_reader = None


def _run_local_paddle_fallback(img_bgr, include_spaced: bool = False) -> tuple:
    """Fallback in-process PaddleOCR if port 5001 microservice is unreachable."""
    global _local_paddle_reader
    empty = ('', 0.0, None, '') if include_spaced else ('', 0.0, None)
    try:
        with _local_paddle_lock:
            if _local_paddle_reader is None:
                from paddleocr import PaddleOCR
                cfg = _get_app_config()
                _local_paddle_reader = PaddleOCR(
                    use_doc_orientation_classify=bool(cfg.get("ocr_use_doc_orientation", False)),
                    use_doc_unwarping=bool(cfg.get("ocr_use_doc_unwarping", False)),
                    use_textline_orientation=bool(cfg.get("ocr_use_textline_orientation", False)),
                    enable_mkldnn=bool(cfg.get("ocr_enable_mkldnn", False)),
                    lang='en',
                    ocr_version='PP-OCRv4',
                    device='cpu',
                )
                print("[CAM2] Initialized local in-process PaddleOCR fallback", flush=True)
            reader = _local_paddle_reader
            h, w = img_bgr.shape[:2]
            det_inp = cv2.copyMakeBorder(img_bgr, 18, 18, 18, 18, cv2.BORDER_REPLICATE) if min(h, w) < 120 else img_bgr
            res = reader.ocr(det_inp)
            first = res[0] if (res and isinstance(res, list) and res[0]) else None
            if not first:
                res_rec = reader.ocr(img_bgr, det=False, cls=False)
                first = res_rec[0] if (res_rec and isinstance(res_rec, list) and res_rec[0]) else None
        if not first:
            return empty
        texts, scores = [], []
        if hasattr(first, 'get') or isinstance(first, dict):
            texts = first.get('rec_texts', [])
            scores = first.get('rec_scores', [])
        elif isinstance(first, list):
            for line in first:
                if isinstance(line, (tuple, list)) and len(line) == 2 and isinstance(line[1], (tuple, list)) and len(line[1]) >= 2:
                    texts.append(str(line[1][0]).strip())
                    scores.append(float(line[1][1]))
                elif isinstance(line, (tuple, list)) and len(line) == 2 and isinstance(line[0], str):
                    texts.append(str(line[0]).strip())
                    scores.append(float(line[1]))
        accepted = [str(t).strip() for t, s in zip(texts, scores) if float(s) >= 0.15 and str(t).strip()]
        rt = ''.join(accepted)
        rts = ' '.join(accepted)
        sc = max((float(s) for s in scores), default=0.0)
        sn = _normalize_serial_candidate(rt, sc) if rt else None
        return (rt, sc, sn, rts) if include_spaced else (rt, sc, sn)
    except Exception as e:
        print(f"[CAM2] Local PaddleOCR fallback failed: {e}", flush=True)
        return empty


def _call_ocr_service(img_bgr, include_spaced: bool = False, is_running_fn=None) -> tuple:
    """POST a BGR numpy crop to ocr_service.py (retries warmup 503, falls back locally on offline)."""
    empty = ('', 0.0, None, '') if include_spaced else ('', 0.0, None)
    if not _REQUESTS_OK:
        return _run_local_paddle_fallback(img_bgr, include_spaced=include_spaced)
    try:
        ok, buf = cv2.imencode('.jpg', img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            return empty
        img_bytes = buf.tobytes()
        for attempt in range(20):
            if is_running_fn and not is_running_fn():
                return empty
            resp = _requests_mod.post(
                OCR_SERVICE_URL + "/ocr",
                files={"image": ("crop.jpg", img_bytes, "image/jpeg")},
                timeout=10,
            )
            if resp.status_code == 200:
                data = resp.json()
                rt = data.get("raw_text", "")
                sc = float(data.get("score", 0.0))
                sn = data.get("serial", None)
                if not sn and rt:
                    sn = _normalize_serial_candidate(rt, sc)
                if include_spaced:
                    rts = data.get("raw_text_spaced") or rt
                    return (rt, sc, sn, rts)
                return (rt, sc, sn)
            if resp.status_code == 503:
                if attempt == 0:
                    print("[CAM2] OCR service still loading (503) — waiting for readiness...", flush=True)
                time.sleep(1.0)
                continue
            print(f"[CAM2] OCR service HTTP {resp.status_code}", flush=True)
            return empty
        return empty
    except _requests_mod.exceptions.ConnectionError:
        print(
            "[CAM2] WARNING: OCR service unreachable (port 5001) — using local PaddleOCR fallback",
            flush=True,
        )
        return _run_local_paddle_fallback(img_bgr, include_spaced=include_spaced)
    except Exception as e:
        print(f"[CAM2] WARNING: OCR service call failed: {e}", flush=True)
        return empty

# â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• 
#  SHARPNESS SCORING
# â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• â• 

def sharpness_score(img: np.ndarray) -> float:
    """Laplacian variance â higher = sharper."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


# âââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââ
#  REMOVED: SerialHailoDetector (Hailo HEF runtime removed).
#  GPU build uses SerialYOLODetector (PyTorch/Ultralytics) below.
# âââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââ

class SerialHailoDetector:
    """
    STUB â Hailo runtime removed. This class is never instantiated.
    Camera2OCR uses SerialYOLODetector (PyTorch GPU/CPU) exclusively.
    """
    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "Hailo runtime removed â use SerialYOLODetector (GPU/CPU)"
        )


# âââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââ
#  PREPROCESSING  â  grey panel + engraved text
# âââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââ

def preprocess_engraved_metal(roi_bgr: np.ndarray,
                               save_dir: str = None) -> list:
    """
    Reduced high-value variants for engraved text on grey metal to save CPU.
    EasyOCR variants : continuous greyscale (CNN-friendly).
    Upscaled minimally (â¥2Ã) to balance accuracy and CPU cost.
    """
    gray = (cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
            if roi_bgr.ndim == 3 else roi_bgr.copy())
    h, w  = gray.shape
    # Upscale moderately (min 2Ã). Keeps OCR-friendly resolution
    # while avoiding very large upscales on Pi-class CPUs.
    scale = max(2.0, min(1280 / max(w, 1), 3.0))
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    cg    = clahe.apply(gray)
    v     = []

    def up(img):
        return cv2.resize(img, None, fx=scale, fy=scale,
                          interpolation=cv2.INTER_CUBIC)

    # 1 â CLAHE + adaptive threshold
    adapt = cv2.adaptiveThreshold(
        cg, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 31, 4)
    adapt = cv2.morphologyEx(
        adapt, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (2,2)))
    v1 = up(adapt)
    v += [("clahe_adapt", v1)]

    # 2 â Blackhat: dark engravings
    kb = cv2.getStructuringElement(cv2.MORPH_RECT, (25,7))
    bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kb)
    bh = cv2.normalize(bh, None, 0, 255, cv2.NORM_MINMAX)
    _,bh = cv2.threshold(bh, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    v.append(("blackhat", up(bh)))

    # 3 â Tophat: light ridges
    th = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kb)
    th = cv2.normalize(th, None, 0, 255, cv2.NORM_MINMAX)
    _,th = cv2.threshold(th, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    v.append(("tophat", up(th)))

    # 4 â Sharpening + CLAHE
    blur = cv2.GaussianBlur(gray, (0,0), 2.0)
    shp  = np.clip(cv2.addWeighted(gray,2.5,blur,-1.5,0),0,255).astype(np.uint8)
    shp  = clahe.apply(shp)
    v4   = up(shp)
    v += [("sharp_clahe", v4), ("sharp_clahe_inv", cv2.bitwise_not(v4))]

    # 5 â Morphological gradient
    kg  = cv2.getStructuringElement(cv2.MORPH_RECT, (3,3))
    grd = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, kg)
    grd = clahe.apply(grd)
    _,grd = cv2.threshold(grd,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    v.append(("gradient", up(grd)))

    # 6 â Histogram equalization + 2D enhancement filter  [EasyOCR]
    heq = cv2.equalizeHist(gray)
    k2d = np.array([[-1,-1,-1,-1,-1],
                    [-1, 2, 2, 2,-1],
                    [-1, 2, 8, 2,-1],
                    [-1, 2, 2, 2,-1],
                    [-1,-1,-1,-1,-1]], dtype=np.float32) / 8.0
    flt = np.clip(cv2.filter2D(heq,-1,k2d),0,255).astype(np.uint8)
    v.append(("heq_2d_filter", up(flt)))

    # --- Additional variants: Otsu binarization on upscaled image
    up_orig = up(gray)
    # simple Otsu on upscaled original
    _, otsu = cv2.threshold(up_orig, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    v.append(("orig_otsu", otsu))

    # 2D filter then Otsu
    filt2d_up = cv2.filter2D(up_orig, -1, k2d)
    _, otsu2 = cv2.threshold(filt2d_up, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    v.append(("2d_otsu", otsu2))

    # 7 â Bilateral filter + CLAHE  [EasyOCR]
    bil = cv2.bilateralFilter(gray, d=9, sigmaColor=75, sigmaSpace=75)
    v.append(("bilateral_clahe", up(clahe.apply(bil))))

    # GPU: use all variants; Pi/CPU: 3 fastest
    _ALL = ("clahe_adapt","blackhat","tophat","sharp_clahe",
            "sharp_clahe_inv","gradient","heq_2d_filter","2d_otsu","bilateral_clahe")
    _CPU = ("clahe_adapt","heq_2d_filter","2d_otsu")
    try:
        import torch as _t; _keep = _ALL if _t.cuda.is_available() else _CPU
    except Exception:
        _keep = _CPU
    v = [(lbl, img) for (lbl, img) in v if lbl in _keep]

    if save_dir:
        try:
            os.makedirs(save_dir, exist_ok=True)
            for label, img in v:
                cv2.imwrite(os.path.join(save_dir, f"pp_{label}.jpg"), img)
        except Exception:
            pass
    return v


# âââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââ
#  HWACCEL DETECTION â detects NVIDIA (Z440) or ARM (Pi) at startup
# âââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââ

def _detect_ffmpeg_hwaccel():
    """
    Returns 'nvidia' | 'v4l2m2m' | 'software'.
    - nvidia   â NVIDIA GPU (Z440/workstation): use h264_cuvid
    - v4l2m2m  â Raspberry Pi ARM:             use v4l2m2m
    - software â everything else:              pure libavcodec
    """
    try:
        r   = subprocess.run([FFMPEG_BIN, '-hwaccels'],
                             capture_output=True, text=True, timeout=4)
        out = r.stdout.lower()
        is_arm = ('arm' in platform.machine().lower() or
                  'aarch' in platform.machine().lower())
        has_cuda  = 'cuda'     in out or 'cuvid' in out
        has_v4l2  = 'v4l2m2m' in out

        if has_cuda and not is_arm:
            print('[HWACCEL] NVIDIA GPU detected â h264_cuvid â')
            return 'nvidia'
        if is_arm and has_v4l2:
            print('[HWACCEL] ARM Pi detected â v4l2m2m (software-safe flags)')
            return 'v4l2m2m'
    except Exception as e:
        print(f'[HWACCEL] probe failed ({e})')
    print('[HWACCEL] Software decode (libavcodec)')
    return 'software'

_HW_TYPE = _detect_ffmpeg_hwaccel()


def _ffmpeg_hw_prefix():
    """
    Returns list of FFmpeg flags to insert BEFORE -i.
    NVIDIA â h264_cuvid (GPU decode, CPU-memory output â vf works fine).
    ARM    â software decode (v4l2m2m caused NV12 colour errors on Pi).
    Other  â software decode.
    """
    if _HW_TYPE == 'nvidia':
        # h264_cuvid: GPU H264 decode, output in regular YUV420P system RAM
        # so downstream software vf filters (scale, format=bgr24) work correctly.
        return ['-hwaccel', 'cuvid', '-c:v', 'h264_cuvid']
    return []   # software decode for ARM and all other platforms


# âââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââ
#  SERIAL YOLO DETECTOR  â replaces SerialHailoDetector on Z440 GPU
# âââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââ

class SerialYOLODetector:
    """
    Drop-in replacement for SerialHailoDetector.
    Uses SSP_TAILGATE_SEQ_PLANT2-V1.pt (ultralytics YOLOv8) on CUDA GPU (Z440/workstation)
    or CPU as fallback.  Filters detections to 'serial_number' class only.

    Interface is identical to SerialHailoDetector:
      detector.detect(frame_bgr) â [(x1,y1,x2,y2,conf)]
      detector.annotate(frame, det, label) â annotated frame
    """

    CROP_PAD_PX        = 30
    EXTRA_CROP_PAD_PX  = 18
    SERIAL_CLASS_NAMES = {
        0: 'Screw_Hardness',
        1: 'bc4i-serial',
        2: 'model',
    }
    SERIAL_CLASS_KEY   = 'bc4i-serial'
    HARDNESS_CLASS_KEY = 'Screw_Hardness'
    MODEL_CLASS_KEY    = 'model'
    _DET_COLORS = {
        'bc4i-serial':    (0, 140, 0),
        'Screw_Hardness': (0, 180, 255),
        'model':          (220, 80, 200),
    }
    CONF_THRESHOLD = 0.10

    def __init__(self, pt_path: str):
        from ultralytics import YOLO
        import torch

        self._device = 'cuda:0' if self._cuda_usable() else 'cpu'
        self.model   = YOLO(pt_path)
        if self._device != 'cpu':
            try:
                self.model.to(self._device)
                print(f"[CAM2-YOLO] YOLO model moved to {self._device} (model.device={self.model.device})")
            except Exception as e:
                print(f"[CAM2-YOLO] Failed moving model to {self._device}: {e}. Falling back to CPU.")
                self._device = 'cpu'

        try:
            self.model.predict(
                source=__import__('numpy').zeros((640, 640, 3), dtype='uint8'),
                device=self._device, verbose=False)
        except Exception as e:
            if self._device != 'cpu':
                print(f"[CAM2-YOLO] CUDA warmup failed: {e}. Falling back to CPU.")
                self._device = 'cpu'
                try:
                    self.model.to('cpu')
                except Exception:
                    pass
                self.model.predict(
                    source=__import__('numpy').zeros((640, 640, 3), dtype='uint8'),
                    device='cpu', verbose=False)
            else:
                raise

        print(f'[CAM2-YOLO] SerialYOLODetector ready '
              f'device={self._device}  model={pt_path}  â')

    @staticmethod
    def _cuda_usable():
        import torch
        if not torch.cuda.is_available():
            return False
        try:
            torch.zeros(1, device='cuda:0')
            return True
        except Exception as e:
            print(f'[CAM2-YOLO] CUDA available but unusable: {e}')
            return False

    @classmethod
    def _canonical_class(cls, cls_id: int, cls_name: str):
        """Map SSP_BC4I_serial.pt outputs strictly to canonical class names."""
        raw = str(cls_name or '').strip().lower()
        if raw == 'bc4i-serial':
            return cls.SERIAL_CLASS_KEY
        if raw in ('screw_hardness', 'screw-hardness', 'screw hardness'):
            return cls.HARDNESS_CLASS_KEY
        if raw == 'model':
            return cls.MODEL_CLASS_KEY
        if not raw:
            return cls.SERIAL_CLASS_NAMES.get(cls_id)
        return None

    def detect_all(self, frame_bgr):
        """
        Run YOLOv8 inference and return detections grouped by canonical class:
        {'bc4i-serial': [...], 'Screw_Hardness': [...], 'model': [...], 'all': [...]}.
        """
        grouped = {
            self.SERIAL_CLASS_KEY: [],
            self.HARDNESS_CLASS_KEY: [],
            self.MODEL_CLASS_KEY: [],
            'all': [],
        }
        try:
            results = self.model.predict(
                source=frame_bgr,
                device=self._device,
                imgsz=448,
                conf=self.CONF_THRESHOLD,
                verbose=False)
            if results and len(results[0].boxes) > 0:
                names = results[0].names or self.SERIAL_CLASS_NAMES
                for box in results[0].boxes:
                    cls_id = int(box.cls[0])
                    cls_name = names.get(cls_id, self.SERIAL_CLASS_NAMES.get(cls_id, ''))
                    if not hasattr(self, '_logged_class_names'):
                        print(f'[CAM2-YOLO] First detection: cls_id={cls_id}, cls_name="{cls_name}"')
                        print(f'[CAM2-YOLO] All classes map: {names}')
                        self._logged_class_names = True

                    canon = self._canonical_class(cls_id, cls_name)
                    if canon is None:
                        continue
                    x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].cpu().numpy())
                    conf = float(box.conf[0].cpu().numpy())
                    grouped[canon].append((x1, y1, x2, y2, conf))
                    grouped['all'].append((x1, y1, x2, y2, conf, canon))
                    if canon == self.SERIAL_CLASS_KEY and not hasattr(self, '_serial_det_logged'):
                        print(f'[CAM2-YOLO] Serial detection accepted: "{cls_name}" (conf={conf:.2f})')
                        self._serial_det_logged = True

            for key in (self.SERIAL_CLASS_KEY, self.HARDNESS_CLASS_KEY, self.MODEL_CLASS_KEY):
                grouped[key].sort(key=lambda d: d[4], reverse=True)
            grouped['all'].sort(key=lambda d: d[4], reverse=True)
            return grouped
        except Exception as e:
            print(f'[CAM2-YOLO] detect_all() error: {e}')
            return grouped

    def detect(self, frame_bgr):
        """
        Run YOLOv8 inference, return bc4i-serial detections only.
        Returns list of (x1, y1, x2, y2, conf) in frame pixel coords.
        """
        return self.detect_all(frame_bgr)[self.SERIAL_CLASS_KEY]

    def _draw_box(self, out, det, label: str, color: tuple, pad: int):
        import cv2
        ih, iw = out.shape[:2]
        x1, y1, x2, y2 = det[:4]
        x1 = max(0, x1 - pad)
        y1 = max(0, y1 - pad)
        x2 = min(iw, x2 + pad)
        y2 = min(ih, y2 + pad)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 4)
        cv2.putText(out, str(label),
                    (x1, max(y1 - 6, 0)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    color, 2, cv2.LINE_AA)

    def annotate(self, frame_bgr, det, label='bc4i-serial'):
        """Draw bbox on frame. det = (x1,y1,x2,y2,conf)."""
        out = frame_bgr.copy()
        if det is not None:
            color = self._DET_COLORS.get(label, (0, 140, 0))
            pad = self.CROP_PAD_PX if label == self.SERIAL_CLASS_KEY else self.EXTRA_CROP_PAD_PX
            self._draw_box(out, det, label, color, pad)
        return out

    def annotate_all(self, frame_bgr, all_dets):
        """Draw labeled bboxes for all SSP_BC4I_serial.pt classes."""
        out = frame_bgr.copy()
        for entry in (all_dets or []):
            x1, y1, x2, y2, conf, canon = entry
            color = self._DET_COLORS.get(canon, (0, 140, 0))
            pad = self.CROP_PAD_PX if canon == self.SERIAL_CLASS_KEY else self.EXTRA_CROP_PAD_PX
            self._draw_box(out, (x1, y1, x2, y2, conf), canon, color, pad)
        return out

    def close(self):
        pass   # ultralytics handles cleanup


# âââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââ
#  FFMPEG CAPTURE
# âââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââ

class _FFmpegCapture:
    PROXY_PORT = 5556

    def __init__(self, url:str, width:int=1280, height:int=960):
        self.url=url; self.width=width; self.height=height
        self.frame_size=width*height*3
        self._lock=threading.Lock(); self._latest=None; self.running=True
        self._proxy_host=self._parse_host(url)
        if ':443' in url:
            self._start_tls_proxy()
            self._connect_url=self._build_proxy_url(url)
        else:
            self._connect_url=url
        threading.Thread(target=self._loop, daemon=True).start()

    @staticmethod
    def _parse_host(url):
        m=re.search(r'@([^:/]+)',url)
        return m.group(1) if m else '192.10.70.69'

    def _start_tls_proxy(self):
        import ssl, socket as _s
        host=self._proxy_host; port=self.PROXY_PORT
        try:
            t=_s.create_connection(('127.0.0.1',port),timeout=0.3); t.close(); return
        except Exception as e:
            print(f'[CAM2] ERROR: {e}'); import traceback; traceback.print_exc()
        def handle(c):
            ctx=ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
            ctx.check_hostname=False; ctx.verify_mode=ssl.CERT_NONE
            try:
                raw=_s.create_connection((host,443),timeout=5)
                cam=ctx.wrap_socket(raw,server_hostname=host)
            except Exception: c.close(); return
            def pipe(a,b):
                try:
                    while True:
                        d=a.recv(8192)
                        if not d: break
                        b.sendall(d)
                except Exception as e:
                    print(f'[CAM2] ERROR: {e}'); import traceback; traceback.print_exc()
            threading.Thread(target=pipe,args=(c,cam),daemon=True).start()
            threading.Thread(target=pipe,args=(cam,c),daemon=True).start()
        def srv():
            sv=_s.socket(); sv.setsockopt(_s.SOL_SOCKET,_s.SO_REUSEADDR,1)
            sv.bind(('127.0.0.1',port)); sv.listen(10)
            while self.running:
                try:
                    c,_=sv.accept()
                    threading.Thread(target=handle,args=(c,),daemon=True).start()
                except Exception: break
        threading.Thread(target=srv,daemon=True).start()
        time.sleep(0.5)

    def _build_proxy_url(self,url):
        m=re.match(r'(rtsp://[^@]+@)[^:/]+:?\d*(/.*)',url)
        return f"{m.group(1)}127.0.0.1:{self.PROXY_PORT}{m.group(2)}" if m else url

    def _loop(self):
        # FIX 1: Use FFMPEG_BIN not hardcoded 'ffmpeg'
        # FIX 2: Add -stimeout 5000000 (unblocks readinto after 5s silence)
        # FIX 3: Add -reconnect flags (auto-recovery)
        # FIX 4: Remove select.select() — broken on Windows pipes
        #        (Windows select only works on sockets, not pipes)
        #        Rely on -stimeout to terminate readinto() instead.
        while self.running:
            try:
                if not is_rtsp_endpoint_reachable(self._connect_url, timeout=1.5):
                    for _ in range(8):
                        if not self.running:
                            break
                        time.sleep(0.25)
                    continue
                cap = open_cv2_capture(self._connect_url, is_rtsp=True)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                if not cap.isOpened():
                    time.sleep(1.0)
                    continue
                fails = 0
                while self.running:
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        fails += 1
                        if fails >= 40:
                            print(f'[CAM2] {fails} bad frames — reconnecting')
                            break
                        time.sleep(0.02)
                        continue
                    fails = 0
                    with self._lock:
                        self._latest = frame
                try:
                    cap.release()
                except Exception:
                    pass
            except Exception as e:
                print(f'[CAM2] _loop error: {e}')
            time.sleep(0.5)

    def read(self):
        with self._lock:
            return ((True,self._latest.copy())
                    if self._latest is not None else (False,None))

    def release(self): self.running=False


# âââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââ
#  CAMERA-2 OCR
# âââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââââ

ffmpeg_env_lock = threading.Lock()


def is_rtsp_endpoint_reachable(url: str, timeout: float = 1.5) -> bool:
    """Fast TCP check so unreachable RTSP endpoints skip 30s FFmpeg open stalls."""
    try:
        parsed = urlparse(str(url or "").strip())
        host = parsed.hostname
        if not host:
            return False
        port = parsed.port or (443 if (parsed.scheme or "").lower() == "rtsps" else 554)
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except Exception:
        return False


def open_cv2_capture(source, is_rtsp: bool = False,
                     open_timeout_ms: int = 5000, read_timeout_ms: int = 5000):
    """Open cv2.VideoCapture with scoped FFmpeg RTSP options and bounded timeouts."""
    with ffmpeg_env_lock:
        prev_opts = os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS")
        try:
            if is_rtsp:
                os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
                    "rtsp_transport;tcp|fflags;nobuffer|max_delay;50000"
                )
                params = []
                if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
                    params.extend([cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, int(open_timeout_ms)])
                if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
                    params.extend([cv2.CAP_PROP_READ_TIMEOUT_MSEC, int(read_timeout_ms)])
                if params:
                    return cv2.VideoCapture(source, cv2.CAP_FFMPEG, params)
                return cv2.VideoCapture(source, cv2.CAP_FFMPEG)
            os.environ.pop("OPENCV_FFMPEG_CAPTURE_OPTIONS", None)
            return cv2.VideoCapture(source)
        finally:
            if prev_opts is None:
                os.environ.pop("OPENCV_FFMPEG_CAPTURE_OPTIONS", None)
            else:
                os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = prev_opts


def _write_pred_log(sd, hit, raw, score, variant, elapsed):
    """Append one prediction entry to paddleocr_predictions.txt."""
    if not sd:
        return
    try:
        from datetime import datetime as _dtp
        ts = _dtp.now().strftime("%H:%M:%S.%f")[:-3]
        line = (f"[{ts}]  raw={repr(raw):<22}  score={score:.3f}  "
                f"→ {hit or 'INVALID'}  ({elapsed*1000:.0f}ms)\n")
        with open(os.path.join(sd, "paddleocr_predictions.txt"),
                  "a", encoding="utf-8") as fh:
            fh.write(line)
    except Exception:
        pass


class Camera2OCR:
    """
    YOLO-gated serial OCR for Camera-2.

    Rules
    âââââ
    â¢ SSP_TAILGATE_SERIAL.pt runs on EVERY incoming Camera-2 frame (not just
      during scanning) so the UI annotation is always live.
    â¢ A frame is only eligible for capture / OCR if SSP_TAILGATE_SERIAL.pt
      returns a bounding box (yolo_detected=True).  Fixed-ROI
      fallback is used for OCR text extraction ONLY.
    â¢ 3 best-sharpness detected frames are saved progressively
      as soon as detections come in â not deferred to OCR time.
    â¢ OCR runs on the 3 saved crops; result voted across all.
    â¢ NO fixed-ROI fallback â SSP_TAILGATE_SERIAL.pt is the only source of crops.
    """

    # ââ Fixed ROI fallback ââââââââââââââââââââââââââââââââââââââââ
    # Used when SSP_TAILGATE_SERIAL.pt returns zero detections (stamped/engraved
    # metal serials that the YOLO model was not trained on).
    # Coordinates are pixel positions on the 1280Ã960 Camera-2 feed.
    # Measured from CAM2_Progress_90.jpg grid overlay:
    #   serial stamp "2NYJ2G8Y1A" sits at xâ900-1110, yâ440-505
    #   +30px safety margin on all sides
    SERIAL_ROI       = (870, 410, 1150, 530)   # (x1, y1, x2, y2) on 1280Ã960
    ROI_BOX_COLOR    = (0, 200, 255)            # yellow-orange â distinct from YOLO green

    MIN_SHARPNESS    = 0.0   # Intentionally 0 â engraved/stamped metal serial
                               # numbers have naturally low Laplacian variance;
                               # any non-zero threshold rejects valid frames.
    MIN_SHARPNESS_ROI = 0.0  # Same reason for fixed-ROI fallback path.
    BEST_FRAME_COUNT = 3      # save 3 good frames
    STABLE_COUNT_REQ = 2      # same serial 2Ã = confirmed (was 3)
    OCR_INTERVAL_SEC = 0.4
    SERIAL_REGEX     = re.compile(r'[A-Z0-9]{6,12}')

    # Target timestamps for spread-out captures (seconds from scan start)
    CAPTURE_TARGETS  = [0.0, 1.5, 3.0]

    def _reset_current_side_buffers(self):
        """Reset per-field candidate buffers & voting state for the currently active side."""
        self._extra_candidates = {'model': [], 'Screw_Hardness': []}
        self._extra_votes = {'model': Counter(), 'Screw_Hardness': Counter()}
        self._extra_last_ts = {'model': 0.0, 'Screw_Hardness': 0.0}
        self._extra_first_ts = {'model': 0.0, 'Screw_Hardness': 0.0}
        self._extra_first_seen_ts = {'model': 0.0, 'Screw_Hardness': 0.0}
        self._extra_best_val = {'model': '', 'Screw_Hardness': ''}
        self._extra_best_score = {'model': 0.0, 'Screw_Hardness': 0.0}
        self._extra_done = {'model': False, 'Screw_Hardness': False}
        self._extra_queued = {'model': False, 'Screw_Hardness': False}

    def _reset_field_ocr_state(self):
        """Reset per-panel Right/Left model and Screw_Hardness OCR state."""
        self.model_name = ""
        self.screw_hardness = ""
        self._active_extra_side = 'right'
        self._awaiting_side_switch = False
        self._side_complete_ts = 0.0
        self._no_extra_det_since = 0.0
        self._extra_scan_enabled = False
        self._side_results = {
            'right': {'model': '', 'Screw_Hardness': ''},
            'left':  {'model': '', 'Screw_Hardness': ''},
        }
        self._reset_current_side_buffers()

    def _extra_has_any_data_locked(self) -> bool:
        return any(
            bool(v)
            for sdict in self._side_results.values()
            for v in sdict.values()
        )

    def _invoke_field_cb(self, field_name: str, val: str, side: str):
        cb = self.on_field_ocr
        if not cb:
            return
        try:
            cb(field_name, val, side)
        except TypeError:
            cb(field_name, val)

    def get_side_results(self) -> dict:
        """Thread-safe snapshot of Right-first / Left-second OCR extraction state."""
        with self._lock:
            return {
                'active_side': self._active_extra_side,
                'awaiting_switch': bool(self._awaiting_side_switch),
                'right': dict(self._side_results['right']),
                'left':  dict(self._side_results['left']),
            }

    def is_extra_done(self) -> bool:
        """Return True once both Right Side and Left Side have finished extracting both fields."""
        with self._lock:
            return self._active_extra_side == 'done'

    def __init__(self, camera2_url, on_serial_detected=None,
                 open_cap_fn=None, pt_path=None, on_field_ocr=None):
        self.url                  = camera2_url
        self.on_serial_detected   = on_serial_detected
        self.on_field_ocr         = on_field_ocr
        self.open_cap_fn          = open_cap_fn
        self.running              = True
        self.is_scanning          = False
        self._is_scanning         = False
        self.ocr_done             = False
        self.status               = "Idle"
        self.serial_number        = None
        self.ocr_buffer           = []
        self._reset_field_ocr_state()
        # ââ Position-based voting (exact reference algorithm) âââââ
        self.day_votes            = Counter()
        self.code_votes           = Counter()
        self.letter_votes         = Counter()
        self.day_confirmed        = None
        self.code_confirmed       = None
        self.letter_confirmed     = None
        self.panel_folder         = "."
        self.last_frame           = None
        self.last_success_processed = None
        self.save_burst_frames    = True
        self._frames_saved        = 0
        self._lock                = threading.Lock()
        self._cap                 = None
        self._frame_count         = 0  # total Camera-2 frames received (diagnostics)
        self._yolo_det_count      = 0  # total frames where SSP_TAILGATE_SERIAL.pt fired a detection

        # app_vision.py compat attributes
        self.partial_serial       = None
        self.cam2_roi_path        = None
        self.cam2_raw_path        = None
        self.intervals_saved      = set()
        self._last_good_ts_global = time.time()
        self._force_reconnect     = False
        self._scan_start_ts       = None
        self.stable_count         = 0
        self.prev_roi             = None
        self._last_yolo_detect_ts  = 0.0  # FIX-11: Track time of last YOLO detection

        # ââ Always-on YOLO state (updated every frame) âââââââââ
        # latest_det: (x1, y1, x2, y2, conf) or None
        self._latest_det          = None
        self._latest_all_dets     = []
        self._latest_extra_crops  = {}
        self._latest_frame        = None   # raw frame for annotation (UI stream)
        self._det_lock            = threading.Lock()
        self._roi_fallback        = False  # True when fixed ROI is active (no YOLO det)

        # ââ Raw frame passthrough â set by main loop BEFORE YOLO â
        # Allows UI stream to start immediately without waiting for
        # YOLO to load or process its first frame.
        self._raw_frame           = None
        self._raw_frame_lock      = threading.Lock()

        # ââ Capture slots: one per CAPTURE_TARGET âââââââââââââ
        # Each slot: None until filled with a detected frame dict
        self._capture_slots       = [None] * self.BEST_FRAME_COUNT
        self._slots_saved         = [False] * self.BEST_FRAME_COUNT

        # ── 3:2 Voting candidate buffer (capture 3, pick best 2) ──
        self._candidate_crops     = []
        self._candidate_lock      = threading.Lock()
        self._last_candidate_ts   = 0.0

        # OCR buffer
        self._ocr_buffer_frames   = []
        self._best_frames_saved   = False

        # ââ Serial-appeared tracking (2 frames â main folder) âââââ
        self._appeared_frame1_saved = False
        self._appeared_frame1_path  = None
        self._appeared_best_sharp   = 0.0
        self._appeared_best_path    = None
        self._best_full_sharp       = 0.0

        # ââ OCR worker thread (separate from main loop) ââââââââ
        # -- OCR worker thread (separate from main loop) --
        # The OCR worker is queue-driven: it blocks on
        # _ocr_crop_queue.get(timeout=1) and never waits on _ocr_event.
        # _ocr_event is retained ONLY so _init_paddle can signal
        # PaddleOCR-ready status. All clear()/set() calls that gated
        # the old EasyOCR worker have been removed by FIX 1.
        # Do NOT add _ocr_event.wait() to the OCR worker.
        self._ocr_event           = threading.Event()
        self._ocr_running         = False   # True while OCR worker is active
        # ââ SSP_TAILGATE_SERIAL.pt + EasyOCR load in background âââââââââââââââââââââ
        # Both are heavy (2-8s each on Pi). Loading them synchronously
        # would block the main loop and the Camera-2 stream start.
        # Background threads let Camera 2 stream start immediately.
        self.serial_detector  = None   # set by _init_yolo thread when ready
        self.paddle_reader      = None   # [MICROSERVICE] unused -- OCR via port 5001
        self._yolo_loading     = True   # keep variable name for UI compat

        _pt_path_ref = pt_path

        def _init_yolo():
            """Load PyTorch YOLO model in background.
            Always prints to terminal even on Windows â uses flush=True.
            """
            import sys
            # ââ Step 1: Explicit path check before attempting load âââââââââââââ
            _mname = os.path.basename(_pt_path_ref) if _pt_path_ref else "model"
            if not _pt_path_ref:
                print('[CAM2] ❌ Serial model path is None — OCR disabled', flush=True)
                self._yolo_loading = False
                return
            if not os.path.exists(_pt_path_ref):
                print(f'[CAM2] ❌ Serial model NOT FOUND: {_pt_path_ref}', flush=True)
                self._yolo_loading = False
                return
            print(f'[CAM2] 🔄 Loading serial model: {_pt_path_ref}', flush=True)
            # ── Step 2: Load model ───────────────────────────────────────
            try:
                det = SerialYOLODetector(_pt_path_ref)
                self.serial_detector = det
                print(f'[CAM2] ✅ Serial YOLO loaded — device={det._device}', flush=True)
                print(f'[CAM2] ✅ {_mname} ready — annotations will appear on Camera 2', flush=True)
            except Exception as e:
                print(f'[CAM2] ❌ {_mname} FAILED to load: {e}', flush=True)
                import traceback; traceback.print_exc()
                print('[CAM2] â OCR disabled â check ultralytics is installed: pip install ultralytics', flush=True)
            self._yolo_loading = False

        # [MICROSERVICE] PaddleOCR moved to ocr_service.py (port 5001)
        # _paddle_init_done / _init_paddle removed -- not needed.
        self._paddle_init_done   = True    # always True -- service handles init
        self._paddle_init_failed = False


        threading.Thread(target=_init_yolo, daemon=True).start()
        # [MICROSERVICE] _init_paddle thread removed -- PaddleOCR runs in ocr_service.py

        # ââ YOLO thread decoupled from main loop (fixes stream lag) ââ
        self._yolo_active        = False
        # _yolo_latest_frame: main loop writes, YOLO thread reads.
        # NOT cleared after reading â YOLO thread tracks its own last-
        # processed frame via _yolo_last_processed_id to detect new frames.
        self._yolo_latest_frame  = None
        self._yolo_last_id       = 0    # incremented by main loop each new frame
        self._yolo_processed_id  = 0    # last frame id processed by YOLO thread
        self._yolo_frame_lock    = threading.Lock()
        self._yolo_result_lock   = threading.Lock()
        self._yolo_latest_result = (None, 0, 0, 0, 0, False)

        # ââ Per-frame OCR queue (like video_test_03_cv2.py) âââââââââââ
        # Every YOLO detection â crop pushed here â OCR worker processes
        # â”€â”€ Per-frame OCR queue (like video_test_03_cv2.py) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        # Every YOLO detection â†’ crop pushed here â†’ OCR worker processes
        # immediately â†’ votes â†’ 2 matches = confirmed serial.
        # [FIX] maxsize=10: larger buffer so serial crops are not dropped when
        # EasyOCR preprocessing takes >200 ms on Pi-class CPUs.
        # drop-oldest policy in _yolo_infer_thread prevents stale queue buildup.
        self._ocr_crop_queue    = _queue_mod.Queue(maxsize=50)   # unlimited â€” keep ALL SEQ1 crops
        self._scan_start_ts_ref = [0.0]   # for elapsed calc in YOLO thread

        # ── CHANGE 1: Panel session tracking (race-condition fix) ─────────
        # _panel_session_id increments on every reset_for_new_panel().
        # Queue items store the session_id at capture time.
        # OCR worker discards stale items whose session_id != current.
        self._panel_session_id  = 0      # incremented at each reset
        self._current_panel_id  = None   # set by set_panel_folder()

        # â”€â”€ SSP_TAILGATE_SERIAL.pt remains idle until the first SEQ1 activation.
        # We do not run YOLO on Camera-2 frames until SEQ1 begins.
        # This prevents Camera-2 from detecting serial regions before the
        # panel is actually placed and SEQ1 is active.
        self._yolo_active = False
        # SSP_TAILGATE_SERIAL.pt remains idle until the first SEQ1 activation.
        # Queue is empty at init; no drain needed.
        self._scan_start_ts_ref[0] = time.time()
        print("[CAM2] __init__ -- YOLO idle until start_ocr() is called for SEQ1")

        # â”€â”€ Start frame reader first, then YOLO, then OCR worker â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        threading.Thread(target=self._main_loop,         daemon=True).start()
        # Give the reader a moment to connect and receive the first frame
        # before the YOLO thread tries to read _yolo_latest_frame.
        # On fast GPU systems this is negligible; on Pi it prevents a
        # 0.5 s window where YOLO thread sees None and does nothing useful.
        _wait_limit = 0.5 if (self.url and not str(self.url).startswith(('rtsp', 'http'))) else 0.1
        _t0 = time.time()
        while self._raw_frame is None and (time.time() - _t0) < _wait_limit:
            time.sleep(0.05)
        if self._raw_frame is not None:
            print("[CAM2] â First Camera-2 frame ready â starting YOLO + OCR threads")
        else:
            print("[CAM2] â ï¸  Camera-2 first frame not received in 3s â "
                  "starting threads anyway (will process once stream connects)")
        threading.Thread(target=self._yolo_infer_thread, daemon=True).start()
        threading.Thread(target=self._ocr_worker,        daemon=True).start()
        print("[CAM2] â All Camera-2 threads running â SSP_TAILGATE_SERIAL.pt active from first frame")

    # âââââââââââââââââââââââââââââââââââââââââââââââââââââââââ
    #  PUBLIC API
    # âââââââââââââââââââââââââââââââââââââââââââââââââââââââââ

    def reset_for_new_panel(self):
        """
        Full reset for the next panel.
        Called by app_vision.reset_panel() before each new panel arrives.
        Clears all capture slots, OCR state, serial, folder, and scan flags
        so stale data from the previous panel never bleeds into the next one.

        CHANGE 2: _panel_session_id incremented here.
        Any queue items already in flight from the old panel carry the old
        session_id. The OCR worker checks this and discards stale items,
        so Panel A OCR results can NEVER be written to Panel B's folder.
        The OCR worker keeps running — no thread restart needed.
        """
        with self._lock:
            self._panel_session_id += 1          # ← CHANGE 2: invalidate old queue items
            self._current_panel_id  = None
            print(f"[CAM2] reset_for_new_panel → session_id now {self._panel_session_id}",
                  flush=True)
            self.ocr_done           = False
            self.serial_number      = None
            self.ocr_buffer         = []
            self.day_votes          = Counter()
            self.code_votes         = Counter()
            self.letter_votes       = Counter()
            self.day_confirmed      = None
            self.code_confirmed     = None
            self.letter_confirmed   = None
            self.partial_serial     = None
            self.stable_count       = 0
            self._is_scanning       = False
            self.is_scanning        = False
            self.status             = "Waiting for new panel..."
            self.save_burst_frames  = True
            self._frames_saved      = 0
            self.intervals_saved    = set()
            self._capture_slots     = [None] * self.BEST_FRAME_COUNT
            self._slots_saved       = [False] * self.BEST_FRAME_COUNT
            self._candidate_crops   = []
            self._last_candidate_ts = 0.0
            self._ocr_buffer_frames = []
            self._best_frames_saved = False
            # FIX 1a: _ocr_event.clear() removed. Worker is queue-driven;
            # it never calls _ocr_event.wait(). Clearing here was vestigial
            # and could race against the PaddleOCR-ready .set() in _init_paddle.
            # TASK 3 FIX: Do NOT reset _ocr_running here. Worker thread is
            # immortal and survives across panels. Only job-level state resets.
            self.panel_folder       = "."
            self.cam2_roi_path      = None
            self.cam2_raw_path      = None
            # Reset serial-appeared tracking
            self._appeared_frame1_saved = False
            self._appeared_frame1_path  = None
            self._appeared_best_sharp   = 0.0
            self._appeared_best_path    = None
            self._best_full_sharp       = 0.0
            if not self._extra_has_any_data_locked():
                self._reset_field_ocr_state()
            self._extra_scan_enabled = True

        # Clear latest detection so previous panel bbox disappears from stream
        with self._det_lock:
            self._latest_det         = None
            self._latest_all_dets    = []
            self._latest_extra_crops = {}
            self._roi_fallback       = False

        # New panel -- keep YOLO idle until the next SEQ1 activation.
        self._yolo_active = False
        # TASK 4 FIX: Do NOT drain the queue here. Queue items carry session_id;
        # the OCR worker discards stale session items itself. Draining the queue
        # here was silently losing crops that arrived just before the reset --
        # root cause of queue receives crops but OCR appears to stop afterwards.
        self._scan_start_ts_ref[0] = time.time()
        print("[CAM2] reset_for_new_panel -- YOLO idle (queue NOT cleared; "
              "worker discards stale session items)")

    def start_ocr(self):
        with self._lock:
            self.ocr_done           = False
            self.serial_number      = None
            self.ocr_buffer         = []
            self.day_votes          = Counter()
            self.code_votes         = Counter()
            self.letter_votes       = Counter()
            self.day_confirmed      = None
            self.code_confirmed     = None
            self.letter_confirmed   = None
            self.partial_serial     = None
            self.stable_count       = 0
            self._is_scanning       = True
            self.is_scanning        = True
            self.status             = "Scanning..."
            self.save_burst_frames  = True
            self._frames_saved      = 0
            self.intervals_saved    = set()
            self._capture_slots     = [None] * self.BEST_FRAME_COUNT
            self._slots_saved       = [False] * self.BEST_FRAME_COUNT
            self._candidate_crops   = []
            self._last_candidate_ts = 0.0
            self._ocr_buffer_frames = []
            self._best_frames_saved = False
            # FIX 1b: _ocr_event.clear() removed. Worker is queue-driven;
            # clearing the event here was vestigial and had no effect.
            # TASK 3 FIX: Do NOT reset _ocr_running here.
            # Worker thread is immortal; only job state resets between panels.
            # Reset serial-appeared tracking
            self._appeared_frame1_saved = False
            self._appeared_frame1_path  = None
            self._appeared_best_sharp   = 0.0
            self._appeared_best_path    = None
            self._best_full_sharp       = 0.0
            if not self._extra_has_any_data_locked():
                self._reset_field_ocr_state()
            self._extra_scan_enabled = True
            if (hasattr(self,'_last_good_ts_global')
                    and self._last_good_ts_global
                    and time.time()-self._last_good_ts_global > 5.0):
                self._force_reconnect = True

        # Activate YOLO detection for this panel
        self._yolo_active = True
        self._scan_start_ts_ref[0] = time.time()
        # TASK 4 FIX: Do NOT drain queue — session_id guards stale items inside worker.
        
        # Enhanced logging for diagnostics
        detector_status = "â" if self.serial_detector is not None else "â"
        ocr_status = "â" if self.paddle_reader is not None else "â"
        print(f"\n[CAM2] ð OCR INITIATED:")
        print(f"       YOLO Detector: {detector_status} {getattr(self.serial_detector, '_device', 'N/A') if self.serial_detector else 'Not loaded'}")
        print(f"       EasyOCR:       {ocr_status} {'Ready' if self.paddle_reader else 'Not loaded'}")
        print(f"       Folder:        {self.panel_folder}")
        print(f"       Scanning:      ð¢ ACTIVE")
        print()

    def stop_scanning(self):
        with self._lock:
            self._is_scanning = False
            self.is_scanning  = False

    def stop_yolo_only(self):
        """
        Stop SSP_TAILGATE_SERIAL.pt inference (no new crops pushed to queue) but
        keep _is_scanning=True so the OCR worker drains existing queue.
        Called when SEQ1 completes: panel turned, serial no longer visible.
        """
        self._yolo_active = False
        print("[CAM2] SSP_TAILGATE_SERIAL.pt stopped (panel turned after SEQ1). "
              "OCR worker continues draining queued frames.")

    def stop_yolo_detection(self):
        """
        Called by app_vision.py after SEQ1 completes.
        Stops SSP_TAILGATE_SERIAL.pt from running on new Camera-2 frames.
        OCR worker continues running in background until serial confirmed.
        """
        self._yolo_active = False
        print("[CAM2] ð YOLO detection stopped â SEQ1 complete, "
              "OCR worker still running in background")

    def set_panel_folder(self, folder: str):
        """
        Assign the panel save folder.
        CHANGE 3: also captures _current_panel_id at this moment so
        queue items pushed after this call carry the correct folder reference.
        """
        self.panel_folder = folder
        if folder and folder != '.':
            self._current_panel_id = folder   # ← CHANGE 3

        if hasattr(self, '_candidate_lock'):
            with self._candidate_lock:
                for c in getattr(self, '_candidate_crops', []):
                    if not c.get('folder') or c['folder'] == '.':
                        c['folder'] = folder

        pending = getattr(self, '_pending_slot_frames', [])
        if not pending:
            return

        print(f'[CAM2] ð Folder set â flushing {len(pending)} pending slot(s)')
        for i, pd in enumerate(pending[: self.BEST_FRAME_COUNT]):
            if i >= self.BEST_FRAME_COUNT:
                break
            if self._slots_saved[i]:
                continue
            try:
                self._capture_slots[i] = {
                    'frame':   pd['frame'],
                    'crop':    pd['crop'],
                    'sharp':   pd['sharp'],
                    'x1': pd['x1'], 'y1': pd['y1'],
                    'x2': pd['x2'], 'y2': pd['y2'],
                    'elapsed': pd['elapsed'],
                }
                self._slots_saved[i] = True
                self._save_slot_to_disk(i, pd['frame'], pd['crop'], pd['sharp'])
                print(f'[CAM2] â Flushed pending slot {i+1}  sharp={pd["sharp"]:.0f}')
            except Exception as e:
                print(f'[CAM2] â ï¸  Error flushing slot {i+1}: {e}')
        self._pending_slot_frames = []
        print('[CAM2] â Pending frame flush complete')


    def disable_frame_saving(self):
        self.save_burst_frames = False

    def read(self):
        """Raw frame (no annotation) â kept for compat."""
        if self._cap is not None:
            return self._cap.read()
        return False, None

    def get_annotated_frame(self) -> np.ndarray | None:
        """Returns latest Camera-2 frame with bbox drawn (backward compat)."""
        frame, _ = self.get_annotated_frame_with_det()
        return frame

    def get_annotated_frame_with_det(self):
        """
        Returns (annotated_frame, det_or_None).

        LAG FIX: always read from _raw_frame (updated every 5 ms by main loop)
        instead of _latest_frame (only updated after YOLO inference, every 40+ ms).
        The bbox overlay (_latest_det) may be up to ~40 ms stale but the base
        frame is always the newest available â this is the correct trade-off.
        """
        # ââ Freshest base frame ââââââââââââââââââââââââââââââââââââââââ
        with self._raw_frame_lock:
            frame = (self._raw_frame.copy()
                     if self._raw_frame is not None else None)

        if frame is None:
            # _raw_frame not populated yet â try _latest_frame fallback
            with self._det_lock:
                frame = (self._latest_frame.copy()
                         if self._latest_frame is not None else None)
            if frame is None:
                return None, None

        # ââ Latest bbox from YOLO (may be ~40 ms stale â acceptable) ââââ
        with self._det_lock:
            det = self._latest_det
            all_dets = list(getattr(self, '_latest_all_dets', []) or [])

        if self.serial_detector is not None and (all_dets or det is not None):
            dbg = getattr(self, '_annotate_debug_count', 0)
            if dbg % 60 == 0 and det is not None:
                print(f"[CAM2-UI] bbox conf={det[4]:.2f}")
            self._annotate_debug_count = dbg + 1
            if all_dets and hasattr(self.serial_detector, 'annotate_all'):
                return self.serial_detector.annotate_all(frame, all_dets), det
            return self.serial_detector.annotate(frame, det, label="bc4i-serial"), det

        return frame, None

    def get_latest_detection(self):
        """Returns latest (x1,y1,x2,y2,conf) or None."""
        with self._det_lock:
            return self._latest_det

    def get_status(self):        return self.status
    def get_serial_number(self): return self.serial_number
    def is_done(self):           return self.ocr_done

    def get_voting_state(self):
        """Return current vote counts for UI display (matches reference output)."""
        return {
            'day_votes':    dict(self.day_votes),
            'code_votes':   dict(self.code_votes),
            'letter_votes': dict(self.letter_votes),
            'day_confirmed':    self.day_confirmed,
            'code_confirmed':   self.code_confirmed,
            'letter_confirmed': self.letter_confirmed,
            'final_serial': self.serial_number,
        }

    def get_last_frame(self):
        with self._lock:
            return (self.last_frame.copy()
                    if self.last_frame is not None else None)

    def is_burst_complete(self):
        with self._lock:
            # Burst is complete once OCR confirmed (interval frames removed)
            return self.ocr_done

    def stop(self):
        self.running = False
        cap = getattr(self, '_cap', None)
        self._cap = None
        if cap is not None and hasattr(cap, 'release'):
            def _bg_release(c):
                try:
                    c.release()
                except Exception:
                    pass
            threading.Thread(target=_bg_release, args=(cap,), daemon=True).start()
        if self.serial_detector:
            self.serial_detector.close()

    def capture_single_audit_frame(self, label):
        """
        Milestone capture (20%, 50%, 90%) â saves the annotated frame
        so the serial bbox is visible in audit photos.
        """
        if not self.panel_folder or self.panel_folder == ".":
            return False
        frame = self.get_annotated_frame()
        if frame is not None:
            path = os.path.join(self.panel_folder,
                                f"CAM2_Progress_{label}.jpg")
            ok = cv2.imwrite(path, frame, [cv2.IMWRITE_PNG_COMPRESSION, 0])
            if ok:
                print(f"[CAM2] â Progress {label}% â "
                      f"{os.path.basename(path)}")
            return ok
        return False

    # âââââââââââââââââââââââââââââââââââââââââââââââââââââââââ
    #  YOLO INFERENCE ON EVERY FRAME  (always-on, single call)
    # âââââââââââââââââââââââââââââââââââââââââââââââââââââââââ

    @staticmethod
    def _crop_region(frame: np.ndarray, box, pad: int):
        """Crop frame around (x1, y1, x2, y2, ...) with pixel padding."""
        ih, iw = frame.shape[:2]
        x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
        cx1 = max(0, x1 - pad)
        cy1 = max(0, y1 - pad)
        cx2 = min(iw, x2 + pad)
        cy2 = min(ih, y2 + pad)
        crop = frame[cy1:cy2, cx1:cx2].copy()
        return crop, cx1, cy1, cx2, cy2

    def _run_yolo_on_frame(self, frame: np.ndarray):
        """
        Runs SSP_TAILGATE_SERIAL.pt ONCE per frame.
        Updates _latest_det + _latest_frame for UI annotation.
        Returns (crop, x1, y1, x2, y2, yolo_detected).
        NO ROI fallback â only real YOLO detections are used.
        If no detection â updates frame for UI, returns yolo_detected=False.
        """
        if self.serial_detector is None:
            with self._det_lock:
                self._latest_frame       = frame.copy()
                self._latest_det         = None
                self._latest_all_dets    = []
                self._latest_extra_crops = {}
                self._roi_fallback       = False
            return None, 0, 0, 0, 0, False

        # Run inference â no lock held during inference
        try:
            if hasattr(self.serial_detector, 'detect_all'):
                all_res = self.serial_detector.detect_all(frame)
            else:
                legacy_dets = self.serial_detector.detect(frame)
                all_res = {
                    'bc4i-serial': legacy_dets,
                    'Screw_Hardness': [],
                    'model': [],
                    'all': [(*d[:5], 'bc4i-serial') for d in legacy_dets],
                }
        except Exception as e:
            print(f"[CAM2-YOLO] detect() error: {e}")
            all_res = {'bc4i-serial': [], 'Screw_Hardness': [], 'model': [], 'all': []}

        dets = all_res.get('bc4i-serial', [])
        all_dets = all_res.get('all', [])

        extra_pad = getattr(self.serial_detector, 'EXTRA_CROP_PAD_PX', 12)
        extra_crops = {}
        for fkey in ('model', 'Screw_Hardness'):
            fboxes = all_res.get(fkey, [])
            if fboxes:
                f_crop, fx1, fy1, fx2, fy2 = self._crop_region(frame, fboxes[0], extra_pad)
                if f_crop.size > 0:
                    extra_crops[fkey] = {
                        'crop': f_crop,
                        'conf': fboxes[0][4],
                        'bbox': (fx1, fy1, fx2, fy2),
                    }

        # ── structured YOLO log ───────────────────────────────────────
        dbg = getattr(self, '_serial_debug_count', 0)
        if dets:
            self._yolo_det_count = getattr(self, '_yolo_det_count', 0) + 1
            print("[YOLO] Detection found", flush=True)
            print(f"[YOLO] Confidence  : {dets[0][4]:.3f}", flush=True)
            _bx1,_by1,_bx2,_by2,_ = dets[0]
            print(f"[YOLO] BBox        : ({_bx1},{_by1}) → ({_bx2},{_by2})", flush=True)
        else:
            if dbg % 60 == 0:
                print(f"[YOLO] No bc4i-serial detected (frame {dbg})", flush=True)
        self._serial_debug_count = dbg + 1

        # ââ No detection â clean frame, no bbox in UI ââââââââââ
        if not dets:
            with self._det_lock:
                self._latest_frame       = frame.copy()
                self._latest_det         = None
                self._latest_all_dets    = all_dets
                self._latest_extra_crops = extra_crops
                self._roi_fallback       = False
            return None, 0, 0, 0, 0, False

        # ââ YOLO detection â crop exactly the bbox region âââââââ
        ih, iw         = frame.shape[:2]
        x1, y1, x2, y2, conf = dets[0]
        p   = self.serial_detector.CROP_PAD_PX
        cx1 = max(0,  x1 - p)
        cy1 = max(0,  y1 - p)
        cx2 = min(iw, x2 + p)
        cy2 = min(ih, y2 + p)
        crop = frame[cy1:cy2, cx1:cx2].copy()

        if crop.size == 0:
            with self._det_lock:
                self._latest_frame       = frame.copy()
                self._latest_det         = None
                self._latest_all_dets    = all_dets
                self._latest_extra_crops = extra_crops
                self._roi_fallback       = False
            return None, 0, 0, 0, 0, False

        # Atomic UI update â green bbox only, no ROI fallback
        with self._det_lock:
            self._latest_frame       = frame.copy()
            self._latest_det         = dets[0]
            self._latest_all_dets    = all_dets
            self._latest_extra_crops = extra_crops
            self._roi_fallback       = False

        _sharp_crop = float(cv2.Laplacian(
            cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop,
            cv2.CV_64F).var())
        print(f"[YOLO] Crop size   : {crop.shape[1]}×{crop.shape[0]}  "
              f"pad={p}px", flush=True)
        print(f"[YOLO] Sharpness   : {_sharp_crop:.1f}", flush=True)
        return crop, cx1, cy1, cx2, cy2, True

    def _get_roi_crop(self, frame: np.ndarray) -> np.ndarray | None:
        """
        FIX-11: Generate a fallback ROI crop when YOLO detection fails.
        Uses a fixed region in the frame (right 1/3, middle third height).
        Returns the cropped region or None if frame too small.
        """
        h, w = frame.shape[:2]
        if h < 100 or w < 150:
            return None
        
        # Right 1/3 of frame, middle 1/3 vertically (typically where serial is)
        x1_roi = int(w * 0.60)  # Start at 60% from left
        x2_roi = int(w * 0.98)  # End near right edge
        y1_roi = int(h * 0.35)  # Start at 35% from top
        y2_roi = int(h * 0.65)  # End at 65% from top
        
        roi_crop = frame[y1_roi:y2_roi, x1_roi:x2_roi]
        if roi_crop.size == 0:
            return None
        
        self._roi_fallback = True
        return roi_crop

    # âââââââââââââââââââââââââââââââââââââââââââââââââââââââââ
    #  PROGRESSIVE CAPTURE SLOTS
    # âââââââââââââââââââââââââââââââââââââââââââââââââââââââââ

    def _try_fill_slot(self, frame:np.ndarray, crop:np.ndarray,
                        x1:int, y1:int, x2:int, y2:int,
                        elapsed:float):
        """Disabled: slot saving replaced by 3:2 voting candidate capture."""
        return

    def _save_serial_appeared_frame(self, frame: np.ndarray, crop: np.ndarray,
                                     x1: int, y1: int, x2: int, y2: int):
        """Disabled: zero full frames stored to eliminate disk write waste."""
        return

    def _save_crop_to_serial_captures(self, crop, frame, x1, y1, x2, y2, tag="Exact", folder=None):
        """Disabled: only the 2 best exact crops are saved during 3:2 voting."""
        return

    def _save_slot_to_disk(self, idx: int, frame: np.ndarray,
                            crop: np.ndarray, sharp: float):
        """Disabled: replaced by 3:2 voting candidate save."""
        return

    def _all_slots_filled(self) -> bool:
        return all(self._slots_saved)

    def _get_best_frames_for_ocr(self) -> list:
        """Return filled slots sorted by sharpness (best first)."""
        filled = [s for s in self._capture_slots if s is not None]
        return sorted(filled, key=lambda e: e['sharp'], reverse=True)

    # ─────────────────────────────────────────────────────────
    #  OCR   (voting-based)
    # ─────────────────────────────────────────────────────────

    def _run_ocr_with_voting(self, crop):
        """Run preprocessing variants; vote per serial position.
        Returns final serial string or None.
        """
        from collections import Counter
        CONFIRM_THRESHOLD = 3

        # Preprocessing variants
        variants_to_try = list(preprocess_engraved_metal(crop))
        day_confirmed    = None
        code_confirmed   = None
        letter_confirmed = None
        day_votes    = Counter()
        code_votes   = Counter()
        letter_votes = Counter()

        for variant_idx, (name, pp_img) in enumerate(variants_to_try, start=1):
            raw = self._run_paddle_ocr(pp_img)
            if not raw:
                print(f"[CAM2-OCR-VOTE]   [{name:10}] (no text)")
                continue
            
            # Validate and correct
            validated = _correct_serial(raw)
            if not validated:
                print(f"[CAM2-OCR-VOTE]   [{name:10}] {repr(raw):12} â (validation failed)")
                continue
            
            # Extract positions
            day, code, letter = self._extract_day_code_letter(validated)
            if day is None or code is None or letter is None:
                print(f"[CAM2-OCR-VOTE]   [{name:10}] {repr(raw):12} â (extraction failed)")
                continue
            
            # Count votes for each position
            day_votes[day] += 1
            code_votes[code] += 1
            letter_votes[letter] += 1
            
            # Show vote status
            day_count = day_votes[day] if day_confirmed is None else 0
            code_count = code_votes[code] if code_confirmed is None else 0
            letter_count = letter_votes[letter] if letter_confirmed is None else 0
            
            status_str = f"[CAM2-OCR-VOTE]   [{name:10}] {repr(raw):12} â {day}/{code}/{letter}"
            votes_str = f"  Day={day_count}/{CONFIRM_THRESHOLD}"
            if code_confirmed is None:
                votes_str += f" Code={code_count}/{CONFIRM_THRESHOLD}"
            if letter_confirmed is None:
                votes_str += f" Letter={letter_count}/{CONFIRM_THRESHOLD}"
            print(status_str + f"  ({votes_str})")
            
            # Freeze position when it reaches threshold
            if day_confirmed is None and day_votes[day] >= CONFIRM_THRESHOLD:
                day_confirmed = day
                print(f"[CAM2-OCR-VOTE]   â­ DAY FROZEN: '{day}' (got {CONFIRM_THRESHOLD} votes)")
            
            if code_confirmed is None and code_votes[code] >= CONFIRM_THRESHOLD:
                code_confirmed = code
                print(f"[CAM2-OCR-VOTE]   â­ CODE FROZEN: '{code}' (got {CONFIRM_THRESHOLD} votes)")
            
            if letter_confirmed is None and letter_votes[letter] >= CONFIRM_THRESHOLD:
                letter_confirmed = letter
                print(f"[CAM2-OCR-VOTE]   â­ LETTER FROZEN: '{letter}' (got {CONFIRM_THRESHOLD} votes)")
            
            # All positions confirmed? EARLY EXIT!
            if day_confirmed and code_confirmed and letter_confirmed:
                print(f"[CAM2-OCR-VOTE] â EARLY EXIT at variant {variant_idx}/{len(variants_to_try)}")
                break
        
        # Build final result if all confirmed
        if day_confirmed and code_confirmed and letter_confirmed:
            from datetime import datetime as _dt
            now = _dt.now()
            mm = f'{now.month:02d}'
            yy = f'{now.year % 100:02d}'
            final = day_confirmed + mm + yy + code_confirmed + letter_confirmed
            print(f"[CAM2-OCR-VOTE] ð¯ FINAL SERIAL: {final} (fully voted)")
            print(f"  Day:    {day_confirmed}  ({day_votes[day_confirmed]} votes)")
            print(f"  Code:   {code_confirmed}  ({code_votes[code_confirmed]} votes)")
            print(f"  Letter: {letter_confirmed}  ({letter_votes[letter_confirmed]} votes)\n")
            return final
        
        # FALLBACK: Use best guess for unconfirmed positions
        print(f"\n[CAM2-OCR-VOTE] â¹ï¸  Fallback mode - using best guesses:")
        if not day_confirmed:
            best_day = max(day_votes, key=day_votes.get, default=None)
            if best_day:
                day_confirmed = best_day
                print(f"  Day:    {best_day} (best of {day_votes[best_day]} votes)")
        else:
            print(f"  â Day:    {day_confirmed} ({day_votes[day_confirmed]} votes)")
        
        if not code_confirmed:
            best_code = max(code_votes, key=code_votes.get, default=None)
            if best_code:
                code_confirmed = best_code
                print(f"  Code:   {best_code} (best of {code_votes[best_code]} votes)")
        else:
            print(f"  â Code:   {code_confirmed} ({code_votes[code_confirmed]} votes)")
        
        if not letter_confirmed:
            best_letter = max(letter_votes, key=letter_votes.get, default=None)
            if best_letter:
                letter_confirmed = best_letter
                print(f"  Letter: {best_letter} (best of {letter_votes[best_letter]} votes)")
        else:
            print(f"  â Letter: {letter_confirmed} ({letter_votes[letter_confirmed]} votes)")
        
        # If we got best guesses for all positions, use them
        if day_confirmed and code_confirmed and letter_confirmed:
            from datetime import datetime as _dt
            now = _dt.now()
            mm = f'{now.month:02d}'
            yy = f'{now.year % 100:02d}'
            final = day_confirmed + mm + yy + code_confirmed + letter_confirmed
            print(f"[CAM2-OCR-VOTE] ð USING BEST GUESS: {final}\n")
            return final
        
        print(f"[CAM2-OCR-VOTE] â NO RESULT\n")
        return None

    # ════════════════════════════════════════════════════════════════
    #  PADDLEOCR PIPELINE  (replaces EasyOCR + preprocessing variants)
    # ════════════════════════════════════════════════════════════════

    def _ocr_pipeline(self, crop, _panel_folder: str = None) -> str:
        """
        Full logged PaddleOCR pipeline.
        Prints every step matching the structured log format:
          [OCR] START / [YOLO] / [OCR] Crop / Sharpness /
          Running PaddleOCR / Device / Candidate / Score /
          Corrected / Vote / FINAL SERIAL / Total OCR Time

        TASK 2 / TASK 1 FIX: accepts explicit _panel_folder so that when
        called from the OCR worker the capture-time folder is used, not
        self.panel_folder which may have changed to the next panel.
        """
        import time as _time_mod
        from datetime import datetime as _dtp

        _t0 = _time_mod.time()

        # ── resolve save dir — prefer explicit folder passed by OCR worker ─
        _effective_folder = (_panel_folder
                             if (_panel_folder and _panel_folder not in ('.', ''))
                             else self.panel_folder)
        if _effective_folder and _effective_folder not in ('.', ''):
            sd = os.path.join(_effective_folder, "serial_captures")
        else:
            sd = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "serial_captures")
        print(f"[OCR] Panel Folder  : {_effective_folder}", flush=True)
        print(f"[OCR] Saving To     : {sd}", flush=True)
        try: os.makedirs(sd, exist_ok=True)
        except Exception as e:
            print(f'[CAM2] ERROR: {e}'); import traceback; traceback.print_exc(); sd = None

        ch, cw = crop.shape[:2]

        # ── sharpness ─────────────────────────────────────────────────
        _gray  = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        _sharp = float(cv2.Laplacian(_gray, cv2.CV_64F).var())
        print(f"[OCR] Crop size    : {cw}×{ch}", flush=True)
        print(f"[OCR] Sharpness    : {_sharp:.1f}", flush=True)

        # ── 2× resize ─────────────────────────────────────────────────
        ocr_input = cv2.resize(crop, (cw * 2, ch * 2),
                               interpolation=cv2.INTER_CUBIC)

        # ── device string ─────────────────────────────────────────────
        _dev_str = 'None'
        if self.paddle_reader is not None:
            try:
                import torch
                _dev_str = ('GPU (' + torch.cuda.get_device_name(0) + ')'
                            if torch.cuda.is_available() else 'CPU')
            except Exception as e:
                print(f'[CAM2] ERROR: {e}'); import traceback; traceback.print_exc()
                _dev_str = 'CPU'

        print(f"[OCR] Running PaddleOCR", flush=True)
        print(f"[OCR] Device       : {_dev_str}", flush=True)

        # ── PaddleOCR predict ─────────────────────────────────────────
        raw_text, max_score = self._run_paddle_ocr(ocr_input, sd)

        if raw_text:
            print(f"[OCR] Candidate    : '{raw_text}'", flush=True)
            print(f"[OCR] Score        : {max_score:.3f}", flush=True)
        else:
            print(f"[OCR] Candidate    : (no text returned)", flush=True)
            # write empty entry to log
            _elapsed = _time_mod.time() - _t0
            _write_pred_log(sd, None, raw_text, max_score, None, _elapsed)
            return None

        # ── validate serial ───────────────────────────────────────────
        hit = _correct_serial(raw_text)
        if hit:
            print(f"[OCR] Corrected    : {hit}", flush=True)
        else:
            print(f"[OCR] Corrected    : INVALID — '{raw_text}' rejected", flush=True)

        _elapsed = _time_mod.time() - _t0
        _write_pred_log(sd, hit, raw_text, max_score, None, _elapsed)
        return hit

    def _run_paddle_ocr(self, img, sd=None) -> tuple:
        """[MICROSERVICE] Route to OCR service on port 5001.
        Original PaddleOCR body removed -- zero GIL with main app.
        """
        img_in = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img
        return _call_ocr_service(img_in)


    def _extract_serial(self, texts):
        """Legacy: used by slot live-OCR. Kept for compat."""
        for t in texts:
            hit = _correct_serial(str(t))
            if hit:
                return hit
        return None
    def _preprocess_crop(self, crop) -> list:
        """
        4x Upscale -> 7 Variants (2DFilter, Otsu, DoG, MG, Original, CLAHE, Adaptive)
        """
        import cv2
        import os
        import numpy as np

        h, w = crop.shape[:2]
        factor = getattr(self, 'OCR_UPSCALE_FACTOR', 4)
        up = cv2.resize(crop, (w * factor, h * factor), interpolation=cv2.INTER_CUBIC)
        
        sd = os.path.join(self.panel_folder, "serial_captures") if self.panel_folder and self.panel_folder != "." else None
        if sd:
            os.makedirs(sd, exist_ok=True)
            try:
                cv2.imwrite(os.path.join(sd, "CAM2_Original_Crop.jpg"), crop)
                cv2.imwrite(os.path.join(sd, "CAM2_Upscaled.jpg"), up)
            except: pass

        grey = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY) if up.ndim == 3 else up.copy()
        variants = []

        k1 = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.int16)
        filt = cv2.filter2D(grey, -1, k1)
        variants.append(("2DFilter", filt))

        k2 = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]], dtype=np.int16)
        sharp = cv2.filter2D(grey, -1, k2)
        _, otsu = cv2.threshold(sharp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        variants.append(("Otsu", otsu))

        if sd:
            try:
                for name, img in variants:
                    cv2.imwrite(os.path.join(sd, f"CAM2_PP_{name}.jpg"), img)
            except: pass

        return variants

    def _run_ocr_on_slots(self) -> str | None:
        """
        OCR on capture slots with POSITION-BY-POSITION VOTING.
        
        â Each crop: run EasyOCR on 7 preprocessing variants
        â Validate each result (day 01-31, code 3 digits, letter A-D)
        â Vote on each position independently  
        â Freeze when any position gets 3 matching votes
        â Return final serial only when ALL positions confirmed
        
        Much more robust than "first-match-wins" on factory floors
        with variable lighting/angles.
        """
        best = self._get_best_frames_for_ocr()
        if not best:
            return None

        all_serials = []
        ocr_details = []

        for idx, entry in enumerate(best, start=1):
            crop = entry['crop']
            h, w = crop.shape[:2]
            print(f"\n[CAM2-OCR] ââ Frame {idx} (sharpness={entry['sharp']:.0f}, "
                  f"size={w}Ã{h}) ââ")
            
            ocr_details.append(f"\n=== FRAME {idx} ===")
            ocr_details.append(f"Sharpness: {entry['sharp']:.0f}")
            ocr_details.append(f"Crop size: {w}Ã{h}")

            # Run voting-based OCR on this slot's crop
            serial = self._run_ocr_with_voting(crop)
            
            print(f"[CAM2-OCR] ââ Frame {idx} result: {serial or '(no vote consensus)'}  ââ\n")
            ocr_details.append(f"Frame result: '{serial}'")
            
            if serial:
                all_serials.append(serial)

        # If we got confirmed results from any frames, use the first one
        # (they should all be the same if voting worked correctly)
        final_serial = all_serials[0] if all_serials else None
        
        # Save audit trail
        if final_serial and self.panel_folder and self.panel_folder != ".":
            try:
                details_file = os.path.join(self.panel_folder, "easyocr_readings.txt")
                with open(details_file, "w", encoding="utf-8") as f:
                    f.write(f"EasyOCR Voting-Based Readings\n")
                    f.write(f"Timestamp: {datetime.now().isoformat()}\n")
                    f.write(f"Method: Position-by-position voting (3 votes per position)\n")
                    f.write(f"Final Serial: {final_serial}\n")
                    f.write("\n".join(ocr_details))
                    f.write(f"\n\n=== FINAL RESULT ===\n{final_serial}\n")
                print(f"[CAM2-OCR] â Voting readings saved â easyocr_readings.txt")
            except Exception as e:
                print(f"[CAM2-OCR] Error saving readings: {e}")
        
        return final_serial

    # âââââââââââââââââââââââââââââââââââââââââââââââââââââââââ
    #  CONFIRM + SAVE RESULT
    # âââââââââââââââââââââââââââââââââââââââââââââââââââââââââ

    def _rename_folder_with_serial(self, folder: str, serial: str) -> str:
        """
        Rename panel folder and any PDF inside it to include serial number.
        e.g. SSP-SEQ_191459 â 123456789A_191459
        Returns new folder path (or original if rename fails).
        """
        if not folder or folder == "." or not os.path.isdir(folder):
            return folder
        try:
            parent   = os.path.dirname(folder)
            basename = os.path.basename(folder)
            # Replace leading token (SSP-SEQ or anything before _) with serial
            parts    = basename.split("_", 1)
            new_name = f"{serial}_{parts[1]}" if len(parts) == 2 else serial
            new_folder = os.path.join(parent, new_name)

            # Rename any PDF inside before renaming folder
            for f in os.listdir(folder):
                if f.endswith(".pdf"):
                    old_pdf = os.path.join(folder, f)
                    pdf_parts = f.rsplit("_", 1)
                    new_pdf_name = (f"{serial}_{pdf_parts[1]}"
                                   if len(pdf_parts) == 2
                                   else f"{serial}.pdf")
                    try:
                        os.rename(old_pdf,
                                  os.path.join(folder, new_pdf_name))
                        print(f"[CAM2] ð PDF renamed â {new_pdf_name}")
                    except Exception as pe:
                        print(f"[CAM2] PDF rename failed: {pe}")

            os.rename(folder, new_folder)
            print(f"[CAM2] ð Folder renamed â {new_name}")
            return new_folder
        except Exception as e:
            print(f"[CAM2] Folder rename failed: {e}")
            return folder

    def _confirm_serial(self, serial: str,
                        panel_folder: str = None,
                        session_id: int = None):
        """
        TASK 1 / TASK 7 FIX: session_id check is atomic with _panel_session_id.
        panel_folder and session_id always come from the queue item so Panel A
        serial can NEVER be written to Panel B folder.
        - session_id: compared to _panel_session_id under lock; stale results
          are discarded.
        - panel_folder: folder active at CAPTURE time (not at confirm time).
        """
        # ── Validate session under lock to prevent TOCTOU race ──────────
        with self._lock:
            cur_session = self._panel_session_id
            if session_id is not None and session_id != cur_session:
                print(f"[CAM2] Serial '{serial}' DISCARDED — stale session "
                      f"(item={session_id} current={cur_session})",
                      flush=True)
                return
            if self.ocr_done:
                return
            self.ocr_done      = True
            self.serial_number = serial
            self.status        = f"Done: {serial}"
            self._is_scanning  = False
            self.is_scanning   = False

        # Lock already acquired above in the combined session+done check.

        print("━" * 64, flush=True)
        print(f"[CAM2] ✅ Serial CONFIRMED → {serial}", flush=True)
        print(f"[CAM2]    ocr_done=True  is_scanning=False", flush=True)
        print(f"[CAM2]    UI will show serial on next /api/cam2_status poll", flush=True)
        print("━" * 64, flush=True)

        # FIX 2: Never fall back to self.panel_folder.
        # panel_folder is the capture-time folder from the queue item and is
        # the ONLY safe source. If it is missing/invalid, we refuse to write
        # rather than risk writing Panel A results into Panel B folder.
        if not panel_folder or panel_folder == ".":
            print(
                "[OCR] No valid capture-time folder supplied. "
                "Refusing to write OCR result to disk.",
                flush=True
            )
        else:
            folder = panel_folder
            print(f"[OCR] Saving serial to {folder} | session={session_id}",
                  flush=True)   # FIX 5: saving log
            try:
                os.makedirs(folder, exist_ok=True)
                with open(os.path.join(folder, "serial_ocr_result.txt"),
                          "w", encoding="utf-8") as _rf:
                    _rf.write(f"Serial:    {serial}\n"
                              f"Timestamp: {datetime.now().isoformat()}\n"
                              f"Session:   {session_id}\n"
                              f"Method:    SSP_TAILGATE_SERIAL.pt + PaddleOCR\n")
                print(f"[OCR] serial_ocr_result.txt written to "
                      f"{os.path.basename(folder)}", flush=True)
            except Exception as _e:
                print(f"[CAM2] result write error: {_e}", flush=True)



        # FIX 3: re-validate session before firing the callback.
        # Between the lock release above and here, reset_for_new_panel()
        # may have incremented _panel_session_id. Firing the callback with
        # stale session data would update Panel B state with Panel A results.
        with self._lock:
            _cb_ok = (session_id is None or
                      session_id == self._panel_session_id)
        if not _cb_ok:
            print(
                f"[CAM2] Callback skipped — stale session "
                f"(item={session_id} current={self._panel_session_id})",
                flush=True
            )
        elif self.on_serial_detected:
            try:
                self.on_serial_detected(serial)
            except Exception as e:
                print(f"[CAM2] Callback error: {e}")
                print(f"[CAM2] Callback error: {e}")

    # âââââââââââââââââââââââââââââââââââââââââââââââââââââââââ
    #  INTERVAL FRAMES  (PDF audit)
    # âââââââââââââââââââââââââââââââââââââââââââââââââââââââââ

    def _save_interval_frame(self, frame, num, saved_set):
        for attempt in range(1,4):
            try:
                if not self.panel_folder or self.panel_folder == ".": return
                os.makedirs(self.panel_folder, exist_ok=True)
                ts = datetime.now().strftime("%H%M%S")
                fp = os.path.join(self.panel_folder,
                                  f"SSP-SEQ_OCR_Frame_{num}_{ts}.jpg")
                if cv2.imwrite(fp, frame):
                    saved_set.add(num)
                    print(f"[CAM2] Interval {num}: {os.path.basename(fp)}")
                    return
            except OSError as e:
                if e.errno == 28:
                    print("[CAM2] â DISK FULL"); return
            except Exception as e:
                print(f"[CAM2] Save error (attempt {attempt}): {e}")
            time.sleep(0.5)

    # âââââââââââââââââââââââââââââââââââââââââââââââââââââââââ
    #  YOLO INFERENCE THREAD  (decoupled from main loop)
    # âââââââââââââââââââââââââââââââââââââââââââââââââââââââââ

    def _yolo_infer_thread(self):
        """
        Dedicated thread for SSP_TAILGATE_SERIAL.pt inference.
        Reads latest frame â runs detection â updates UI result.
        When serial detected AND scanning active â pushes crop to
        _ocr_crop_queue for immediate OCR processing (video_test_03_cv2.py style).

        FIX: Use frame-ID tracking instead of clearing _yolo_latest_frame=None.
        Clearing caused the main loop to see None and skip feeding the YOLO
        thread new frames, creating long gaps with no UI update. Now the
        thread checks _yolo_last_id vs _yolo_processed_id to detect new frames.
        
        FIX-10: Increased _YOLO_SKIP from 2 to 4 (every 4th frame) to reduce
        camera lag on Pi. With 30fps camera, this is 7.5 inferences/sec which
        is sufficient for real-time detection while keeping Pi responsive.
        """
        _YOLO_SKIP = 2   # every 2nd frame (was 4) â halves annotation lag on Pi

        while self.running:
            # ✅ FIX: removed _yolo_active sleep — YOLO always runs

            # ââ Check if a new frame is available without clearing it ââ
            with self._yolo_frame_lock:
                cur_id = self._yolo_last_id
                frame  = self._yolo_latest_frame  # do NOT clear â main loop updates it

            if frame is None or cur_id == self._yolo_processed_id:
                time.sleep(0.02)
                continue

            # Skip frames to reduce CPU (run YOLO every _YOLO_SKIP frames received)
            if cur_id % _YOLO_SKIP != 0:
                self._yolo_processed_id = cur_id
                time.sleep(0.005)
                continue

            self._yolo_processed_id = cur_id

            # ── Check if UI is active or scanning is active ──
            # Only run inference if the UI is actively pulling frames (video feed is active)
            # or if an OCR scan is explicitly active (like during an upload).
            last_ui = getattr(self, '_last_ui_poll_ts', 0)
            ui_active = (time.time() - last_ui) < 2.0
            
            if not (ui_active or self._is_scanning or (
                    (self._yolo_active or getattr(self, '_extra_scan_enabled', False))
                    and self._active_extra_side != 'done')):
                # Clear UI result so stale box doesn't stay
                with self._yolo_result_lock:
                    self._yolo_latest_result = (None, 0, 0, 0, 0, False)
                time.sleep(0.1)
                continue

            try:
                crop, x1, y1, x2, y2, detected = \
                    self._run_yolo_on_frame(frame)



                # Update UI annotation result
                with self._yolo_result_lock:
                    self._yolo_latest_result = (crop, x1, y1, x2, y2, detected)

                # ââ Push crop to OCR queue (video_test_03_cv2.py style) ââ
                # Every detected frame goes immediately to OCR worker for
                # voting. Don't wait for 3 slots â process each frame now.
                if (detected
                        and crop is not None
                        and not self.ocr_done):

                    if not self._is_scanning:
                        _conf = (self._latest_det[4]
                                 if self._latest_det is not None else 0.0)
                        print(f"[CAM2-OCR] 🚀 STARTING OCR FROM CAMERA2 SERIAL DETECTION (conf={_conf:.3f}, folder={self.panel_folder})",
                              flush=True)
                        self.start_ocr()

                    _now = time.time()
                    # ── Capture up to 3 candidate frames with 120ms interval gate ──
                    if self._ocr_crop_queue.qsize() < 2 and (_now - getattr(self, '_last_candidate_ts', 0.0) >= 0.12):
                        self._last_candidate_ts = _now
                        ih, iw = frame.shape[:2]
                        ex1, ey1 = max(0, x1), max(0, y1)
                        ex2, ey2 = min(iw, x2), min(ih, y2)
                        exact_crop = frame[ey1:ey2, ex1:ex2].copy()
                        if exact_crop.size == 0:
                            exact_crop = crop.copy()
                        _c_sharp = sharpness_score(exact_crop)

                        with self._candidate_lock:
                            self._candidate_crops.append({
                                'crop':       exact_crop,
                                'full_frame': frame.copy(),
                                'sharp':      _c_sharp,
                                'x1': ex1, 'y1': ey1, 'x2': ex2, 'y2': ey2,
                                'session_id': self._panel_session_id,
                                'folder':     self.panel_folder,
                                'capture_ts': _now,
                            })
                            c_count = len(self._candidate_crops)
                            print(f"[CAM2] Candidate crop {c_count}/3 captured (sharp={_c_sharp:.1f})", flush=True)
                            first_cand_ts = self._candidate_crops[0].get('capture_ts', _now)
                            if c_count >= 3 or (c_count >= 1 and (_now - first_cand_ts) >= 0.8):
                                batch = list(self._candidate_crops[:3])
                                self._candidate_crops = []
                                try:
                                    self._ocr_crop_queue.put_nowait(batch)
                                    print(f"[CAM2] {len(batch)} candidate(s) queued for OCR confirmation", flush=True)
                                except Exception as e:
                                    print(f"[CAM2-YOLO] Queue push error: {e}")
                elif detected and crop is not None and not self._is_scanning:
                    print(f"[CAM2-YOLO] Detection ready but _is_scanning=False (waiting for start_ocr)")
                elif not detected:
                    if cur_id % 30 == 0:  # Log every 30 frames
                        print(f"[CAM2-YOLO] No bc4i-serial detection @ frame {cur_id}")
                    # Flush partial serial candidates (1-2 frames) if target moved out of view
                    with self._candidate_lock:
                        if self._candidate_crops:
                            first_cand_ts = self._candidate_crops[0].get('capture_ts', time.time())
                            if (time.time() - first_cand_ts) >= 0.8:
                                batch = list(self._candidate_crops[:3])
                                self._candidate_crops = []
                                try:
                                    self._ocr_crop_queue.put_nowait(batch)
                                    print(f"[CAM2] Flushed {len(batch)} buffered candidate(s) for OCR", flush=True)
                                except Exception as e:
                                    print(f"[CAM2-YOLO] Flush queue push error: {e}")

                # ── Queue OCR extraction for 'model' and 'Screw_Hardness' (Right first, then Left) ──
                with self._det_lock:
                    extra_crops = dict(getattr(self, '_latest_extra_crops', {}) or {})

                with self._lock:
                    cur_side = self._active_extra_side
                    awaiting_sw = self._awaiting_side_switch
                    side_complete_ts = self._side_complete_ts
                    extra_enabled = self._extra_scan_enabled
                side_scan_on = bool(self._is_scanning or self._yolo_active or extra_enabled)

                if awaiting_sw and side_scan_on:
                    abs_secs, cool_secs = _get_side_switch_settings()
                    _now_sw = time.time()
                    if extra_crops:
                        self._no_extra_det_since = 0.0
                    else:
                        if self._no_extra_det_since <= 0.0:
                            self._no_extra_det_since = _now_sw
                        if ((_now_sw - side_complete_ts) >= cool_secs
                                and (_now_sw - self._no_extra_det_since) >= abs_secs):
                            with self._lock:
                                if self._awaiting_side_switch:
                                    self._awaiting_side_switch = False
                                    self._active_extra_side = 'left'
                                    self._no_extra_det_since = 0.0
                                    self._reset_current_side_buffers()
                                    _sw_ok = True
                                else:
                                    _sw_ok = False
                            if _sw_ok:
                                print(
                                    f"[CAM2-OCR] Right side complete -> switched active scan to LEFT side "
                                    f"(cooldown={cool_secs:.1f}s, absence={abs_secs:.1f}s)",
                                    flush=True,
                                )
                                self._invoke_field_cb('__side_switch__', 'left', 'left')
                elif (cur_side in ('right', 'left')
                        and not awaiting_sw
                        and (extra_crops or any(self._extra_candidates.values()))
                        and side_scan_on):
                    _now_ext = time.time()
                    win_secs, interval_secs, cand_target, _ = _get_extra_ocr_settings()
                    for fkey in ('model', 'Screw_Hardness'):
                        with self._lock:
                            if self._active_extra_side != cur_side or self._awaiting_side_switch:
                                break
                            if self._extra_done.get(fkey, False) or self._extra_queued.get(fkey, False):
                                continue
                            cands = self._extra_candidates.setdefault(fkey, [])
                            if fkey in extra_crops and self._extra_first_seen_ts.get(fkey, 0.0) <= 0.0:
                                self._extra_first_seen_ts[fkey] = _now_ext
                            if (fkey in extra_crops
                                    and (_now_ext - self._extra_last_ts.get(fkey, 0.0) >= interval_secs)):
                                self._extra_last_ts[fkey] = _now_ext
                                if not cands:
                                    self._extra_first_ts[fkey] = _now_ext
                                ex_entry = extra_crops[fkey]
                                ex_crop = ex_entry['crop']
                                ex_sharp = sharpness_score(ex_crop)
                                cands.append({
                                    'crop': ex_crop,
                                    'sharp': ex_sharp,
                                    'conf': ex_entry['conf'],
                                })
                            first_ext_ts = self._extra_first_ts.get(fkey, 0.0)
                            should_queue = (
                                cands and self._ocr_crop_queue.qsize() < 40 and
                                (len(cands) >= cand_target or (first_ext_ts > 0.0 and (_now_ext - first_ext_ts) >= win_secs))
                            )
                            batch_ext = None
                            if should_queue:
                                batch_ext = list(cands[:cand_target])
                                self._extra_candidates[fkey] = []
                                self._extra_first_ts[fkey] = 0.0
                                self._extra_queued[fkey] = True
                        if batch_ext is not None:
                            try:
                                self._ocr_crop_queue.put_nowait({
                                    'kind': 'extra_ocr',
                                    'field': fkey,
                                    'side': cur_side,
                                    'crops': batch_ext,
                                    'session_id': self._panel_session_id,
                                    'folder': self.panel_folder,
                                })
                                print(f"[CAM2] Queued [{cur_side.upper()}] {fkey} OCR extraction batch ({len(batch_ext)}/{cand_target} crop(s))", flush=True)
                            except Exception as e_ext:
                                with self._lock:
                                    if self._active_extra_side == cur_side:
                                        self._extra_queued[fkey] = False
                                print(f"[CAM2-YOLO] Extra OCR queue push error ({cur_side}/{fkey}): {e_ext}")

            except Exception as e:
                import traceback
                print(f"[CAM2-YOLO-THREAD] ❌ {e}", flush=True)
                traceback.print_exc()

    # âââââââââââââââââââââââââââââââââââââââââââââââââââââââââ
    #  MAIN LOOP
    # âââââââââââââââââââââââââââââââââââââââââââââââââââââââââ

    def _main_loop(self):
        is_rtsp_or_net = bool(self.url and str(self.url).startswith(('rtsp', 'http')))
        if not is_rtsp_or_net:
            with ffmpeg_env_lock:
                os.environ.pop("OPENCV_FFMPEG_CAPTURE_OPTIONS", None)

        print(f"[CAM2-MAINLOOP] Starting frame reader for: {self.url[:80] if self.url else 'Not set'}")

        self._cap = (self.open_cap_fn(self.url)
                     if self.open_cap_fn
                     else _FFmpegCapture(self.url))
        
        print(f"[CAM2-MAINLOOP] â Capture device initialized, reading frames...")

        _last_good_ts   = None
        _RECONNECT_SECS = 12.0
        _scan_active    = False
        _scan_start_ts  = None
        _last_ocr_ts    = 0.0
        _frame_count    = 0

        is_file = False
        target_fps = 25.0
        if self.url and not str(self.url).startswith(('rtsp', 'http')):
            is_file = True
            if hasattr(self._cap, 'get'):
                fps = self._cap.get(cv2.CAP_PROP_FPS)
                if fps and fps > 0:
                    target_fps = fps

        last_read_time = time.time()

        while self.running:
            try:
                if is_file:
                    interval = 1.0 / target_fps
                    elapsed = time.time() - last_read_time
                    if elapsed < interval:
                        time.sleep(interval - elapsed)
                last_read_time = time.time()

                cap = self._cap
                if cap is None:
                    break
                ok, frame = cap.read()

                # Loop file if ended
                if not ok and is_file and hasattr(cap, 'set'):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                
                # Log first successful frame
                if ok and frame is not None:
                    _frame_count += 1
                    if _frame_count == 1:
                        fh, fw = frame.shape[:2]
                        print(f"[CAM2-MAINLOOP] ð¹ First frame received! Resolution: {fw}Ã{fh}")

                # ââ Reconnect âââââââââââââââââââââââââââââââââ
                if not ok or frame is None or self._force_reconnect:
                    timeout = 3.0 if self._is_scanning else _RECONNECT_SECS
                    if (self._force_reconnect
                            or (_last_good_ts is not None
                                and time.time()-_last_good_ts > timeout)):
                        print("[CAM2-MAINLOOP] â ï¸ Reconnecting Camera-2...")
                        self._force_reconnect = False
                        try:
                            if hasattr(self._cap,'release'):
                                self._cap.release()
                        except Exception as e:
                            print(f'[CAM2] ERROR: {e}'); import traceback; traceback.print_exc()
                        time.sleep(2.0)
                        self._cap = (self.open_cap_fn(self.url)
                                     if self.open_cap_fn
                                     else _FFmpegCapture(self.url))
                        _last_good_ts = None
                    time.sleep(0.1)
                    continue

                _last_good_ts = time.time()
                self._last_good_ts_global = _last_good_ts
                with self._lock:
                    self.last_frame = frame

                # Count frames and log first arrival
                self._frame_count += 1
                if self._frame_count == 1:
                    fh, fw = frame.shape[:2]
                    print(f"[CAM2-MAINLOOP] ð¹ First Camera-2 frame: {fw}Ã{fh}  "
                          f"SSP_TAILGATE_SERIAL.pt {'loaded â' if self.serial_detector is not None else 'loading...'}")

                # ââ FAST PATH: push raw frame to UI immediately ââââââ
                # _raw_frame is used by get_annotated_frame_with_det()
                # as a fallback when _latest_frame (set by YOLO thread)
                # is not yet available. This guarantees the stream
                # shows live video from the very first frame received,
                # with no waiting for YOLO to load or run.
                with self._raw_frame_lock:
                    self._raw_frame = frame

                # ââ Feed latest frame to YOLO thread (non-blocking) ââ
                # YOLO inference runs in _yolo_infer_thread â never blocks
                # the main loop, keeping Camera-2 stream smooth.
                # ✅ FIX: always feed frames to YOLO thread
                with self._yolo_frame_lock:
                    self._yolo_latest_frame = frame
                    self._yolo_last_id += 1

                # ââ Read latest YOLO result (non-blocking) âââââ
                with self._yolo_result_lock:
                    crop, x1, y1, x2, y2, yolo_detected = \
                        self._yolo_latest_result

                # ââ Not scanning â skip slot/OCR logic ââââââââ
                if not self._is_scanning:
                    _scan_active = False
                    time.sleep(0.002)
                    continue

                # ââ Folder guard ââââââââââââââââââââââââââââââ
                if not is_file and (not self.panel_folder or self.panel_folder == "."):
                    if not self.ocr_done:
                        self.status = "Waiting for folder..."
                    time.sleep(0.05)
                    continue

                # ââ New scan ââââââââââââââââââââââââââââââââââ
                if not _scan_active:
                    _scan_active   = True
                    _scan_start_ts = time.time()
                    _last_ocr_ts   = 0.0
                    print("[CAM2] ð Scan started â "
                          "waiting for SSP_TAILGATE_SERIAL.pt detections")

                elapsed = time.time() - _scan_start_ts

                # ââ Serial-appeared frames â MAIN folder (2 frames only) âââââ
                # Save exactly 2 frames to the panel root when YOLO first detects
                # the serial_number class.  No OCR_Frame / interval files any more.
                # Frame 1 = first detection moment
                # Frame 2 = sharpest detection frame seen so far
                if yolo_detected:
                    self._save_serial_appeared_frame(frame, crop, x1, y1, x2, y2)

                # ââ Progressive capture slots (YOLO ONLY - no ROI fallback) ââ
                # FIX-16: STRICT - only save crops from actual SSP_TAILGATE_SERIAL.pt detection
                # Remove ROI fallback from _save_slot_to_disk since serial_captures
                # must contain EXACT detection locations, not generic ROI regions
                if yolo_detected:
                    self._try_fill_slot(frame, crop,
                                        x1, y1, x2, y2, elapsed)
                    filled = sum(self._slots_saved)
                    self.status = (f"Capturing {filled}/"
                                   f"{self.BEST_FRAME_COUNT} frames [YOLO]...")
                    print(f"[CAM2] YOLO Detection â @ {elapsed:.1f}s â saving exact crop")

                elif not yolo_detected:
                    time_since_detect = elapsed - (self._last_yolo_detect_ts or 0.0)
                    self.status = f"Waiting for serial detection ({time_since_detect:.1f}s)..."

                # ââ Signal OCR worker once all 3 slots filled âââââââââ
                # The OCR worker runs in its own thread â the main loop
                # continues processing frames and running YOLO uninterrupted.
                # FIX-15: Guaranteed trigger even if slots filled quickly
                if (self._all_slots_filled()
                        and not self.ocr_done
                        and not self._ocr_running):
                    self._ocr_running = True
                    self.status = "OCR running in background..."
                    print(f"\n[CAM2] ð¯ ALL {self.BEST_FRAME_COUNT} SLOTS FILLED")
                    print(f"[CAM2] ð TRIGGERING EasyOCR WORKER NOW")
                    filled = sum(self._slots_saved)
                    print(f"[CAM2]    Slots: {self._slots_saved}")
                    print(f"[CAM2]    Queue size: {self._ocr_crop_queue.qsize()}")
                    # FIX 1c: _ocr_event.set() removed. Worker is queue-driven.
                    # Crop was already placed in _ocr_crop_queue by
                    # _yolo_infer_thread; no event signal needed.
                    print(f"[CAM2] OCR queue size after slot fill: {self._ocr_crop_queue.qsize()}")

                time.sleep(0.005)   # 200fps cap (was 0.02/50fps) â _raw_frame now
                                    # updates every 5ms â UI gets fresher frames

            except Exception as e:
                print(f"[CAM2] Loop error: {e}")
                time.sleep(0.5)

    # âââââââââââââââââââââââââââââââââââââââââââââââââââââââââ
    #  OCR WORKER THREAD
    #  Runs independently â never blocks main loop or YOLO inference
    # âââââââââââââââââââââââââââââââââââââââââââââââââââââââââ

    def _process_extra_ocr_batch(self, _raw: dict, cur_session: int):
        """Process a queued side-scoped 'model' or 'Screw_Hardness' OCR crop batch safely."""
        field_name = _raw.get('field', '')
        item_side = _raw.get('side', 'right')
        item_session = _raw.get('session_id', cur_session)
        item_folder = _raw.get('folder') or self.panel_folder or '.'
        crops_list = list(_raw.get('crops') or [])
        with self._lock:
            if (item_session != cur_session
                    or item_side != self._active_extra_side
                    or self._awaiting_side_switch
                    or self._extra_done.get(field_name, False)):
                return

        def _eval_extra_crop(crp, idx: int):
            return extract_extra_field_from_crop(
                field_name,
                crp,
                ocr_fn=lambda img: _call_ocr_service(
                    img,
                    include_spaced=True,
                    is_running_fn=lambda: self.running,
                ),
                idx=idx,
                save_debug=True,
                crop_prefix=f"{item_side}_{field_name}",
            )

        win_secs, _, cand_target, min_votes = _get_extra_ocr_settings()
        crops_list.sort(key=lambda c: c.get('sharp', 0.0), reverse=True)
        votes = self._extra_votes.setdefault(field_name, Counter())
        confirmed_val = ""

        for idx, citem in enumerate(crops_list[:cand_target], start=1):
            t_val, t_sc = _eval_extra_crop(citem.get('crop'), idx)
            if t_val:
                votes[t_val] += 1
                if t_sc > self._extra_best_score.get(field_name, 0.0):
                    self._extra_best_score[field_name] = t_sc
                    self._extra_best_val[field_name] = t_val
                if votes[t_val] >= min_votes:
                    confirmed_val = t_val
                    break

        if not confirmed_val and votes:
            top_rv, top_cnt = votes.most_common(1)[0]
            first_seen = self._extra_first_seen_ts.get(field_name, 0.0)
            elapsed_seen = (time.time() - first_seen) if first_seen > 0.0 else 0.0
            best_sc = self._extra_best_score.get(field_name, 0.0)
            print(f"[CAM2-OCR] [{item_side.upper()}] {field_name} votes={dict(votes)} need={min_votes} elapsed={elapsed_seen:.2f}s/{win_secs:.1f}s", flush=True)
            if top_cnt >= min_votes:
                confirmed_val = top_rv
            elif elapsed_seen >= win_secs and (
                top_cnt >= max(2, min_votes - 1)
                or (best_sc >= 0.70 and len(top_rv) >= 1 and any(c.isalnum() for c in top_rv))
            ):
                confirmed_val = top_rv

        if confirmed_val:
            _side_now_complete = False
            with self._lock:
                if (item_session == self._panel_session_id
                        and item_side == self._active_extra_side
                        and not self._awaiting_side_switch):
                    self._extra_done[field_name] = True
                    if item_side in self._side_results:
                        self._side_results[item_side][field_name] = confirmed_val
                    if field_name == 'model':
                        self.model_name = confirmed_val
                    elif field_name == 'Screw_Hardness':
                        self.screw_hardness = confirmed_val
                    # Advance only after BOTH model and Screw_Hardness are extracted for the active side
                    if self._extra_done.get('model') and self._extra_done.get('Screw_Hardness'):
                        _side_now_complete = True
                        if item_side == 'right':
                            self._awaiting_side_switch = True
                            self._side_complete_ts = time.time()
                            self._no_extra_det_since = 0.0
                            self._extra_candidates = {'model': [], 'Screw_Hardness': []}
                        elif item_side == 'left':
                            self._active_extra_side = 'done'
                            self._extra_candidates = {'model': [], 'Screw_Hardness': []}
                    _cb_ok = True
                else:
                    _cb_ok = False
            if _cb_ok:
                print(f"[CAM2-OCR] [{item_side.upper()}] {field_name} extracted -> {confirmed_val}", flush=True)
                if _side_now_complete:
                    sr_copy = dict(self._side_results.get(item_side, {}))
                    print(f"[CAM2-OCR] [{item_side.upper()}] side fully detected (model={sr_copy.get('model','')}, hardness={sr_copy.get('Screw_Hardness','')})", flush=True)
                if item_folder and item_folder not in ('.', ''):
                    try:
                        with open(os.path.join(item_folder, "ocr_extraction_result.txt"), "a", encoding="utf-8") as ef:
                            ef.write(f"[{item_side.upper()}] {field_name}: {confirmed_val} ({datetime.now().isoformat()})\n")
                    except Exception:
                        pass
                try:
                    self._invoke_field_cb(field_name, confirmed_val, item_side)
                except Exception as cb_e:
                    print(f"[CAM2] on_field_ocr callback error: {cb_e}", flush=True)
        else:
            with self._lock:
                if item_session == self._panel_session_id and item_side == self._active_extra_side:
                    self._extra_queued[field_name] = False

    def _ocr_worker(self):
        """
        TASK 2 FIX: Immortal OCR worker.
        - Starts exactly once at __init__ and NEVER exits (except self.running=False).
        - Outer while-True wraps everything so an unhandled exception restarts the loop.
        - Every queue.get() is paired with queue.task_done().
        - Every exception is printed with full traceback.
        - Worker thread NEVER uses self.panel_folder for saving; it always uses
          item["panel_folder"] from the queue item (TASK 1 safety).
        """
        import time as _t
        import traceback as _tb

        print(
            f"[CAM2-OCR] 🚀 OCR Worker Started "
            f"id(self)={id(self)}",
            flush=True
        )

        # ── TASK 2: outer immortal loop — worker NEVER exits silently ─────────
        while self.running:
            try:

                # Quick non-blocking /health check (don't stall queue 30s on startup)
                if _REQUESTS_OK:
                    try:
                        _rr = _requests_mod.get(OCR_SERVICE_URL + "/health", timeout=0.5)
                        if _rr.status_code in (200, 202):
                            print("[CAM2-OCR] OCR service reachable -- starting", flush=True)
                    except Exception:
                        print("[CAM2-OCR] OCR service not yet ready — worker will retry / use fallback", flush=True)

                if not self.running:
                    print("[CAM2-OCR] Worker stopped before service ready",
                          flush=True)
                    break

                _frame = 0

                # ── Inner processing loop ─────────────────────────────────────
                while self.running:
                    _raw = None
                    try:
                        # 1. Log queue state before blocking (only if queue has items)
                        if self._ocr_crop_queue.qsize() > 0:
                            print(
                                f"[CAM2-OCR] Crop queue ready: "
                                f"Queue={self._ocr_crop_queue.qsize()}",
                                flush=True
                            )

                        # 2. Block until a crop batch arrives (1s timeout to check running)
                        try:
                            _raw = self._ocr_crop_queue.get(timeout=1)
                        except _queue_mod.Empty:
                            continue

                        # ── Helper for calling OCR microservice (port 5001) ──
                        def _eval_crop_for_ocr(crp):
                            if crp is None or crp.size == 0:
                                return "", 0.0, None
                            ch, cw = crp.shape[:2]
                            import cv2 as _cv2
                            if ch < 40:
                                ocr_inp = _cv2.resize(crp, (cw * 2, ch * 2), interpolation=_cv2.INTER_CUBIC)
                            else:
                                ocr_inp = crp
                            _c_res = _call_ocr_service(ocr_inp, is_running_fn=lambda: self.running)
                            rt, sc = _c_res[0], _c_res[1]
                            sn = _c_res[2] if len(_c_res) > 2 else None
                            sn = sn or (_normalize_serial_candidate(rt, sc) if rt else None)
                            if not sn:
                                gray_s = _cv2.cvtColor(ocr_inp, _cv2.COLOR_BGR2GRAY) if ocr_inp.ndim == 3 else ocr_inp
                                clahe_s = _cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray_s)
                                blur_s = _cv2.GaussianBlur(clahe_s, (0, 0), 1.5)
                                shp_s = np.clip(_cv2.addWeighted(clahe_s, 2.0, blur_s, -1.0, 0), 0, 255).astype(np.uint8)
                                _c_res2 = _call_ocr_service(shp_s, is_running_fn=lambda: self.running)
                                rt2, sc2 = _c_res2[0], _c_res2[1]
                                sn2 = _c_res2[2] if len(_c_res2) > 2 else None
                                sn2 = sn2 or (_normalize_serial_candidate(rt2, sc2) if rt2 else None)
                                if sn2 or sc2 > sc:
                                    rt, sc, sn = (rt2 or rt), max(sc, sc2), (sn2 or sn)
                            return rt, sc, sn

                        cur_session = self._panel_session_id

                        # ── Handle 'model' / 'Screw_Hardness' OCR batch ───────
                        if isinstance(_raw, dict) and _raw.get('kind') == 'extra_ocr':
                            self._process_extra_ocr_batch(_raw, cur_session)
                            self._ocr_crop_queue.task_done()
                            continue

                        # ── Handle Candidate Batch (1..3 crops, 3:2 Voting Ratio) ───────
                        if isinstance(_raw, list) and len(_raw) >= 1:
                            batch = _raw
                            item_session = batch[0].get('session_id', cur_session)
                            item_folder = batch[0].get('folder') or self.panel_folder or '.'

                            if self.ocr_done:
                                print("[CAM2-OCR] ocr_done=True — skip batch", flush=True)
                                self._ocr_crop_queue.task_done()
                                continue

                            if item_session != cur_session:
                                print(f"[OCR] STALE BATCH DISCARDED item_session={item_session} current={cur_session}", flush=True)
                                self._ocr_crop_queue.task_done()
                                continue

                            # 1. Sort candidates by sharpness score (descending)
                            batch.sort(key=lambda c: c['sharp'], reverse=True)
                            best_1 = batch[0]
                            best_2 = batch[1] if len(batch) >= 2 else batch[0]
                            cand_3 = batch[2] if len(batch) >= 3 else best_2

                            # 2. Save up to 2 best exact crops + full picture when valid panel folder exists
                            if item_folder and item_folder not in ('.', ''):
                                serial_dir = os.path.join(item_folder, "serial_captures")
                                try:
                                    os.makedirs(serial_dir, exist_ok=True)
                                    crop1_path = os.path.join(serial_dir, "CAM2_Crop_1.jpg")
                                    crop2_path = os.path.join(serial_dir, "CAM2_Crop_2.jpg")
                                    cv2.imwrite(crop1_path, best_1['crop'], [cv2.IMWRITE_JPEG_QUALITY, 95])
                                    cv2.imwrite(crop2_path, best_2['crop'], [cv2.IMWRITE_JPEG_QUALITY, 95])
                                    self.cam2_roi_path = crop1_path

                                    if 'full_frame' in best_1 and best_1['full_frame'] is not None:
                                        best_full_path = os.path.join(serial_dir, "CAM2_Best_Full.jpg")
                                        cv2.imwrite(best_full_path, best_1['full_frame'], [cv2.IMWRITE_JPEG_QUALITY, 95])
                                        self.cam2_raw_path = best_full_path
                                    else:
                                        self.cam2_raw_path = crop1_path
                                except Exception as se:
                                    print(f"[CAM2] Error saving serial captures: {se}", flush=True)

                            # 3. OCR Evaluation
                            cfg = _get_app_config()
                            parallel_eval = bool(cfg.get("ocr_parallel_evaluation", True))
                            t_eval_start = time.time()

                            if len(batch) == 1:
                                raw1, sc1, s1 = _eval_crop_for_ocr(best_1['crop'])
                                raw2, sc2, s2 = "", 0.0, None
                            elif parallel_eval:
                                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
                                    fut1 = executor.submit(_eval_crop_for_ocr, best_1['crop'])
                                    fut2 = executor.submit(_eval_crop_for_ocr, best_2['crop'])
                                    raw1, sc1, s1 = fut1.result()
                                    raw2, sc2, s2 = fut2.result()
                            else:
                                raw1, sc1, s1 = _eval_crop_for_ocr(best_1['crop'])
                                raw2, sc2, s2 = _eval_crop_for_ocr(best_2['crop'])

                            if s1 or s2:
                                self.partial_serial = s1 or s2
                            elif raw1 or raw2:
                                _raw_clean = re.sub(r'[^A-Za-z0-9\-]', '', (raw1 or raw2)).upper()
                                if len(_raw_clean) >= 3:
                                    self.partial_serial = _raw_clean

                            print(f"[CAM2-VOTE] Crop 1 result: raw={repr(raw1)} score={sc1:.2f} -> serial={s1}", flush=True)
                            if len(batch) >= 2:
                                print(f"[CAM2-VOTE] Crop 2 result: raw={repr(raw2)} score={sc2:.2f} -> serial={s2}", flush=True)
                            print(f"[CAM2-VOTE] Evaluated in {time.time() - t_eval_start:.2f}s", flush=True)

                            confirmed_serial = None
                            consensus_reason = ""
                            raw3, sc3, s3 = "", 0.0, None

                            if s1 and s2 and s1 == s2:
                                confirmed_serial = s1
                                consensus_reason = f"2/2 match between Best Crop 1 and Best Crop 2 ({s1})"
                                print(f"[CAM2-VOTE] 3:2 CONFIRMED: {consensus_reason}", flush=True)
                            else:
                                if len(batch) >= 3:
                                    raw3, sc3, s3 = _eval_crop_for_ocr(cand_3['crop'])
                                    print(f"[CAM2-VOTE] Crop 3 result: raw={repr(raw3)} score={sc3:.2f} -> serial={s3}", flush=True)

                                valid_pairs = [(sv, scv) for sv, scv in [(s1, sc1), (s2, sc2), (s3, sc3)] if sv]
                                valid_list = [sv for sv, _ in valid_pairs]
                                counts = Counter(valid_list)
                                if counts:
                                    top_s, top_v = counts.most_common(1)[0]
                                    if top_v >= 2:
                                        confirmed_serial = top_s
                                        consensus_reason = f"2/3 match across candidates ({top_s} with {top_v} votes)"
                                        print(f"[CAM2-VOTE] CONFIRMED: {consensus_reason}", flush=True)

                                if not confirmed_serial and len(valid_list) >= 2:
                                    tens = [s for s in valid_list if len(s) == 10]
                                    if len(tens) >= 2:
                                        pos_chars = []
                                        all_ok = True
                                        for p in range(10):
                                            p_votes = Counter([s[p] for s in tens])
                                            p_top, p_cnt = p_votes.most_common(1)[0]
                                            if p_cnt >= 2:
                                                pos_chars.append(p_top)
                                            else:
                                                all_ok = False
                                                break
                                        if all_ok:
                                            composed = "".join(pos_chars)
                                            val_comp = _correct_serial(composed)
                                            if val_comp:
                                                confirmed_serial = val_comp
                                                consensus_reason = f"Position character voting confirmed ({val_comp})"
                                                print(f"[CAM2-VOTE] CONFIRMED: {consensus_reason}", flush=True)

                                if not confirmed_serial and valid_pairs:
                                    best_cand_s, best_cand_sc = max(valid_pairs, key=lambda x: x[1])
                                    if best_cand_sc >= 0.55:
                                        confirmed_serial = best_cand_s
                                        consensus_reason = f"High-confidence single candidate ({best_cand_s}, score={best_cand_sc:.2f})"
                                        print(f"[CAM2-VOTE] CONFIRMED: {consensus_reason}", flush=True)

                            if confirmed_serial:
                                self.partial_serial = confirmed_serial
                                # Write serial_ocr_result.txt in panel folder
                                if item_folder and item_folder not in ('.', ''):
                                    try:
                                        res_path = os.path.join(item_folder, "serial_ocr_result.txt")
                                        with open(res_path, "w", encoding="utf-8") as rf:
                                            rf.write(f"Serial:    {confirmed_serial}\n"
                                                     f"Timestamp: {datetime.now().isoformat()}\n"
                                                     f"Session:   {item_session}\n"
                                                     f"Ratio:     3:2 Voting Confirmation\n"
                                                     f"Method:    SSP_TAILGATE_SERIAL.pt + PaddleOCR (port 5001)\n"
                                                     f"Consensus: {consensus_reason}\n"
                                                     f"Crop 1:    {s1} (sharp={best_1['sharp']:.1f}, score={sc1:.2f}, raw={repr(raw1)})\n"
                                                     f"Crop 2:    {s2} (sharp={best_2['sharp']:.1f}, score={sc2:.2f}, raw={repr(raw2)})\n"
                                                     f"Crop 3:    {s3} (sharp={cand_3['sharp']:.1f}, score={sc3:.2f}, raw={repr(raw3)})\n")
                                        print(f"[CAM2] serial_ocr_result.txt written to {os.path.basename(item_folder)}", flush=True)
                                    except Exception as fe:
                                        print(f"[CAM2] Result file write error: {fe}", flush=True)

                                self._ocr_crop_queue.task_done()
                                self._confirm_serial(confirmed_serial, panel_folder=item_folder, session_id=item_session)
                                continue
                            else:
                                print(f"[CAM2-VOTE] ⚠️ Inconclusive 3:2 voting batch (s1={s1}, s2={s2}, s3={s3}). Retrying next 3 frames...", flush=True)
                                self.status = "Voting inconclusive, recapturing..."
                                self._ocr_crop_queue.task_done()
                                continue

                        # ── Legacy single item fallback ───────────────────────
                        elif isinstance(_raw, dict):
                            crop = _raw['crop']
                            item_session = _raw.get('session_id', cur_session)
                            item_folder = _raw.get('panel_folder') or self.panel_folder or '.'
                            if self.ocr_done or item_session != cur_session:
                                self._ocr_crop_queue.task_done()
                                continue
                            raw_t, sc, sn = _eval_crop_for_ocr(crop)
                            if sn:
                                self.partial_serial = sn
                                self._ocr_crop_queue.task_done()
                                self._confirm_serial(sn, panel_folder=item_folder, session_id=item_session)
                                continue
                            self._ocr_crop_queue.task_done()
                            continue
                        else:
                            self._ocr_crop_queue.task_done()
                            continue
                    except Exception as _inner_e:
                        # TASK 2: always call task_done even on exception
                        if _raw is not None:
                            try:
                                self._ocr_crop_queue.task_done()
                            except Exception:
                                pass
                        print(f"[OCR WORKER ERROR] {_inner_e}", flush=True)
                        _tb.print_exc()
                        _t.sleep(0.1)   # brief pause before retry

            except Exception as _outer_e:
                # TASK 2: outer catch — worker NEVER silently dies
                print(f"[OCR WORKER ERROR] Outer loop exception: {_outer_e}",
                      flush=True)
                _tb.print_exc()
                _t.sleep(1.0)   # wait before re-entering outer loop

        print("[CAM2-OCR] Worker thread exiting (self.running=False)", flush=True)


    def _basic_quality_ok(self, gray):
        if gray.std()<5 or gray.mean()<10 or gray.mean()>245:
            return False,"lighting"
        return True,"ok"

    def _background_audit(self, roi, serial, folder):
        try:
            log = [f"Audit: {serial}","="*20]
            for label,pimg in preprocess_engraved_metal(roi):
                log.append(f"[{label}] E={self._run_paddle_ocr(pimg)}")
            with open(os.path.join(folder,"cam2_ocr_audit.txt"),
                      "a",encoding="utf-8") as f:
                f.write("\n".join(log)+"\n\n")
        except Exception as e:
            print(f'[CAM2] ERROR: {e}'); import traceback; traceback.print_exc()


if __name__ == "__main__":
    pass



