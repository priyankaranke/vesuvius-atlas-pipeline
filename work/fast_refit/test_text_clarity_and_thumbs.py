#!/usr/bin/env python3
"""Unit & invariance tests for `text_clarity.py` and `inline_thumbs.py`."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

_THIS_DIR = Path(__file__).resolve().parent
_WORK_ROOT = _THIS_DIR.parent
for p in (str(_THIS_DIR), str(_WORK_ROOT / "dashboard")):
    if p not in sys.path and Path(p).exists():
        sys.path.insert(0, p)

import inline_thumbs
import text_clarity


def _synth_greek_column(h: int = 800, w: int = 800, angle_deg: float = 0.0) -> np.ndarray:
    """Synthesize a crisp 80x80 mm Greek-like text column at 10 px/mm (0.10 mm/px)."""
    img = np.zeros((h, w), dtype=np.float32)
    rng = np.random.default_rng(42)
    # 10 parallel text lines spaced ~5.5 mm (55 px), letters ~3.0 mm tall (30 px), strokes 3-4 px wide
    for row_i in range(10):
        y = 110 + row_i * 58
        x = 120
        for _ in range(14):
            ch_w = int(rng.integers(20, 32))
            ch_h = int(rng.integers(24, 32))
            kind = int(rng.integers(0, 5))
            t = 3
            if kind == 0:  # Π-like
                cv2.line(img, (x, y), (x, y + ch_h), 0.92, t)
                cv2.line(img, (x + ch_w, y), (x + ch_w, y + ch_h), 0.92, t)
                cv2.line(img, (x, y), (x + ch_w, y), 0.92, t)
            elif kind == 1:  # O-like
                cv2.ellipse(img, (x + ch_w // 2, y + ch_h // 2), (ch_w // 2, ch_h // 2), 0, 0, 360, 0.90, t)
            elif kind == 2:  # E-like
                cv2.line(img, (x, y), (x, y + ch_h), 0.93, t)
                cv2.line(img, (x, y), (x + ch_w, y), 0.93, t)
                cv2.line(img, (x, y + ch_h // 2), (x + ch_w - 4, y + ch_h // 2), 0.93, t)
                cv2.line(img, (x, y + ch_h), (x + ch_w, y + ch_h), 0.93, t)
            elif kind == 3:  # A/Λ-like
                cv2.line(img, (x, y + ch_h), (x + ch_w // 2, y), 0.91, t)
                cv2.line(img, (x + ch_w // 2, y), (x + ch_w, y + ch_h), 0.91, t)
                cv2.line(img, (x + 5, y + 2 * ch_h // 3), (x + ch_w - 5, y + 2 * ch_h // 3), 0.91, t)
            else:  # T/K-like
                cv2.line(img, (x, y), (x + ch_w, y), 0.92, t)
                cv2.line(img, (x + ch_w // 2, y), (x + ch_w // 2, y + ch_h), 0.92, t)
            x += ch_w + int(rng.integers(10, 18))
            if x > w - 140:
                break
    img = cv2.GaussianBlur(img, (3, 3), 0.65)
    if angle_deg != 0.0:
        M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle_deg, 1.0)
        img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0.0)
    return np.clip(img, 0.0, 1.0)


def test_clarity_discrimination():
    valid = np.ones((800, 800), dtype=bool)

    # 1. Crisp Greek text column
    greek = _synth_greek_column(800, 800, angle_deg=0.0)
    r_greek = text_clarity.compute_text_clarity(greek, valid=valid, mm_per_px=0.10)

    # 2. Rotated Greek text column (35 deg) -> rotation invariance
    greek_rot = _synth_greek_column(800, 800, angle_deg=35.0)
    r_rot = text_clarity.compute_text_clarity(greek_rot, valid=valid, mm_per_px=0.10)

    # 3. Different physical resolution (2x finer = 0.05 mm/px) -> scroll voxel invariance
    greek_hi = cv2.resize(greek, (1600, 1600), interpolation=cv2.INTER_LINEAR)
    r_hi = text_clarity.compute_text_clarity(greek_hi, valid=np.ones((1600, 1600), dtype=bool), mm_per_px=0.05)

    # 4. Giant amorphous noisy blob
    blob = np.zeros((800, 800), dtype=np.float32)
    cv2.circle(blob, (400, 400), 220, 0.88, -1)
    cv2.circle(blob, (280, 320), 140, 0.92, -1)
    blob = cv2.GaussianBlur(blob, (41, 41), 12.0)
    r_blob = text_clarity.compute_text_clarity(blob, valid=valid, mm_per_px=0.10)

    # 5. Washed-out grey fog
    rng = np.random.default_rng(7)
    fog = cv2.GaussianBlur(rng.uniform(0.25, 0.68, (800, 800)).astype(np.float32), (15, 15), 4.0)
    r_fog = text_clarity.compute_text_clarity(fog, valid=valid, mm_per_px=0.10)

    # 6. Sheet border false-positive edge halo only
    border = np.zeros((800, 800), dtype=np.float32)
    border[:5, :] = 0.95
    border[-5:, :] = 0.95
    border[:, :5] = 0.95
    border[:, -5:] = 0.95
    r_border = text_clarity.compute_text_clarity(border, valid=valid, mm_per_px=0.10)

    # 7. Blank dry papyrus
    r_blank = text_clarity.compute_text_clarity(np.zeros((800, 800), dtype=np.float32), valid=valid, mm_per_px=0.10)

    print("greek :", r_greek)
    print("rot35 :", r_rot)
    print("hi2x  :", r_hi)
    print("blob  :", r_blob)
    print("fog   :", r_fog)
    print("border:", r_border)
    print("blank :", r_blank)

    assert r_greek["text_clarity_score"] >= 55.0, f"Crisp Greek too low: {r_greek}"
    assert abs(r_greek["text_clarity_score"] - r_rot["text_clarity_score"]) < 10.0, "Rotation drift too large"
    assert abs(r_greek["text_clarity_score"] - r_hi["text_clarity_score"]) < 4.0, "Scale drift too large"
    assert r_blob["text_clarity_score"] < 10.0, f"Blob scored too high: {r_blob}"
    assert r_fog["text_clarity_score"] < 10.0, f"Fog scored too high: {r_fog}"
    assert r_border["text_clarity_score"] == 0.0, f"Border halo not suppressed: {r_border}"
    assert r_blank["text_clarity_score"] == 0.0, f"Blank not zero: {r_blank}"
    print("[PASS] test_clarity_discrimination")


def test_inline_thumbs_parity():
    import prebake_gallery_thumbs as pgt

    rng = np.random.default_rng(123)
    ct_u8 = rng.integers(0, 255, (1024, 900), dtype=np.uint8)
    st_u8 = np.clip((_synth_greek_column(1024, 900) * 255.0), 0, 255).astype(np.uint8)
    ct_u8[:100, :100] = 0
    st_u8[:100, :100] = 0

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        ct_png = td_p / "sheet_001_ct.png"
        st_png = td_p / "sheet_001_studio.png"
        Image.fromarray(ct_u8, mode="L").save(ct_png)
        Image.fromarray(st_u8, mode="L").save(st_png)

        dir_ref = td_p / "thumbs_ref"
        dir_inl = td_p / "thumbs_inl"
        ref_paths = pgt.render_sheet_thumbs(ct_png, st_png, dir_ref, "sheet_001", force=True)
        inl_res = inline_thumbs.emit_subturbo_v2_thumbs_inline(ct_u8, st_u8, dir_inl, "sheet_001")

        assert (dir_inl / ".thumb_version").read_text().strip() == "subturbo_v2"
        for k in ("overlay", "ct", "ink"):
            b_ref = ref_paths[k].read_bytes()
            b_inl = (dir_inl / inl_res[k]).read_bytes()
            assert b_ref == b_inl, f"Byte mismatch on {k}: {len(b_ref)} vs {len(b_inl)}"
    print("[PASS] test_inline_thumbs_parity (100% BYTE-IDENTICAL to prebake_gallery_thumbs!)")


if __name__ == "__main__":
    test_clarity_discrimination()
    test_inline_thumbs_parity()
