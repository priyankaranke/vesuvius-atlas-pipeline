#!/usr/bin/env python3
"""Inline `subturbo_v2` WebP gallery thumbnail writer for Studio post-processing.

Produces byte-exact `subturbo_v2` thumbnails under `<export_dir>/studio/thumbs/` directly
from in-memory `(ct_png_arr, st_png_arr)` uint8 arrays during Studio post-processing —
completely eliminating the separate post-hoc `prebake_gallery_thumbs.py` pass while
staying 100% compatible with `:8911` (`fast_gallery_server.py`).

Outputs per feuille:
  - `thumbs/<fid>_overlay.webp`  48% Google Turbo Submission overlay (per-sheet [q01, q995])
  - `thumbs/<fid>_ct.webp`       Grayscale CT unwrap preview (RGB)
  - `thumbs/<fid>_ink.webp`      Exact [q01, q995] Google Turbo Studio Ink heatmap
  - `thumbs/.thumb_version`      `subturbo_v2`
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, features as pil_features

THUMB_VERSION = "subturbo_v2"
THUMB_VERSION_FILE = ".thumb_version"
DEFAULT_MAX_SIZE = 768
DEFAULT_OPACITY = 0.48

_TURBO_COEF = np.array(
    [
        [0.13572138, 4.6153926, -42.66032258, 132.13108234, -152.94239396, 59.28637943],
        [0.09140261, 2.19418839, 4.84296658, -14.18503333, 4.27729857, 2.82956604],
        [0.1066733, 12.64194608, -60.58204836, 110.36276771, -89.90310912, 27.34824973],
    ],
    dtype=np.float64,
)


def _make_turbo_lut() -> np.ndarray:
    x = np.arange(256, dtype=np.float64) / 255.0
    v = np.stack([x**i for i in range(6)], axis=1) @ _TURBO_COEF.T
    return np.floor(255.0 * np.clip(v, 0.0, 1.0) + 0.5).astype(np.uint8)


TURBO_LUT = _make_turbo_lut()
HAS_WEBP = bool(pil_features.check("webp"))
THUMB_EXT = "webp" if HAS_WEBP else "jpg"


def ensure_thumb_version_marker(thumbs_dir: Path) -> Path:
    """Atomically ensure `thumbs_dir/.thumb_version` equals `subturbo_v2` (safe for parallel shards)."""
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    vp = thumbs_dir / THUMB_VERSION_FILE
    if vp.is_file():
        try:
            if vp.read_text(encoding="utf-8").strip() == THUMB_VERSION:
                return vp
        except OSError:
            pass
    tmp = vp.with_name(f".{vp.name}.{os.getpid()}.tmp")
    tmp.write_text(f"{THUMB_VERSION}\n", encoding="utf-8")
    os.replace(tmp, vp)
    return vp


def _compute_prob_window(p: np.ndarray, cov: np.ndarray) -> Tuple[float, float]:
    values = p[cov]
    if values.size:
        step = max(1, len(values) // 1_000_000)
        low, high = np.quantile(values[::step], [0.01, 0.995])
    else:
        low, high = 0.0, 1.0
    return (float(low), float(high)) if high > low else (0.0, 1.0)


def _quantize_turbo_index(p: np.ndarray, win: Tuple[float, float]) -> np.ndarray:
    q = np.rint(np.clip(p, 0.0, 1.0) * 65535.0).astype(np.uint16).astype(np.float64) / 65535.0
    span = max(1e-6, float(win[1]) - float(win[0]))
    return np.floor(255.0 * np.clip((q - float(win[0])) / span, 0.0, 1.0) + 0.5).astype(np.uint8)


def _save_thumb_atomic(img: Image.Image, dst: Path, *, quality: int = 86) -> None:
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    fmt = "WEBP" if dst.suffix.lower() == ".webp" else "JPEG"
    save_kw = {"quality": int(quality)}
    if fmt == "WEBP":
        save_kw["method"] = 4
    else:
        save_kw["optimize"] = True
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")
    img.save(tmp, format=fmt, **save_kw)
    os.replace(tmp, dst)


def emit_subturbo_v2_thumbs_inline(
    ct_u8: np.ndarray,
    st_u8: np.ndarray,
    thumbs_dir: Path,
    fid: str,
    *,
    max_size: int = DEFAULT_MAX_SIZE,
    opacity: float = DEFAULT_OPACITY,
) -> Dict[str, str]:
    """Render and atomically write `<fid>_{overlay,ct,ink}.webp` directly from in-memory arrays.

    Matches `work/dashboard/prebake_gallery_thumbs.py` (`subturbo_v2`) byte-for-byte
    in color LUT, `[q01, q995]` windowing, full-res composite + LANCZOS downsampling,
    and WebP encoding quality.
    """
    ensure_thumb_version_marker(thumbs_dir)

    h0, w0 = ct_u8.shape[:2]
    scale = min(1.0, float(max_size) / float(max(w0, h0, 1)))
    tw = max(1, int(round(w0 * scale)))
    th = max(1, int(round(h0 * scale)))
    need_resize = (w0, h0) != (tw, th)

    cov_mask = (ct_u8 > 0) | (st_u8 > 0)
    p = st_u8.astype(np.float64) / 255.0
    win = _compute_prob_window(p, cov_mask)
    idx = _quantize_turbo_index(p, win)
    turbo_rgb = TURBO_LUT[idx]

    # 1. 48% Submission Turbo overlay
    ct_rgb = np.repeat(ct_u8[..., None], 3, axis=-1)
    op = float(np.clip(opacity, 0.0, 1.0))
    blended = np.floor((1.0 - op) * ct_rgb.astype(np.float64) + op * turbo_rgb.astype(np.float64) + 0.5).astype(np.uint8)
    ov_full = np.where(cov_mask[..., None], blended, ct_rgb)
    ov_img = Image.fromarray(ov_full)
    if need_resize:
        ov_img = ov_img.resize((tw, th), Image.Resampling.LANCZOS)

    ext = THUMB_EXT
    ov_name = f"{fid}_overlay.{ext}"
    ct_name = f"{fid}_ct.{ext}"
    ink_name = f"{fid}_ink.{ext}"

    _save_thumb_atomic(ov_img, thumbs_dir / ov_name, quality=86)

    # 2. CT grayscale preview (RGB)
    ct_img = Image.fromarray(ct_u8, mode="L").convert("RGB")
    if need_resize:
        ct_img = ct_img.resize((tw, th), Image.Resampling.LANCZOS)
    _save_thumb_atomic(ct_img, thumbs_dir / ct_name, quality=84)

    # 3. Standalone Studio Ink Turbo heatmap
    ink_full = np.where(cov_mask[..., None], turbo_rgb, np.zeros_like(turbo_rgb))
    ink_img = Image.fromarray(ink_full)
    if need_resize:
        ink_img = ink_img.resize((tw, th), Image.Resampling.LANCZOS)
    _save_thumb_atomic(ink_img, thumbs_dir / ink_name, quality=86)

    return {
        "overlay": ov_name,
        "ct": ct_name,
        "ink": ink_name,
        "thumb_version": THUMB_VERSION,
    }
