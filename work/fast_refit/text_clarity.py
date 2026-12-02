#!/usr/bin/env python3
"""Scroll-generalizable, physically calibrated `text_clarity_score` for Studio Ink maps.

Ranks Studio Ink segments from most to least clear, legible Greek text visible —
rewarding crisp narrow strokes (~0.25-0.90 mm), high letter-edge gradient contrast,
dry papyrus valleys between strokes, dense clusters of letter-sized open-stroke
connected components, and periodic parallel text-line structure, while heavily
penalizing giant amorphous ink blobs and washed-out grey fog.

All spatial measurements operate on a canonical physical grid (`10 px/mm` = `0.10 mm/px`),
so scores are invariant to scroll voxel size (`7.91 um`, `8.64 um`, `9.362 um`, etc.),
sheet aspect ratio, sheet rotation, and whether evaluated inline on full-res `prob_up`
or backfilled from `<fid>_studio.png`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

TEXT_CLARITY_VERSION = "v1"
CANONICAL_PX_PER_MM = 10.0  # 0.10 mm/px (100 um/px)


def _resample_to_canonical_grid(
    prob: np.ndarray,
    valid: Optional[np.ndarray],
    mm_per_px: float,
    px_per_mm: float = CANONICAL_PX_PER_MM,
    max_canon_dim: int = 1600,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Resample `(prob, valid)` to canonical `px_per_mm` grid, returning `(p_c, v_c, eff_px_per_mm)`."""
    h, w = prob.shape[:2]
    if h < 2 or w < 2:
        return np.zeros((2, 2), dtype=np.float32), np.zeros((2, 2), dtype=bool), px_per_mm

    scale = float(mm_per_px) * float(px_per_mm)
    # Cap extreme dimensions while keeping track of exact effective px_per_mm
    max_side = max(h, w) * scale
    if max_side > max_canon_dim:
        scale *= float(max_canon_dim) / max_side
    eff_px_per_mm = scale / max(float(mm_per_px), 1e-9)

    th = max(4, int(round(h * scale)))
    tw = max(4, int(round(w * scale)))

    p_f = np.asarray(prob, dtype=np.float32)
    if p_f.dtype == np.uint8:
        p_f = p_f.astype(np.float32) * (1.0 / 255.0)
    if valid is not None:
        v_u8 = np.asarray(valid, dtype=np.uint8)
        p_f = np.where(v_u8 > 0, p_f, 0.0)
    else:
        v_u8 = (p_f > 0.0).astype(np.uint8)

    if (th, tw) == (h, w):
        return p_f.copy(), (v_u8 > 0), eff_px_per_mm

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    p_c = cv2.resize(p_f, (tw, th), interpolation=interp).astype(np.float32)
    v_c = cv2.resize(v_u8, (tw, th), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_NEAREST) > 0
    p_c = np.where(v_c, np.clip(p_c, 0.0, 1.0), 0.0)
    return p_c, v_c, eff_px_per_mm


def _compute_row_regularity(stroke_map: np.ndarray, px_per_mm: float) -> float:
    """Rotation-invariant detection of parallel Greek text lines (3.2 - 8.5 mm spacing).

    Projects `stroke_map` across 12 orientations (every 15 deg) and measures the strongest
    periodic line-to-interline-valley modulation in the physical Greek line-spacing band.
    """
    h, w = stroke_map.shape
    min_lag = max(4, int(round(3.0 * px_per_mm)))
    max_lag = max(min_lag + 4, int(round(8.5 * px_per_mm)))
    if max(h, w) < min_lag * 3:
        return 0.0

    # Downsample to <= 320px for fast rotation/projection while keeping >= 2.5 px/mm
    ds = 1.0
    if max(h, w) > 320:
        ds = 320.0 / float(max(h, w))
        sm = cv2.resize(stroke_map, (max(8, int(round(w * ds))), max(8, int(round(h * ds)))), interpolation=cv2.INTER_AREA)
    else:
        sm = stroke_map

    eff_ppm = px_per_mm * ds
    lo_lag = max(3, int(round(3.0 * eff_ppm)))
    hi_lag = max(lo_lag + 2, int(round(8.5 * eff_ppm)))
    sh, sw = sm.shape
    if max(sh, sw) < lo_lag * 2 + 4:
        return 0.0

    # Pad to square so rotations don't clip
    diag = int(math.ceil(math.hypot(sh, sw)))
    pad_y = (diag - sh) // 2
    pad_x = (diag - sw) // 2
    sq = np.zeros((diag, diag), dtype=np.float32)
    sq[pad_y : pad_y + sh, pad_x : pad_x + sw] = sm
    center = (diag * 0.5, diag * 0.5)

    best_score = 0.0
    for deg in range(0, 180, 15):
        if deg == 0:
            rot = sq
        elif deg == 90:
            rot = sq.T
        else:
            M = cv2.getRotationMatrix2D(center, float(deg), 1.0)
            rot = cv2.warpAffine(sq, M, (diag, diag), flags=cv2.INTER_LINEAR, borderValue=0.0)

        # Horizontal projection (detects horizontal text lines in rotated frame)
        prof = rot.mean(axis=1)
        nz = np.flatnonzero(prof > 1e-4)
        if nz.size < lo_lag * 2:
            continue
        seg = prof[nz[0] : nz[-1] + 1]
        if seg.size < lo_lag * 2 + 2:
            continue

        # Smooth slightly (1/4 line width) to suppress sub-stroke jitter
        k = max(3, int(round(0.7 * eff_ppm)) | 1)
        if k > 1 and seg.size > k:
            kernel = np.ones(k, dtype=np.float32) / float(k)
            seg = np.convolve(seg, kernel, mode="same")

        seg_c = seg - seg.mean()
        var = float(np.dot(seg_c, seg_c))
        if var <= 1e-10:
            continue

        # Normalized autocorrelation in physical text-line spacing band [lo_lag, hi_lag]
        hi_eff = min(hi_lag, seg.size // 2)
        if hi_eff <= lo_lag:
            continue
        best_ac = 0.0
        for lag in range(lo_lag, hi_eff + 1):
            # Penalize short overlap
            ac = float(np.dot(seg_c[:-lag], seg_c[lag:])) / var
            if ac > best_ac:
                best_ac = ac

        # Also measure valley-to-peak contrast of the projection itself (clean gaps between lines!)
        p90 = float(np.percentile(seg, 90))
        p20 = float(np.percentile(seg, 20))
        mod = (p90 - p20) / max(p90, 1e-5)
        score = float(np.clip(best_ac, 0.0, 1.0)) * float(np.clip(mod, 0.0, 1.0))
        if score > best_score:
            best_score = score

    # Rescale realistic periodic modulation (0.06..0.66) -> [0, 1] without saturating top sheets
    return float(np.clip((best_score - 0.06) / 0.60, 0.0, 1.0))


def compute_text_clarity(
    prob: np.ndarray,
    valid: Optional[np.ndarray] = None,
    *,
    mm_per_px: float = 0.009362,
    ink_thresh: float = 0.50,
    ct_u8: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute scroll-generalizable `text_clarity_score` (0..100) and interpretable sub-metrics.

    Args:
        prob: 2D float32 `[0, 1]` or uint8 `[0, 255]` Studio ink probability map `(H, W)`.
        valid: Optional 2D bool valid-surface mask `(H, W)`. If None, inferred from `ct_u8 > 0` or `prob > 0`.
        mm_per_px: Physical millimeter size per pixel of `prob` (e.g. `voxel_um * 1e-3` at native 1.0 vx/px,
            or `voxel_um * 1e-3 * (orig_h / png_h)` when scoring a downsampled PNG).
        ink_thresh: Ink threshold for stroke segmentation (default `0.50`).
        ct_u8: Optional 2D uint8 CT unwrap (used only to refine `valid` mask when `valid` is None).

    Returns:
        Dict containing:
          - `text_clarity_score` (0.0 .. 100.0)
          - `stroke_crispness` (0.0 .. 1.0)
          - `valley_dryness` (0.0 .. 1.0)
          - `edge_contrast` (0.0 .. 1.0)
          - `letter_cc_score` (0.0 .. 1.0)
          - `row_regularity` (0.0 .. 1.0)
          - `text_clarity_version` (`"v1"`)
    """
    zero_res = {
        "text_clarity_score": 0.0,
        "stroke_crispness": 0.0,
        "valley_dryness": 0.0,
        "edge_contrast": 0.0,
        "letter_cc_score": 0.0,
        "row_regularity": 0.0,
        "text_clarity_version": TEXT_CLARITY_VERSION,
    }
    if prob is None or prob.ndim != 2 or prob.size == 0:
        return zero_res

    p_in = np.asarray(prob)
    if p_in.dtype == np.uint8:
        p_f = p_in.astype(np.float32) * (1.0 / 255.0)
    else:
        p_f = np.nan_to_num(p_in.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)

    if valid is None:
        if ct_u8 is not None and ct_u8.shape == p_f.shape:
            valid_mask = (ct_u8 > 0) | (p_f > 0.0)
        else:
            valid_mask = p_f > 0.0
    else:
        valid_mask = np.asarray(valid, dtype=bool)

    if not np.any(valid_mask):
        return zero_res

    # Fast early-out if virtually zero ink anywhere
    if float(p_f[valid_mask].max()) < 0.45:
        return zero_res

    p_c, v_c, ppm = _resample_to_canonical_grid(p_f, valid_mask, mm_per_px=mm_per_px)
    ch, cw = p_c.shape
    px_area_mm2 = 1.0 / (ppm * ppm)

    # Erode valid surface inward by ~1.0 mm to suppress Studio false-positive halos
    # along outer sheet cut edges and internal tear/crack borders (which otherwise mimic thin strokes).
    erode_rad = max(2, int(round(1.0 * ppm)))
    erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_rad + 1, 2 * erode_rad + 1))
    # Pad by 1px with 0 before eroding so image borders are also treated as sheet edges if valid touches them
    v_pad = cv2.copyMakeBorder(v_c.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    v_int_mask = cv2.erode(v_pad, erode_k)[1:-1, 1:-1] > 0
    # Fallback to mild 0.4mm erosion only on very narrow ribbon sheets where 1.0mm removes almost everything
    if int(v_int_mask.sum()) < max(100, int(0.15 * v_c.sum())):
        erode_rad_s = max(1, int(round(0.4 * ppm)))
        erode_ks = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_rad_s + 1, 2 * erode_rad_s + 1))
        v_int_mask = cv2.erode(v_pad, erode_ks)[1:-1, 1:-1] > 0
    if not np.any(v_int_mask):
        v_int_mask = v_c

    ink_bin = ((p_c >= float(ink_thresh)) & v_int_mask).astype(np.uint8)
    n_ink_px = int(ink_bin.sum())
    if n_ink_px < max(8, int(round(0.20 / px_area_mm2))):
        return zero_res

    # ------------------------------------------------------------------
    # 1. Stroke-width crispness: separate crisp letter strokes from blobs
    # ------------------------------------------------------------------
    # Morphological opening with disk diameter ~1.3 mm isolates thick amorphous blobs.
    blob_rad = max(3, int(round(0.65 * ppm)))
    blob_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * blob_rad + 1, 2 * blob_rad + 1))
    blob_core = cv2.morphologyEx(ink_bin, cv2.MORPH_OPEN, blob_k)
    # Dilate blob_core slightly (~0.3mm) so frayed fringes of giant blobs don't masquerade as strokes
    fringe_rad = max(1, int(round(0.25 * ppm)))
    fringe_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * fringe_rad + 1, 2 * fringe_rad + 1))
    blob_mask = (cv2.dilate(blob_core, fringe_k) > 0) & (ink_bin > 0)

    stroke_raw = (ink_bin > 0) & (~blob_mask)
    n_stroke_raw = int(stroke_raw.sum())
    if n_stroke_raw < 8:
        return zero_res

    # Euclidean distance transform on crisp strokes to verify realistic Greek stroke width
    dist_all = cv2.distanceTransform(ink_bin, cv2.DIST_L2, 5)
    # Stroke width in mm = 2 * dist / ppm; Greek strokes have p85 half-width ~0.20 - 0.55 mm
    # (penalizes razor-thin 0.10mm crack-lines AND thick >0.70mm amorphous blobs)
    s_dists_mm = dist_all[stroke_raw] / ppm
    p85_half_mm = float(np.percentile(s_dists_mm, 85)) if s_dists_mm.size else 0.0
    if p85_half_mm < 0.28:
        width_fit = math.exp(-0.5 * ((p85_half_mm - 0.28) / 0.14) ** 2)
    else:
        width_fit = math.exp(-0.5 * ((p85_half_mm - 0.28) / 0.26) ** 2)
    non_blob_frac = float(n_stroke_raw) / float(max(n_ink_px, 1))
    # Also reward high-confidence crisp ink core (p >= 0.70 inside strokes)
    hi_conf_frac = float(np.mean(p_c[stroke_raw] >= 0.70))
    stroke_crispness = float(
        np.clip((0.55 * non_blob_frac + 0.25 * width_fit + 0.20 * hi_conf_frac) * (non_blob_frac ** 0.35), 0.0, 1.0)
    )

    # ------------------------------------------------------------------
    # 2. Letter-boundary edge contrast (`|grad(p)|`)
    # ------------------------------------------------------------------
    gx = cv2.Sobel(p_c, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy = cv2.Sobel(p_c, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    grad_mag = np.hypot(gx, gy)
    # Boundary ring of crisp strokes (1-px inner + 1-px outer), strictly inside interior valid mask
    k3 = np.ones((3, 3), dtype=np.uint8)
    stroke_u8 = stroke_raw.astype(np.uint8)
    boundary = (cv2.dilate(stroke_u8, k3) ^ cv2.erode(stroke_u8, k3)) > 0
    boundary &= v_int_mask
    if np.any(boundary):
        b_grads = grad_mag[boundary]
        edge_raw = 0.55 * float(np.mean(b_grads)) + 0.45 * float(np.percentile(b_grads, 85))
        edge_contrast = float(np.clip((edge_raw - 0.08) / 0.50, 0.0, 1.0))
    else:
        edge_contrast = 0.0

    # ------------------------------------------------------------------
    # 3. Local patch bimodality, valley dryness & crisp-patch quality map
    # ------------------------------------------------------------------
    # Patch size ~3.6 x 3.6 mm (holds ~1 Greek letter + dry surrounding papyrus valleys)
    ps = max(16, int(round(3.6 * ppm)))
    step = max(8, ps // 2)
    patch_scores: List[float] = []
    patch_dryness: List[float] = []
    patch_crisp_areas: List[float] = []
    best_patch_center = (ch // 2, cw // 2)
    best_patch_val = -1.0

    # Integral images for O(1) patch pre-filtering (strictly on interior valid mask!)
    v_int = cv2.integral(v_int_mask.astype(np.uint8))
    s_int = cv2.integral(stroke_u8)
    i_int = cv2.integral(ink_bin)

    def _box_sum(ii: np.ndarray, y0: int, x0: int, y1: int, x1: int) -> int:
        return int(ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0])

    min_v = int(0.55 * ps * ps)
    for y0 in range(0, max(1, ch - ps + 1), step):
        y1 = min(ch, y0 + ps)
        for x0 in range(0, max(1, cw - ps + 1), step):
            x1 = min(cw, x0 + ps)
            nv = _box_sum(v_int, y0, x0, y1, x1)
            if nv < min_v:
                continue
            ns = _box_sum(s_int, y0, x0, y1, x1)
            if ns < max(10, int(0.05 * nv)):
                continue
            ni = _box_sum(i_int, y0, x0, y1, x1)
            fill = ni / float(nv)
            # Reject solid ink blobs (>55% filled) inside this 3.6mm patch
            if fill > 0.55:
                continue
            stroke_ratio = ns / float(max(ni, 1))
            if stroke_ratio < 0.50:
                continue

            sub_v = v_int_mask[y0:y1, x0:x1]
            sub_p = p_c[y0:y1, x0:x1][sub_v]
            # Quantiles: p25 = dry papyrus valley, p92 = crisp letter stroke peak
            q25, q92 = np.percentile(sub_p, [25.0, 92.0])
            if q92 < 0.62:
                continue
            # Valley dryness: strongly rewards q25 < 0.12, crushes foggy q25 > 0.28
            dry = float(np.clip((0.28 - q25) / 0.23, 0.0, 1.0))
            peak = float(np.clip((q92 - 0.55) / 0.42, 0.0, 1.0))
            contrast = float(np.clip((q92 - q25 - 0.30) / 0.60, 0.0, 1.0))
            # Bimodal sharpness: low fraction of pixels stuck in grey mush [0.22, 0.48]
            mush_frac = float(np.mean((sub_p >= 0.22) & (sub_p <= 0.48)))
            sharp_bimodal = float(np.clip(1.0 - mush_frac / 0.40, 0.0, 1.0))

            # Local boundary gradient in this patch
            sub_b = boundary[y0:y1, x0:x1]
            if np.any(sub_b):
                loc_edge = float(np.clip((float(grad_mag[y0:y1, x0:x1][sub_b].mean()) - 0.07) / 0.38, 0.0, 1.0))
            else:
                loc_edge = 0.0

            # Optimal ink density for Greek text is ~10%-38% fill (penalizes sparse crack lines <8%!)
            fill_fit = float(np.clip((fill - 0.04) / 0.10, 0.0, 1.0)) * float(np.clip((0.58 - fill) / 0.20, 0.0, 1.0))
            dry_combo = dry * (0.60 * contrast + 0.40 * sharp_bimodal)
            p_score = (dry_combo ** 0.38) * (peak ** 0.28) * (loc_edge ** 0.20) * (stroke_ratio ** 0.14) * (0.35 + 0.65 * fill_fit)

            patch_scores.append(p_score)
            patch_dryness.append(dry_combo)
            # Only accumulate legible crisp area from genuinely clear patches (p_score >= 0.35)
            # so hundreds of faint border/crack patches on a giant sheet cannot spoof a crisp column!
            if p_score >= 0.35:
                patch_crisp_areas.append(ns * px_area_mm2 * 0.25 * (p_score ** 1.5))
            if p_score > best_patch_val:
                best_patch_val = p_score
                best_patch_center = ((y0 + y1) // 2, (x0 + x1) // 2)

    if not patch_scores:
        return {
            "text_clarity_score": 0.0,
            "stroke_crispness": round(stroke_crispness, 4),
            "valley_dryness": 0.0,
            "edge_contrast": round(edge_contrast, 4),
            "letter_cc_score": 0.0,
            "row_regularity": 0.0,
            "text_clarity_version": TEXT_CLARITY_VERSION,
        }

    ps_arr = np.sort(np.asarray(patch_scores, dtype=np.float32))[::-1]
    pd_arr = np.sort(np.asarray(patch_dryness, dtype=np.float32))[::-1]
    # Focus on top-14 best text patches (~1.5-2.0 cm^2 of clearest column) so smaller crisp columns rank high
    top_k = min(14, ps_arr.size)
    top_patch_quality = float(np.mean(ps_arr[:top_k]))
    valley_dryness = float(np.clip(np.mean(pd_arr[:top_k]), 0.0, 1.0))
    eff_crisp_area_mm2 = float(np.sum(patch_crisp_areas))

    # ------------------------------------------------------------------
    # 4. Letter-sized connected-component density & spatial clustering
    # ------------------------------------------------------------------
    n_labels, _labels, stats, centroids = cv2.connectedComponentsWithStats(stroke_u8, connectivity=8)
    min_cc_area = max(6, int(round(0.14 / px_area_mm2)))
    max_cc_area = max(80, int(round(18.0 / px_area_mm2)))
    min_dim_px = max(3, int(round(0.65 * ppm)))
    max_dim_px = max(20, int(round(14.0 * ppm)))

    letter_pts: List[Tuple[float, float]] = []
    for i in range(1, n_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_cc_area or area > max_cc_area:
            continue
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if max(bw, bh) < min_dim_px or max(bw, bh) > max_dim_px:
            continue
        aspect = max(bw, bh) / float(max(min(bw, bh), 1))
        if aspect > 7.5:
            continue
        # Letters are open strokes (not solid filled rectangles)
        bbox_fill = area / float(max(bw * bh, 1))
        if bbox_fill > 0.78:
            continue
        letter_pts.append((float(centroids[i, 0]), float(centroids[i, 1])))

    n_clustered = 0
    if len(letter_pts) >= 3:
        pts_arr = np.asarray(letter_pts, dtype=np.float32)
        # Count letter-like CCs that have >=2 neighbor letter-like CCs within 8.5 mm!
        rad2 = (8.5 * ppm) ** 2
        # Cap to 1200 points if enormous to keep O(N^2) < 1 ms
        if len(pts_arr) > 1200:
            idx_sub = np.linspace(0, len(pts_arr) - 1, 1200).astype(np.int32)
            pts_eval = pts_arr[idx_sub]
            scale_n = float(len(pts_arr)) / 1200.0
        else:
            pts_eval = pts_arr
            scale_n = 1.0
        dx_m = pts_eval[:, 0:1] - pts_eval[None, :, 0]
        dy_m = pts_eval[:, 1:2] - pts_eval[None, :, 1]
        nbrs = ((dx_m * dx_m + dy_m * dy_m) <= rad2).sum(axis=1) - 1
        n_clustered = int(round(float((nbrs >= 2).sum()) * scale_n))

    letter_cc_score = float(1.0 - math.exp(-float(n_clustered) / 32.0))

    # ------------------------------------------------------------------
    # 5. Rotation-invariant text-line / row regularity around best text region
    # ------------------------------------------------------------------
    # Evaluate on a ~32x32 mm window centered on the clearest text cluster (avoids dilution on giant sheets!)
    win_half = int(round(18.0 * ppm))
    cy, cx = best_patch_center
    ry0, ry1 = max(0, cy - win_half), min(ch, cy + win_half)
    rx0, rx1 = max(0, cx - win_half), min(cw, cx + win_half)
    # Use probability-weighted crisp strokes for projection
    stroke_prob = np.where(stroke_raw, p_c, 0.0).astype(np.float32)
    row_regularity = _compute_row_regularity(stroke_prob[ry0:ry1, rx0:rx1], ppm)

    # ------------------------------------------------------------------
    # 6. Final calibrated score (0.0 .. 100.0)
    # ------------------------------------------------------------------
    # Diminishing-returns area gate: rewards having >= 10-50 mm^2 of crisp legible ink
    # while preventing giant 500 mm^2 noisy blobs/streaks from ever outranking a crisp Greek column!
    area_factor = float(1.0 - math.exp(-eff_crisp_area_mm2 / 22.0))
    # Core quality combines local crisp patch quality, valley dryness, edge contrast,
    # stroke crispness, clustered letter CCs, and line regularity.
    quality = (
        0.34 * top_patch_quality
        + 0.18 * valley_dryness
        + 0.18 * edge_contrast
        + 0.13 * stroke_crispness
        + 0.09 * letter_cc_score
        + 0.08 * row_regularity
    )
    # Multiplicative gates ensure zero-valley fog, pure blobs, or single isolated specks stay low
    gate = (
        (0.20 + 0.80 * area_factor)
        * (0.20 + 0.80 * (valley_dryness ** 0.5))
        * (0.25 + 0.75 * (stroke_crispness ** 0.5))
        * (0.30 + 0.70 * (edge_contrast ** 0.5))
        * (0.35 + 0.65 * (letter_cc_score ** 0.5))
    )
    score = float(np.clip(105.0 * quality * gate, 0.0, 100.0))

    return {
        "text_clarity_score": round(score, 2),
        "stroke_crispness": round(stroke_crispness, 4),
        "valley_dryness": round(valley_dryness, 4),
        "edge_contrast": round(edge_contrast, 4),
        "letter_cc_score": round(letter_cc_score, 4),
        "row_regularity": round(row_regularity, 4),
        "text_clarity_version": TEXT_CLARITY_VERSION,
    }


def _score_one_from_disk(task: Tuple[str, str, str, float, List[int], List[int]]) -> Tuple[str, Dict[str, Any]]:
    fid, st_path_s, ct_path_s, voxel_um, up_hw, png_hw = task
    st_p = Path(st_path_s)
    if not st_p.is_file():
        return fid, compute_text_clarity(np.zeros((2, 2), dtype=np.float32))
    st_u8 = np.asarray(Image.open(st_p).convert("L"), dtype=np.uint8)
    ct_u8 = None
    if ct_path_s:
        ct_p = Path(ct_path_s)
        if ct_p.is_file():
            ct_u8 = np.asarray(Image.open(ct_p).convert("L"), dtype=np.uint8)
            if ct_u8.shape != st_u8.shape:
                ct_u8 = None

    # Compute exact physical mm_per_px of the saved PNG
    if up_hw and len(up_hw) == 2 and up_hw[0] > 0 and st_u8.shape[0] > 0:
        scale_h = float(up_hw[0]) / float(st_u8.shape[0])
        scale_w = float(up_hw[1]) / float(st_u8.shape[1])
        mm_per_px = float(voxel_um) * 1e-3 * 0.5 * (scale_h + scale_w)
    else:
        mm_per_px = float(voxel_um) * 1e-3

    return fid, compute_text_clarity(st_u8, valid=None, mm_per_px=mm_per_px, ct_u8=ct_u8)


def backfill_export_dir(
    export_dir: Path,
    *,
    workers: int = 16,
    force: bool = False,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Backfill `text_clarity_score` & sub-metrics into `<export_dir>/studio/studio_index.json`."""
    t0 = time.perf_counter()
    studio_dir = Path(export_dir) / "studio"
    idx_path = studio_dir / "studio_index.json"
    if not idx_path.is_file():
        raise FileNotFoundError(f"Missing {idx_path}")

    data = json.loads(idx_path.read_text(encoding="utf-8"))
    voxel_um = float(data.get("voxel_um", 9.362))
    feuilles: Dict[str, Dict[str, Any]] = data.get("feuilles", {})

    tasks = []
    for fid, rec in feuilles.items():
        if not force and rec.get("text_clarity_version") == TEXT_CLARITY_VERSION and "text_clarity_score" in rec:
            continue
        st_name = rec.get("studio_png") or f"{fid}_studio.png"
        ct_name = rec.get("ct_png") or f"{fid}_ct.png"
        tasks.append((
            fid,
            str(studio_dir / st_name),
            str(studio_dir / ct_name),
            voxel_um,
            rec.get("upsampled_shape_hw") or [],
            rec.get("png_shape_hw") or [],
        ))

    scored = 0
    if tasks:
        if workers <= 1 or len(tasks) <= 8:
            results = [_score_one_from_disk(t) for t in tasks]
        else:
            with ProcessPoolExecutor(max_workers=int(workers)) as ex:
                results = list(ex.map(_score_one_from_disk, tasks, chunksize=8))
        for fid, metrics in results:
            feuilles[fid].update(metrics)
            scored += 1

    if not dry_run and scored > 0:
        data["text_clarity_version"] = TEXT_CLARITY_VERSION
        tmp = idx_path.with_name(f"{idx_path.stem}.tmp.{os.getpid()}.json")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        os.replace(tmp, idx_path)

    ranked = sorted(feuilles.values(), key=lambda r: float(r.get("text_clarity_score", 0.0)), reverse=True)
    dt = time.perf_counter() - t0
    return {
        "export_dir": str(export_dir),
        "n_total": len(feuilles),
        "n_scored": scored,
        "elapsed_sec": round(dt, 2),
        "top20": [
            {
                "name": r["name"],
                "text_clarity_score": r.get("text_clarity_score", 0.0),
                "ink_area_mm2_gt05": r.get("ink_area_mm2_gt05", 0.0),
                "p99_prob": r.get("p99_prob", 0.0),
                "mean_prob": r.get("mean_prob", 0.0),
                "stroke_crispness": r.get("stroke_crispness", 0.0),
                "valley_dryness": r.get("valley_dryness", 0.0),
                "edge_contrast": r.get("edge_contrast", 0.0),
                "letter_cc_score": r.get("letter_cc_score", 0.0),
                "row_regularity": r.get("row_regularity", 0.0),
            }
            for r in ranked[:20]
        ],
        "bottom20_nonzero": [
            {
                "name": r["name"],
                "text_clarity_score": r.get("text_clarity_score", 0.0),
                "ink_area_mm2_gt05": r.get("ink_area_mm2_gt05", 0.0),
                "mean_prob": r.get("mean_prob", 0.0),
                "stroke_crispness": r.get("stroke_crispness", 0.0),
                "valley_dryness": r.get("valley_dryness", 0.0),
            }
            for r in [x for x in ranked if float(x.get("ink_area_mm2_gt05", 0.0)) >= 10.0][-20:]
        ],
    }


def main() -> int:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--export-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()
    rep = backfill_export_dir(args.export_dir, workers=args.workers, force=args.force, dry_run=args.dry_run)
    txt = json.dumps(rep, indent=2)
    if args.out_json:
        args.out_json.write_text(txt, encoding="utf-8")
    print(txt, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
