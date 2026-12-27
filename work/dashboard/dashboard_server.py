#!/usr/bin/env python3
"""Qual-Style Interactive 3D WebGL + 2D Studio Ink Dashboard Server for PHerc0257.

Serves `static/index.html` plus fast binary 3D mesh & Studio ink overlay APIs
directly from Stage 2 export directories (`Track C`, `Track B`, `Track A`) on port 8910.

Features:
- Auto-discovers available tracks under `--runs-dir` (or explicit `--track name=path` flags).
- Pre-decimates & caches ALL exported feuilles into a compact ~15-25 MB binary WebGL
  overview (`overview_mesh.bin`), while live-reloading `<export_dir>/studio/studio_index.json`
  and `<fid>_vertex_{studio,ct}.bin` in real time as Studio ink inference finishes sheets!
- Serves full-resolution single-sheet binary meshes (`feuille/<fid>/mesh.bin`) with exact
  `(u, v)` texture coordinates aligned pixel-for-pixel with `<fid>_ct.png` and `<fid>_studio.png`.
- Graceful fallbacks: works seamlessly even before Studio inference finishes (falls back
  to `unwraps/unwrap_<fid>.png` & `unwrap_<fid>_seams.png`, and lights up Studio overlays
  automatically as sheets appear in `studio/studio_index.json`).

Example (on GH200):
  python dashboard_server.py --runs-dir /home/ubuntu/qual-reverse-eng/runs --port 8910
"""
from __future__ import annotations

import argparse
import datetime
import io
import json
import os
import re
import struct
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections import OrderedDict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np
from PIL import Image, ImageDraw
import tifffile

DEFAULT_TRACK_SPECS = [
    ("pherc1545_v2", "Full PHerc1545 Baseline v2: Continuous Scroll (SurfaceModel-v2-1545 + v3.3)", "pherc1545_v2/export"),
    ("pherc0211_v2", "Full PHerc0211 Baseline v2: Continuous Scroll (SurfaceModel-v2 + v3.3)", "pherc0211_v2/export"),
    ("pherc0211_full", "Full PHerc0211: Complete Scroll (Surface-Model + v3.2)", "pherc0211_full/export"),
    ("pherc0211_full_v32", "Full PHerc0211: Complete Scroll (Stage 2 v3.2)", "pherc0211_full_stage2_v32/export"),
    ("pherc0211_cal_surface_model_v32", "PHerc0211 Cal: Surface-Model + Stage 2 v3.2", "pherc0211_cal_surface_model_v32/export"),
    ("pherc0211_cal_surface_model", "PHerc0211 Cal: Surface-Model + Stage 2 v3.1", "pherc0211_cal_surface_model/export"),
    ("pherc0211_cal_ref_v32", "PHerc0211 Cal: Atlas-Mini-H + Stage 2 v3.2", "pherc0211_cal_ref_v32/export"),
    ("pherc0211_cal_ref", "PHerc0211 Cal: Atlas-Mini-H Reference (v3.1)", "pherc0211_cal_ref/export"),
    ("full_v3", "Full PHerc0257: Complete Scroll (v3 Embed + Oracle)", "pherc0257_full_stage2_v3/export"),
    ("full_embed", "Full PHerc0257: Complete Scroll (Embed + Oracle)", "pherc0257_full_stage2_embed/export"),
    ("track_c", "Track C: PHerc0257 Demo Slab Embed + Oracle", "pherc0257_demo_slab_stage2_embed/export"),
    ("demo_v3", "Track C v3: PHerc0257 Solid & Continuous (Demo Slab)", "pherc0257_demo_slab_stage2_v3/export"),
    ("track_b", "Track B: PHerc0257 Demo Slab Base + Oracle", "pherc0257_demo_slab_stage2_base_oracle/export"),
    ("track_a", "Track A: PHerc0257 Demo Slab Baseline", "pherc0257_demo_slab_stage2_base/export"),
    ("full_base_v3", "Full PHerc0257: Base Fit (No Embeddings, v3)", "pherc0257_full_stage2_base_v3/export"),
    ("demo_base_v3", "Track A v3: PHerc0257 Base Fit Only (Demo Slab)", "pherc0257_demo_slab_stage2_base_v3/export"),
    ("pherc0800_v3", "PHerc0800 Demo: Stage 2 v3.1", "pherc0800_demo_stage2_v3/export"),
    ("cal_embed", "Calibration: Embed", "pherc0257_cal_stage2_embed/export"),
    ("cal_v2", "Calibration: Base v2", "pherc0257_cal_stage2_v2/export"),
]

PIN_CATEGORIES = (
    "absent_fit",
    "bent_region",
    "sheet_jump",
    "broken_ink_column",
    "crust_bleed",
    "other",
)

# Exact 256-entry Google Anton Mikhailov Turbo RGB LUT (submission style:
# #30123b -> #466be3 -> #28bceb -> #32f298 -> #a4fc3c -> #faba39 -> #f66b19 -> #cb2a04 -> #7a0403)
THUMB_TURBO_VERSION = "turbo_v2"


def _make_turbo_lut() -> np.ndarray:
    t = np.linspace(0.0, 1.0, 256, dtype=np.float64)
    r = np.clip(0.13572138 + t*(4.61539260 + t*(-42.66032258 + t*(132.13108234 + t*(-152.94239396 + t*59.28637943)))), 0.0, 1.0)
    g = np.clip(0.09140261 + t*(2.19418839 + t*(4.84296658 + t*(-14.18503333 + t*(4.27729857 + t*2.82956604)))), 0.0, 1.0)
    b = np.clip(0.10667330 + t*(12.64194608 + t*(-60.58204836 + t*(110.36276771 + t*(-89.90310912 + t*27.34824973)))), 0.0, 1.0)
    return np.stack([np.rint(r * 255.0), np.rint(g * 255.0), np.rint(b * 255.0)], axis=1).astype(np.uint8)

_TURBO_LUT = _make_turbo_lut()


def _infer_scroll_name(export_dir: Path, manifest: Dict[str, Any], label: str) -> str:
    """Detect scroll name dynamically (e.g. PHerc0257, PHerc0211) without hardcoding."""
    for key in ("scroll", "scroll_id", "volume_name"):
        val = manifest.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    haystack = f"{export_dir} {label}"
    m = re.search(r"(pherc[0-9]+[a-z]?)", haystack, re.IGNORECASE)
    if m:
        raw = m.group(1)
        return "PHerc" + raw[5:].upper()
    m2 = re.search(r"(scroll[0-9]+[a-z]?)", haystack, re.IGNORECASE)
    if m2:
        return m2.group(1).capitalize()
    return "Scroll"

QUAL_REFERENCE_META = {
    "label": "Qual Demo Reference (Timeline_1.mp4)",
    "scroll": "PHerc0257",
    "z_range": [9600, 15360],
    "n_feuilles": 422,
    "mean_mm2_per_cube": 35.9,
    "median_verts_per_mm2": 121.0,
    "top_feuille_label": "feuille 002",
    "top_feuille_cm2": 27.15,
    "top_feuille_cubes": 76,
    "frames": [
        {"file": "frame_068.png", "title": "All Surfaces 3D (frame_068)", "caption": "422 assembled feuilles across Z=9600..15360 (front spiral view)"},
        {"file": "frame_066.png", "title": "All Surfaces 3D (frame_066)", "caption": "Oblique 3D scroll wrap morphology & bounding box"},
        {"file": "frame_061.png", "title": "Single Sheet + Sidebar (frame_061)", "caption": "feuille 002 (27.15 cm², 76 cubes) & left sidebar cards"},
        {"file": "frame_015.png", "title": "Solid Single Sheet Close-Up (frame_015)", "caption": "Dense ~35.9 mm²/cube solid fill with minimal 64³ holes"},
    ],
}
ALLOWED_REFERENCE_FILES = {f["file"] for f in QUAL_REFERENCE_META["frames"]}


def _pad4(b: bytes) -> bytes:
    rem = len(b) & 3
    return b if rem == 0 else b + b"\x00" * (4 - rem)


def _read_ply_vertex_colors_and_normals(
    ply_path: Path,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Fast binary reader for Stage 2 `bundled_fragments.ply` -> `(normals_f32, rgb_u8)`."""
    if not ply_path.is_file():
        return None
    with open(ply_path, "rb") as f:
        n_verts = 0
        while True:
            line = f.readline()
            if not line:
                return None
            s = line.decode("ascii", errors="ignore").strip()
            if s.startswith("element vertex "):
                n_verts = int(s.split()[-1])
            elif s == "end_header":
                break
        if n_verts <= 0:
            return None
        v_dtype = np.dtype(
            [
                ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
                ("r", "u1"), ("g", "u1"), ("b", "u1"),
            ]
        )
        v_buf = np.fromfile(f, dtype=v_dtype, count=n_verts)
    if len(v_buf) != n_verts:
        return None
    nrms = np.stack([v_buf["nx"], v_buf["ny"], v_buf["nz"]], axis=1).astype(np.float32)
    rgb = np.stack([v_buf["r"], v_buf["g"], v_buf["b"]], axis=1).astype(np.uint8)
    return nrms, rgb


def _compute_grid_normals(xyz_grid: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Estimate smooth unit normals directly on a `(H, W, 3)` `tifxyz` grid."""
    H, W, _ = xyz_grid.shape
    dr = np.zeros_like(xyz_grid)
    dc = np.zeros_like(xyz_grid)

    # Central differences where both neighbors valid, else one-sided
    if H >= 2:
        both_r = valid_mask[:-2, :] & valid_mask[2:, :]
        dr[1:-1] = np.where(both_r[..., None], xyz_grid[2:] - xyz_grid[:-2], 0.0)
        fwd_r = valid_mask[:-1, :] & valid_mask[1:, :]
        need_fwd = (np.linalg.norm(dr[:-1], axis=-1) < 1e-6) & fwd_r
        dr[:-1] = np.where(need_fwd[..., None], xyz_grid[1:] - xyz_grid[:-1], dr[:-1])
        need_bwd = (np.linalg.norm(dr[1:], axis=-1) < 1e-6) & fwd_r
        dr[1:] = np.where(need_bwd[..., None], xyz_grid[1:] - xyz_grid[:-1], dr[1:])

    if W >= 2:
        both_c = valid_mask[:, :-2] & valid_mask[:, 2:]
        dc[:, 1:-1] = np.where(both_c[..., None], xyz_grid[:, 2:] - xyz_grid[:, :-2], 0.0)
        fwd_c = valid_mask[:, :-1] & valid_mask[:, 1:]
        need_fwd = (np.linalg.norm(dc[:, :-1], axis=-1) < 1e-6) & fwd_c
        dc[:, :-1] = np.where(need_fwd[..., None], xyz_grid[:, 1:] - xyz_grid[:, :-1], dc[:, :-1])
        need_bwd = (np.linalg.norm(dc[:, 1:], axis=-1) < 1e-6) & fwd_c
        dc[:, 1:] = np.where(need_bwd[..., None], xyz_grid[:, 1:] - xyz_grid[:, :-1], dc[:, 1:])

    nrm = np.cross(dr, dc)
    mag = np.linalg.norm(nrm, axis=-1, keepdims=True)
    nrm = np.where(mag > 1e-6, nrm / np.maximum(mag, 1e-6), np.array([0.0, 0.0, 1.0], dtype=np.float32))
    return nrm.astype(np.float32)


def _load_tifxyz_grid(seg_dir: Path) -> Tuple[np.ndarray, np.ndarray, float]:
    """Read `(xyz_grid (H,W,3) f32, valid_mask (H,W) bool, grid_step f32)` from a `.tifxyz` dir."""
    x = tifffile.imread(str(seg_dir / "x.tif")).astype(np.float32)
    y = tifffile.imread(str(seg_dir / "y.tif")).astype(np.float32)
    z = tifffile.imread(str(seg_dir / "z.tif")).astype(np.float32)
    xyz = np.stack([x, y, z], axis=-1)
    valid = (z > 0.0) & (x >= 0.0) & (y >= 0.0) & np.isfinite(xyz).all(axis=-1)
    mask_path = seg_dir / "mask.tif"
    if mask_path.is_file():
        m = tifffile.imread(str(mask_path))
        if m.ndim == 3:
            m = m[..., 0]
        if m.shape == valid.shape:
            valid &= m > 0
    grid_step = 10.0
    meta_p = seg_dir / "meta.json"
    if meta_p.is_file():
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        sc = meta.get("scale")
        if isinstance(sc, list) and len(sc) >= 1 and float(sc[0]) > 0:
            grid_step = 1.0 / float(sc[0])
    return xyz, valid, grid_step


def _grid_to_tri_indices(
    xyz_grid: np.ndarray, valid_mask: np.ndarray, max_edge: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract row-major valid vertices `(vr, vc)` and clean triangle indices `(T, 3)` uint32."""
    H, W = valid_mask.shape
    v_idx_map = np.full((H, W), -1, dtype=np.int32)
    vr, vc = np.nonzero(valid_mask)
    v_idx_map[vr, vc] = np.arange(len(vr), dtype=np.int32)

    if H < 2 or W < 2 or len(vr) == 0:
        return vr, vc, np.empty((0, 3), dtype=np.uint32)

    vq = valid_mask[:-1, :-1] & valid_mask[1:, :-1] & valid_mask[:-1, 1:] & valid_mask[1:, 1:]
    if np.any(vq):
        p00 = xyz_grid[:-1, :-1]
        p10 = xyz_grid[1:, :-1]
        p01 = xyz_grid[:-1, 1:]
        p11 = xyz_grid[1:, 1:]
        e1 = np.linalg.norm(p10 - p00, axis=-1)
        e2 = np.linalg.norm(p01 - p00, axis=-1)
        e3 = np.linalg.norm(p11 - p10, axis=-1)
        e4 = np.linalg.norm(p11 - p01, axis=-1)
        vq &= (e1 <= max_edge) & (e2 <= max_edge) & (e3 <= max_edge) & (e4 <= max_edge)

    qr, qc = np.nonzero(vq)
    if len(qr) == 0:
        return vr, vc, np.empty((0, 3), dtype=np.uint32)
    tl = v_idx_map[qr, qc]
    tr = v_idx_map[qr, qc + 1]
    bl = v_idx_map[qr + 1, qc]
    br = v_idx_map[qr + 1, qc + 1]
    f1 = np.stack([bl, tl, tr], axis=1)
    f2 = np.stack([bl, tr, br], axis=1)
    faces = np.concatenate([f1, f2], axis=0).astype(np.uint32)
    return vr, vc, faces


class TrackState:
    """Manages one Stage 2 export track (manifest, decimated overview cache, live Studio reload)."""

    def __init__(self, track_id: str, label: str, export_dir: Path, target_overview_verts: int = 1_250_000) -> None:
        self.track_id = track_id
        self.label = label
        self.export_dir = export_dir.resolve()
        self.target_overview_verts = int(target_overview_verts)
        self._lock = threading.Lock()

        self._manifest_sig: Tuple[float, int] = (-1.0, -1)
        self.export_manifest: Dict[str, Any] = {}
        self.feuilles: List[Dict[str, Any]] = []
        self.grid_step: float = 10.0
        self.voxel_um: float = 9.362
        self.scroll: str = "Scroll"
        self.name_to_idx: Dict[str, int] = {}
        self.ply_offsets: Dict[str, Tuple[int, int]] = {}
        self._thumb_cache: OrderedDict[Tuple[str, str, int, int, float], bytes] = OrderedDict()

        self._ply_loaded = False
        self._ply_nrms: Optional[np.ndarray] = None
        self._ply_frag_rgb: Optional[np.ndarray] = None

        # Cached decimated overview geometry (invalidated automatically if export_manifest.json changes!)
        self._overview_geom: Optional[Dict[str, Any]] = None
        # Live Studio index cache (re-read when mtime changes)
        self._studio_mtime: float = -1.0
        self._studio_index: Dict[str, Any] = {"n_scored": 0, "feuilles": {}}
        # Cache of per-feuille full-res geometry (small LRU) & valid-mask indices
        self._feuille_geom_cache: Dict[str, Dict[str, Any]] = {}
        self._feuille_bbox_cache: Dict[str, List[List[float]]] = {}
        self._valid_nz_cache: Dict[str, Tuple[int, int, np.ndarray, np.ndarray]] = {}
        self._cube_cov_cache: Optional[Dict[str, Any]] = None

        self._ensure_fresh_manifest(initial=True)

    def _ensure_fresh_manifest(self, initial: bool = False) -> bool:
        """Hot-reload `export_manifest.json` whenever it is re-exported (e.g. Wave 1 -> Wave 2)."""
        manifest_p = self.export_dir / "export_manifest.json"
        if not manifest_p.is_file():
            if initial:
                raise FileNotFoundError(f"Missing export_manifest.json in {self.export_dir}")
            return False
        try:
            st = manifest_p.stat()
            sig = (st.st_mtime, st.st_size)
        except OSError:
            return False
        if sig == self._manifest_sig:
            return False
        with self._lock:
            try:
                st = manifest_p.stat()
                sig = (st.st_mtime, st.st_size)
                if sig == self._manifest_sig:
                    return False
                data = json.loads(manifest_p.read_text(encoding="utf-8"))
                feuilles = list(data.get("feuilles", []))
            except Exception:
                if initial:
                    raise
                return False

            self.export_manifest = data
            self.feuilles = feuilles
            self.grid_step = float(data.get("grid_step", 10.0))
            self.voxel_um = float(data.get("voxel_um", 9.362))
            self.scroll = _infer_scroll_name(self.export_dir, data, self.label)

            self.name_to_idx = {}
            self.ply_offsets = {}
            off = 0
            for idx, rec in enumerate(self.feuilles):
                name = rec["name"]
                nv = int(rec.get("n_verts", 0))
                self.name_to_idx[name] = idx
                self.ply_offsets[name] = (off, off + nv)
                off += nv

            # Invalidate geometry & coverage caches whenever export_manifest changes!
            if not initial:
                print(
                    f"[dashboard] Hot-reloaded export_manifest for {self.track_id}: {len(self.feuilles)} feuilles",
                    flush=True,
                )
            self._ply_loaded = False
            self._ply_nrms = None
            self._ply_frag_rgb = None
            self._overview_geom = None
            self._feuille_geom_cache.clear()
            self._feuille_bbox_cache.clear()
            self._valid_nz_cache.clear()
            self._cube_cov_cache = None
            self._thumb_cache.clear()
            self._manifest_sig = sig
            return True

    def _ensure_ply(self) -> None:
        if self._ply_loaded:
            return
        res = _read_ply_vertex_colors_and_normals(self.export_dir / "bundled_fragments.ply")
        if res is not None:
            self._ply_nrms, self._ply_frag_rgb = res
        self._ply_loaded = True

    def _tifxyz_path(self, rec: Dict[str, Any]) -> Path:
        local = self.export_dir / "tifxyz" / f"{rec['name']}.tifxyz"
        if local.is_dir():
            return local
        return Path(rec.get("tifxyz_dir") or str(local))

    def get_studio_index(self) -> Dict[str, Any]:
        """Hot-reload `<export_dir>/studio/studio_index.json` whenever its mtime changes."""
        idx_p = self.export_dir / "studio" / "studio_index.json"
        if not idx_p.is_file():
            self._studio_mtime = -1.0
            self._studio_index = {"n_scored": 0, "feuilles": {}}
            return self._studio_index
        try:
            mt = idx_p.stat().st_mtime
            if mt != self._studio_mtime:
                data = json.loads(idx_p.read_text(encoding="utf-8"))
                if isinstance(data, dict) and isinstance(data.get("feuilles"), dict):
                    self._studio_index = data
                    self._studio_mtime = mt
        except Exception:
            pass
        return self._studio_index

    def _read_feuille_bbox(self, rec: Dict[str, Any]) -> Optional[List[List[float]]]:
        name = rec["name"]
        if name in self._feuille_bbox_cache:
            return self._feuille_bbox_cache[name]
        meta_p = self._tifxyz_path(rec) / "meta.json"
        if meta_p.is_file():
            try:
                bb = json.loads(meta_p.read_text(encoding="utf-8")).get("bbox")
                if bb:
                    self._feuille_bbox_cache[name] = bb
                    return bb
            except Exception:
                pass
        return None

    def get_manifest_payload(self) -> Dict[str, Any]:
        self._ensure_fresh_manifest()
        studio_idx = self.get_studio_index()
        s_map = studio_idx.get("feuilles", {})
        items = []
        n_pure = 0
        n_matched_studio = 0
        n_clarity_scored = 0
        total_cubes = 0
        total_area_mm2 = 0.0
        total_ink_mm2 = 0.0
        total_ink_gt03_mm2 = 0.0
        areas_mm2: List[float] = []
        top_sheet_cm2 = 0.0
        top_sheet_cubes = 0
        top_sheet_id: Optional[str] = None

        for idx, rec in enumerate(self.feuilles):
            name = rec["name"]
            s_entry = s_map.get(name)
            if s_entry is not None:
                n_matched_studio += 1
            raw_area = float(rec.get("area_mm2") or 0.0)
            mesh_area = float(rec.get("mesh_area_mm2") or raw_area or 0.0)
            area_mm2 = mesh_area
            purity_ratio = (mesh_area / raw_area) if raw_area > 1e-6 else 1.0
            if purity_ratio >= 0.90:
                n_pure += 1
            nc = max(1, int(rec.get("n_cubes", 1)))
            total_cubes += nc
            total_area_mm2 += area_mm2
            areas_mm2.append(area_mm2)
            if area_mm2 / 100.0 > top_sheet_cm2:
                top_sheet_cm2 = area_mm2 / 100.0
                top_sheet_cubes = nc
                top_sheet_id = name
            i05 = float(s_entry.get("ink_area_mm2_gt05", 0.0)) if s_entry else 0.0
            i03 = float(s_entry.get("ink_area_mm2_gt03", 0.0)) if s_entry else 0.0
            total_ink_mm2 += i05
            total_ink_gt03_mm2 += i03

            raw_cl = s_entry.get("text_clarity_score") if s_entry else None
            has_cl = isinstance(raw_cl, (int, float))
            cl_score = round(float(raw_cl), 2) if has_cl else None
            if has_cl:
                n_clarity_scored += 1

            def _opt_sub(k: str) -> Optional[float]:
                if not s_entry:
                    return None
                v = s_entry.get(k)
                return round(float(v), 3) if isinstance(v, (int, float)) else None

            has_unwrap = (self.export_dir / "unwraps" / f"unwrap_{name}.png").is_file()
            has_seams = (self.export_dir / "unwraps" / f"unwrap_{name}_seams.png").is_file()
            item = {
                "idx": idx,
                "id": name,
                "name": name,
                "n_cubes": nc,
                "n_fragments": int(rec.get("n_fragments", 1)),
                "area_mm2": round(area_mm2, 2),
                "area_cm2": round(area_mm2 / 100.0, 4),
                "purity_ratio": round(purity_ratio, 3),
                "n_vertices": int(rec.get("n_verts", 0)),
                "n_faces": int(rec.get("n_faces", 0)),
                "verts_per_mm2": float(rec.get("verts_per_mm2", 0.0)),
                "grid_shape_hw": rec.get("grid_shape_hw", [0, 0]),
                "color_rgb": rec.get("color_rgb", [180, 180, 180]),
                "bbox": self._read_feuille_bbox(rec),
                "has_unwrap": has_unwrap,
                "has_seams": has_seams,
                "has_studio": s_entry is not None,
                "has_text_clarity": has_cl,
                "text_clarity_score": cl_score,
                "stroke_crispness": _opt_sub("stroke_crispness"),
                "valley_dryness": _opt_sub("valley_dryness"),
                "letter_cc_score": _opt_sub("letter_cc_score"),
                "row_regularity": _opt_sub("row_regularity"),
                "edge_contrast": _opt_sub("edge_contrast"),
                "text_clarity_version": s_entry.get("text_clarity_version") if s_entry else None,
                "studio_max": float(s_entry.get("max_prob", 0.0)) if s_entry else 0.0,
                "studio_p99": float(s_entry.get("p99_prob", 0.0)) if s_entry else 0.0,
                "studio_p95": float(s_entry.get("p95_prob", 0.0)) if s_entry else 0.0,
                "studio_mean": float(s_entry.get("mean_prob", 0.0)) if s_entry else 0.0,
                "studio_ink_mm2": i05,
                "studio_ink_mm2_gt03": i03,
                "studio_best_sign": s_entry.get("best_sign") if s_entry else None,
            }
            items.append(item)

        areas_sorted = sorted(areas_mm2, reverse=True)
        scorecard = {
            "total_ink_cm2": round(total_ink_mm2 / 100.0, 3),
            "total_ink_mm2": round(total_ink_mm2, 1),
            "total_ink_mm2_gt03": round(total_ink_gt03_mm2, 1),
            "top422_area_cm2": round(sum(areas_sorted[:422]) / 100.0, 1),
            "total_area_cm2": round(total_area_mm2 / 100.0, 1),
            "mean_mm2_per_cube": round(total_area_mm2 / max(total_cubes, 1), 1),
            "top_sheet_id": top_sheet_id,
            "top_sheet_cm2": round(top_sheet_cm2, 2),
            "top_sheet_cubes": top_sheet_cubes,
            "purity_pct": round(100.0 * n_pure / max(len(items), 1), 1),
            "n_pure": n_pure,
            "n_feuilles": len(items),
            "n_studio_scored": n_matched_studio,
            "n_clarity_scored": n_clarity_scored,
        }

        return {
            "track_id": self.track_id,
            "label": self.label,
            "scroll": self.scroll,
            "voxel_um": self.voxel_um,
            "grid_step": self.grid_step,
            "n_feuilles": len(items),
            "n_studio_scored": n_matched_studio,
            "studio_updated_utc": studio_idx.get("updated_utc"),
            "studio_model": studio_idx.get("model_name", "studio"),
            "scorecard": scorecard,
            "feuilles": items,
        }

    def _build_or_load_overview_geom(self) -> Dict[str, Any]:
        self._ensure_fresh_manifest()
        with self._lock:
            if self._overview_geom is not None:
                return self._overview_geom

            cache_dir = self.export_dir / ".dashboard_cache"
            cache_file = cache_dir / f"overview_geom_v1_{self.target_overview_verts}.npz"
            mf_mtime = self._manifest_sig[0]
            if cache_file.is_file():
                try:
                    c_mtime = cache_file.stat().st_mtime
                    if c_mtime >= mf_mtime:
                        with np.load(cache_file, allow_pickle=False) as d:
                            if int(d["n_feuilles"]) == len(self.feuilles):
                                geom = {k: d[k] for k in d.files}
                                self._overview_geom = geom
                                return geom
                except Exception:
                    pass

            t0 = time.perf_counter()
            self._ensure_ply()

            total_full_v = max(1, sum(int(r.get("n_verts", 0)) for r in self.feuilles))
            # Choose uniform integer grid decimation stride so total vertices ~= target_overview_verts
            base_stride = max(1, int(round(np.sqrt(total_full_v / float(self.target_overview_verts)))))

            pos_list, nrm_list, idx_list = [], [], []
            fidx_list, frgb_list, grgb_list = [], [], []
            # Per-feuille mapping from decimated vertex -> local neighborhood of original grid indices
            # Store (feuille_idx, stride_used, sub_vr, sub_vc, orig_v_count) via flat arrays!
            v_offsets = np.zeros(len(self.feuilles) + 1, dtype=np.int32)
            strides_used = np.ones(len(self.feuilles), dtype=np.int16)
            sub_vr_list, sub_vc_list = [], []
            grid_hw = np.zeros((len(self.feuilles), 2), dtype=np.int32)

            v_cur = 0
            for idx, rec in enumerate(self.feuilles):
                name = rec["name"]
                seg_dir = self._tifxyz_path(rec)
                if not (seg_dir / "x.tif").is_file():
                    v_offsets[idx + 1] = v_cur
                    continue
                xyz_grid, valid_mask, step = _load_tifxyz_grid(seg_dir)
                H, W = valid_mask.shape
                grid_hw[idx] = [H, W]

                # Adaptive stride: keep small sheets crisp, decimate huge sheets smoothly
                nv_full = int(valid_mask.sum())
                if nv_full <= 1500:
                    s = 1
                elif nv_full <= 6000:
                    s = min(base_stride, 2)
                else:
                    s = base_stride
                strides_used[idx] = s

                # Map original (r, c) -> row-major valid index [0..nv_full-1] for PLY frag_rgb lookup
                orig_idx_map = np.full((H, W), -1, dtype=np.int32)
                ovr, ovc = np.nonzero(valid_mask)
                orig_idx_map[ovr, ovc] = np.arange(len(ovr), dtype=np.int32)

                if s == 1:
                    rs = np.arange(H, dtype=np.int32)
                    cs = np.arange(W, dtype=np.int32)
                else:
                    rs = np.arange(0, H, s, dtype=np.int32)
                    if rs[-1] != H - 1:
                        rs = np.append(rs, H - 1)
                    cs = np.arange(0, W, s, dtype=np.int32)
                    if cs[-1] != W - 1:
                        cs = np.append(cs, W - 1)

                sub_xyz = xyz_grid[np.ix_(rs, cs)]
                sub_val = valid_mask[np.ix_(rs, cs)]
                svr, svc, faces = _grid_to_tri_indices(sub_xyz, sub_val, max_edge=2.6 * step * s)
                if len(svr) == 0 or len(faces) == 0:
                    v_offsets[idx + 1] = v_cur
                    continue

                orig_r = rs[svr]
                orig_c = cs[svc]
                orig_local_idx = orig_idx_map[orig_r, orig_c]

                verts = sub_xyz[svr, svc].astype(np.float32)

                # Pull exact normals & fragment colors from bundled_fragments.ply when aligned
                p0, p1 = self.ply_offsets.get(name, (0, 0))
                if (
                    self._ply_nrms is not None
                    and (p1 - p0) == len(ovr)
                    and p1 <= len(self._ply_nrms)
                ):
                    nrms = self._ply_nrms[p0 + orig_local_idx]
                    frag_rgb = self._ply_frag_rgb[p0 + orig_local_idx]
                else:
                    nrm_grid = _compute_grid_normals(sub_xyz, sub_val)
                    nrms = nrm_grid[svr, svc]
                    frag_rgb = np.tile(np.array(rec.get("color_rgb", [180, 180, 180]), dtype=np.uint8), (len(verts), 1))

                nrms_i8 = np.clip(np.rint(nrms * 127.0), -127, 127).astype(np.int8)
                f_rgb = np.tile(np.array(rec.get("color_rgb", [180, 180, 180]), dtype=np.uint8), (len(verts), 1))

                pos_list.append(verts)
                nrm_list.append(nrms_i8)
                idx_list.append(faces + np.uint32(v_cur))
                fidx_list.append(np.full(len(verts), idx, dtype=np.uint16))
                frgb_list.append(f_rgb)
                grgb_list.append(frag_rgb)
                sub_vr_list.append(orig_r.astype(np.int32))
                sub_vc_list.append(orig_c.astype(np.int32))
                self._valid_nz_cache[name] = (H, W, ovr.astype(np.int32), ovc.astype(np.int32))

                v_cur += len(verts)
                v_offsets[idx + 1] = v_cur

            if pos_list:
                positions = np.concatenate(pos_list, axis=0)
                normals = np.concatenate(nrm_list, axis=0)
                indices = np.concatenate(idx_list, axis=0)
                feuille_idx = np.concatenate(fidx_list, axis=0)
                feuille_rgb = np.concatenate(frgb_list, axis=0)
                frag_rgb = np.concatenate(grgb_list, axis=0)
                sub_vr = np.concatenate(sub_vr_list, axis=0)
                sub_vc = np.concatenate(sub_vc_list, axis=0)
                bbox_min = positions.min(axis=0).astype(np.float32)
                bbox_max = positions.max(axis=0).astype(np.float32)
            else:
                positions = np.empty((0, 3), dtype=np.float32)
                normals = np.empty((0, 3), dtype=np.int8)
                indices = np.empty((0, 3), dtype=np.uint32)
                feuille_idx = np.empty((0,), dtype=np.uint16)
                feuille_rgb = np.empty((0, 3), dtype=np.uint8)
                frag_rgb = np.empty((0, 3), dtype=np.uint8)
                sub_vr = np.empty((0,), dtype=np.int32)
                sub_vc = np.empty((0,), dtype=np.int32)
                bbox_min = np.zeros(3, dtype=np.float32)
                bbox_max = np.ones(3, dtype=np.float32)

            geom = {
                "n_feuilles": np.int32(len(self.feuilles)),
                "positions": positions,
                "normals": normals,
                "indices": indices,
                "feuille_idx": feuille_idx,
                "feuille_rgb": feuille_rgb,
                "frag_rgb": frag_rgb,
                "v_offsets": v_offsets,
                "strides_used": strides_used,
                "sub_vr": sub_vr,
                "sub_vc": sub_vc,
                "grid_hw": grid_hw,
                "bbox_min": bbox_min,
                "bbox_max": bbox_max,
            }
            try:
                cache_dir.mkdir(parents=True, exist_ok=True)
                tmp = cache_file.with_suffix(".tmp.npz")
                np.savez(tmp, **geom)
                os.replace(tmp, cache_file)
            except Exception:
                pass
            print(
                f"[dashboard] Built overview cache for {self.track_id}: {len(self.feuilles)} feuilles, "
                f"{len(positions):,} verts, {len(indices):,} tris (base_stride={base_stride}) in {time.perf_counter()-t0:.2f}s",
                flush=True,
            )
            self._overview_geom = geom
            return geom

    def _gather_overview_studio_and_ct(self, geom: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, int]:
        """Gather live Studio ink (local s×s max so thin strokes stay crisp!) & CT per overview vertex."""
        n_verts = len(geom["positions"])
        ct_u8 = np.zeros(n_verts, dtype=np.uint8)
        studio_u8 = np.zeros(n_verts, dtype=np.uint8)

        studio_idx = self.get_studio_index()
        s_map = studio_idx.get("feuilles", {})
        if not s_map or n_verts == 0:
            return ct_u8, studio_u8, 0

        studio_dir = self.export_dir / "studio"
        v_offsets = geom["v_offsets"]
        strides_used = geom["strides_used"]
        sub_vr = geom["sub_vr"]
        sub_vc = geom["sub_vc"]
        grid_hw = geom["grid_hw"]

        n_scored = 0
        for idx, rec in enumerate(self.feuilles):
            name = rec["name"]
            if name not in s_map:
                continue
            v0, v1 = int(v_offsets[idx]), int(v_offsets[idx + 1])
            if v1 <= v0:
                continue
            s_bin_p = studio_dir / Path(s_map[name].get("vertex_studio_bin", f"{name}_vertex_studio.bin")).name
            c_bin_p = studio_dir / Path(s_map[name].get("vertex_ct_bin", f"{name}_vertex_ct.bin")).name
            if not s_bin_p.is_file():
                continue

            # Retrieve cached exact valid_mask row-major indices (or load once & cache)
            nz = self._valid_nz_cache.get(name)
            if nz is None:
                seg_dir = self._tifxyz_path(rec)
                if not (seg_dir / "x.tif").is_file():
                    continue
                _, valid_mask, _ = _load_tifxyz_grid(seg_dir)
                H_m, W_m = valid_mask.shape
                vr_m, vc_m = np.nonzero(valid_mask)
                nz = (H_m, W_m, vr_m.astype(np.int32), vc_m.astype(np.int32))
                self._valid_nz_cache[name] = nz
            H, W, vr_all, vc_all = nz
            if H != int(grid_hw[idx, 0]) or W != int(grid_hw[idx, 1]):
                continue
            n_valid = len(vr_all)

            s_flat = np.fromfile(s_bin_p, dtype=np.uint8)
            if len(s_flat) != n_valid:
                continue
            s_grid = np.zeros((H, W), dtype=np.uint8)
            s_grid[vr_all, vc_all] = s_flat

            stride = int(strides_used[idx])
            rr = sub_vr[v0:v1].astype(np.int32)
            cc = sub_vc[v0:v1].astype(np.int32)
            if stride > 1:
                # Max-pool Studio probability over local stride x stride window so thin ink strokes pop!
                from scipy.ndimage import maximum_filter
                s_grid_max = maximum_filter(s_grid, size=stride)
                studio_u8[v0:v1] = s_grid_max[rr, cc]
            else:
                studio_u8[v0:v1] = s_grid[rr, cc]

            if c_bin_p.is_file():
                c_flat = np.fromfile(c_bin_p, dtype=np.uint8)
                if len(c_flat) == n_valid:
                    c_grid = np.zeros((H, W), dtype=np.uint8)
                    c_grid[vr_all, vc_all] = c_flat
                    ct_u8[v0:v1] = c_grid[rr, cc]

            n_scored += 1

        return ct_u8, studio_u8, n_scored

    def build_overview_mesh_bin(self) -> bytes:
        geom = self._build_or_load_overview_geom()
        ct_u8, studio_u8, _ = self._gather_overview_studio_and_ct(geom)
        pos = np.ascontiguousarray(geom["positions"], dtype="<f4")
        nrm = np.ascontiguousarray(geom["normals"], dtype="i1")
        idx = np.ascontiguousarray(geom["indices"], dtype="<u4")
        fidx = np.ascontiguousarray(geom["feuille_idx"], dtype="<u2")
        frgb = np.ascontiguousarray(geom["feuille_rgb"], dtype="u1")
        grgb = np.ascontiguousarray(geom["frag_rgb"], dtype="u1")
        bmin = geom["bbox_min"]
        bmax = geom["bbox_max"]

        header = struct.pack(
            "<4sIII6f",
            b"QOV1",
            len(pos),
            idx.size,
            len(self.feuilles),
            float(bmin[0]), float(bmin[1]), float(bmin[2]),
            float(bmax[0]), float(bmax[1]), float(bmax[2]),
        )
        return b"".join(
            [
                header,
                pos.tobytes(),
                _pad4(nrm.tobytes()),
                idx.tobytes(),
                _pad4(fidx.tobytes()),
                _pad4(frgb.tobytes()),
                _pad4(grgb.tobytes()),
                _pad4(ct_u8.tobytes()),
                _pad4(studio_u8.tobytes()),
            ]
        )

    def build_overview_studio_bin(self) -> bytes:
        geom = self._build_or_load_overview_geom()
        ct_u8, studio_u8, n_scored = self._gather_overview_studio_and_ct(geom)
        header = struct.pack("<4sII", b"QOS1", len(geom["positions"]), n_scored)
        return b"".join([header, _pad4(ct_u8.tobytes()), _pad4(studio_u8.tobytes())])

    def build_feuille_mesh_bin(self, fid: str) -> Optional[bytes]:
        self._ensure_fresh_manifest()
        if fid not in self.name_to_idx:
            return None
        idx = self.name_to_idx[fid]
        rec = self.feuilles[idx]

        # Build or retrieve cached full-resolution geometry for this feuille
        with self._lock:
            fg = self._feuille_geom_cache.get(fid)
        if fg is None:
            self._ensure_ply()
            seg_dir = self._tifxyz_path(rec)
            if not (seg_dir / "x.tif").is_file():
                return None
            xyz_grid, valid_mask, step = _load_tifxyz_grid(seg_dir)
            H, W = valid_mask.shape
            vr, vc, faces = _grid_to_tri_indices(xyz_grid, valid_mask, max_edge=2.6 * step)
            if len(vr) == 0:
                return None
            verts = xyz_grid[vr, vc].astype(np.float32)
            # Exact pixel-aligned UVs for flipY=false Three.js textures!
            u = vc.astype(np.float32) / float(max(W - 1, 1))
            v = vr.astype(np.float32) / float(max(H - 1, 1))
            uvs = np.stack([u, v], axis=1).astype(np.float32)

            p0, p1 = self.ply_offsets.get(fid, (0, 0))
            if self._ply_nrms is not None and (p1 - p0) == len(verts) and p1 <= len(self._ply_nrms):
                nrms = self._ply_nrms[p0:p1]
                frag_rgb = self._ply_frag_rgb[p0:p1]
            else:
                nrm_grid = _compute_grid_normals(xyz_grid, valid_mask)
                nrms = nrm_grid[vr, vc]
                frag_rgb = np.tile(np.array(rec.get("color_rgb", [180, 180, 180]), dtype=np.uint8), (len(verts), 1))

            nrms_i8 = np.clip(np.rint(nrms * 127.0), -127, 127).astype(np.int8)
            fg = {
                "positions": np.ascontiguousarray(verts, dtype="<f4"),
                "normals": np.ascontiguousarray(nrms_i8, dtype="i1"),
                "uvs": np.ascontiguousarray(uvs, dtype="<f4"),
                "indices": np.ascontiguousarray(faces, dtype="<u4"),
                "frag_rgb": np.ascontiguousarray(frag_rgb, dtype="u1"),
                "grid_h": H,
                "grid_w": W,
                "bbox_min": verts.min(axis=0).astype(np.float32),
                "bbox_max": verts.max(axis=0).astype(np.float32),
            }
            with self._lock:
                if len(self._feuille_geom_cache) >= 24:
                    self._feuille_geom_cache.pop(next(iter(self._feuille_geom_cache)))
                self._feuille_geom_cache[fid] = fg

        n_verts = len(fg["positions"])
        studio_dir = self.export_dir / "studio"
        studio_idx = self.get_studio_index()
        s_entry = studio_idx.get("feuilles", {}).get(fid, {})

        ct_png_p = studio_dir / Path(s_entry.get("ct_png", f"{fid}_ct.png")).name
        st_png_p = studio_dir / Path(s_entry.get("studio_png", f"{fid}_studio.png")).name
        c_bin_p = studio_dir / Path(s_entry.get("vertex_ct_bin", f"{fid}_vertex_ct.bin")).name
        s_bin_p = studio_dir / Path(s_entry.get("vertex_studio_bin", f"{fid}_vertex_studio.bin")).name

        has_ct_tex = ct_png_p.is_file() or (self.export_dir / "unwraps" / f"unwrap_{fid}.png").is_file()
        has_st_tex = st_png_p.is_file()
        ct_u8 = np.zeros(n_verts, dtype=np.uint8)
        st_u8 = np.zeros(n_verts, dtype=np.uint8)
        has_v_ct = False
        has_v_st = False

        if c_bin_p.is_file():
            arr = np.fromfile(c_bin_p, dtype=np.uint8)
            if len(arr) == n_verts:
                ct_u8 = arr
                has_v_ct = True
        if s_bin_p.is_file():
            arr = np.fromfile(s_bin_p, dtype=np.uint8)
            if len(arr) == n_verts:
                st_u8 = arr
                has_v_st = True

        flags = (
            (1 if has_ct_tex else 0)
            | (2 if has_st_tex else 0)
            | (4 if has_v_ct else 0)
            | (8 if has_v_st else 0)
        )
        bmin, bmax = fg["bbox_min"], fg["bbox_max"]
        header = struct.pack(
            "<4sIIIII6f",
            b"QFM1",
            n_verts,
            fg["indices"].size,
            flags,
            int(fg["grid_h"]),
            int(fg["grid_w"]),
            float(bmin[0]), float(bmin[1]), float(bmin[2]),
            float(bmax[0]), float(bmax[1]), float(bmax[2]),
        )
        return b"".join(
            [
                header,
                fg["positions"].tobytes(),
                _pad4(fg["normals"].tobytes()),
                fg["uvs"].tobytes(),
                fg["indices"].tobytes(),
                _pad4(fg["frag_rgb"].tobytes()),
                _pad4(ct_u8.tobytes()),
                _pad4(st_u8.tobytes()),
            ]
        )

    def resolve_image_path(self, fid: str, kind: str) -> Optional[Path]:
        self._ensure_fresh_manifest()
        if fid not in self.name_to_idx:
            return None
        studio_dir = self.export_dir / "studio"
        unwrap_dir = self.export_dir / "unwraps"
        s_entry = self.get_studio_index().get("feuilles", {}).get(fid, {})

        if kind == "ct.png":
            p = studio_dir / Path(s_entry.get("ct_png", f"{fid}_ct.png")).name
            if p.is_file():
                return p
            fb = unwrap_dir / f"unwrap_{fid}.png"
            return fb if fb.is_file() else None
        if kind == "studio.png":
            p = studio_dir / Path(s_entry.get("studio_png", f"{fid}_studio.png")).name
            return p if p.is_file() else None
        if kind == "unwrap.png":
            fb = unwrap_dir / f"unwrap_{fid}.png"
            if fb.is_file():
                return fb
            p = studio_dir / Path(s_entry.get("ct_png", f"{fid}_ct.png")).name
            return p if p.is_file() else None
        if kind == "unwrap_seams.png":
            fb = unwrap_dir / f"unwrap_{fid}_seams.png"
            return fb if fb.is_file() else None
        return None

    def render_thumb_overlay_png(self, fid: str, max_size: int = 360, thresh: float = 0.28) -> Optional[bytes]:
        """Render a compact CT + Turbo Studio Ink overlay thumbnail PNG for the Ink Gallery."""
        self._ensure_fresh_manifest()
        if fid not in self.name_to_idx:
            return None
        max_size = max(64, min(768, int(max_size)))
        thr_u8 = max(1, min(250, int(round(float(thresh) * 255.0))))
        ct_p = self.resolve_image_path(fid, "ct.png")
        st_p = self.resolve_image_path(fid, "studio.png")
        if ct_p is None and st_p is None:
            return None
        mt = (ct_p.stat().st_mtime if ct_p else 0.0) + (st_p.stat().st_mtime if st_p else 0.0)
        ckey = (THUMB_TURBO_VERSION, fid, max_size, thr_u8, round(mt, 2))
        with self._lock:
            cached = self._thumb_cache.get(ckey)
            if cached is not None:
                self._thumb_cache.move_to_end(ckey)
                return cached

        base_img = Image.open(ct_p).convert("L") if ct_p is not None else None
        st_img = Image.open(st_p).convert("L") if st_p is not None else None
        ref = base_img or st_img
        assert ref is not None
        w0, h0 = ref.size
        scale = min(1.0, float(max_size) / float(max(w0, h0, 1)))
        tw, th = max(1, int(round(w0 * scale))), max(1, int(round(h0 * scale)))

        if base_img is not None:
            ct_arr = np.asarray(base_img.resize((tw, th), Image.Resampling.BILINEAR), dtype=np.float32)
            rgb = np.stack([ct_arr, ct_arr, ct_arr], axis=-1)
        else:
            rgb = np.full((th, tw, 3), 12.0, dtype=np.float32)

        if st_img is not None:
            # Max-preserving shrink for thin ink strokes if downsampling > 1.5x
            s_raw = np.asarray(st_img, dtype=np.uint8)
            if max(s_raw.shape) > max(tw, th) * 1.5:
                step_r = max(1, s_raw.shape[0] // th)
                step_c = max(1, s_raw.shape[1] // tw)
                hr, hc = (s_raw.shape[0] // step_r) * step_r, (s_raw.shape[1] // step_c) * step_c
                s_pool = s_raw[:hr, :hc].reshape(hr // step_r, step_r, hc // step_c, step_c).max(axis=(1, 3))
                st_arr = np.asarray(Image.fromarray(s_pool).resize((tw, th), Image.Resampling.BILINEAR), dtype=np.uint8)
            else:
                st_arr = np.asarray(st_img.resize((tw, th), Image.Resampling.BILINEAR), dtype=np.uint8)
            mask = st_arr >= thr_u8
            if np.any(mask):
                # Map direct probability p in [0, 1] through exact Google Turbo LUT (blue->cyan->green->orange->crimson)
                vals = st_arr[mask]
                ink = _TURBO_LUT[vals].astype(np.float32)
                ramp = np.clip((vals.astype(np.float32) - thr_u8) / max(255.0 - thr_u8, 1.0), 0.0, 1.0)
                alpha = (0.86 * (0.45 + 0.55 * ramp))[:, None]
                rgb[mask] = rgb[mask] * (1.0 - alpha) + ink * alpha

        out_img = Image.fromarray(np.clip(np.rint(rgb), 0, 255).astype(np.uint8))
        buf = io.BytesIO()
        out_img.save(buf, format="PNG", optimize=False)
        data = buf.getvalue()
        with self._lock:
            self._thumb_cache[ckey] = data
            while len(self._thumb_cache) > 256:
                self._thumb_cache.popitem(last=False)
        return data

    def get_ablation_summary(self) -> Dict[str, Any]:
        """Compute quantitative ablation summary (area, density, Studio ink, top-10 ink sheets)."""
        self._ensure_fresh_manifest()
        studio_idx = self.get_studio_index()
        s_map = studio_idx.get("feuilles", {})
        areas_mm2: List[float] = []
        cubes_list: List[int] = []
        vpm_list: List[float] = []
        ink_gt05_total = 0.0
        ink_gt03_total = 0.0
        ink_sheets: List[Dict[str, Any]] = []
        n_matched_studio = 0

        for rec in self.feuilles:
            name = rec["name"]
            a_mm2 = float(rec.get("mesh_area_mm2") or rec.get("area_mm2") or 0.0)
            nc = max(1, int(rec.get("n_cubes", 1)))
            vpm = float(rec.get("verts_per_mm2", 0.0))
            areas_mm2.append(a_mm2)
            cubes_list.append(nc)
            if vpm > 0:
                vpm_list.append(vpm)
            se = s_map.get(name)
            if se:
                n_matched_studio += 1
                i05 = float(se.get("ink_area_mm2_gt05", 0.0))
                i03 = float(se.get("ink_area_mm2_gt03", 0.0))
                ink_gt05_total += i05
                ink_gt03_total += i03
                raw_cl = se.get("text_clarity_score")
                cl_v = round(float(raw_cl), 2) if isinstance(raw_cl, (int, float)) else None
                ink_sheets.append(
                    {
                        "id": name,
                        "text_clarity_score": cl_v,
                        "ink_mm2": round(i05, 2),
                        "ink_mm2_gt03": round(i03, 2),
                        "p99": round(float(se.get("p99_prob", 0.0)), 3),
                        "max": round(float(se.get("max_prob", 0.0)), 3),
                        "area_cm2": round(a_mm2 / 100.0, 2),
                        "n_cubes": nc,
                    }
                )

        areas_sorted = sorted(areas_mm2, reverse=True)
        total_cubes = sum(cubes_list)
        total_area_mm2 = sum(areas_mm2)
        top_rec = max(
            self.feuilles,
            key=lambda r: float(r.get("mesh_area_mm2") or r.get("area_mm2") or 0.0),
            default=None,
        )
        ink_sheets.sort(
            key=lambda x: (
                -(x["text_clarity_score"] if x["text_clarity_score"] is not None else -1.0),
                -x["ink_mm2"],
                -x["p99"],
            )
        )

        return {
            "id": self.track_id,
            "label": self.label,
            "n_feuilles": len(self.feuilles),
            "area_top422_cm2": round(sum(areas_sorted[:422]) / 100.0, 2),
            "area_top600_cm2": round(sum(areas_sorted[:600]) / 100.0, 2),
            "total_area_cm2": round(total_area_mm2 / 100.0, 2),
            "mean_mm2_per_cube": round(total_area_mm2 / max(total_cubes, 1), 2),
            "median_verts_per_mm2": round(float(np.median(vpm_list)), 1) if vpm_list else 0.0,
            "top_feuille_id": top_rec["name"] if top_rec else None,
            "top_feuille_cm2": round(
                float((top_rec.get("mesh_area_mm2") or top_rec.get("area_mm2") or 0.0)) / 100.0, 2
            ) if top_rec else 0.0,
            "top_feuille_cubes": int(top_rec.get("n_cubes", 0)) if top_rec else 0,
            "n_studio_scored": n_matched_studio,
            "total_studio_ink_mm2": round(ink_gt05_total, 2),
            "total_studio_ink_mm2_gt03": round(ink_gt03_total, 2),
            "purity_pct": round(
                100.0
                * sum(
                    1
                    for r in self.feuilles
                    if float(r.get("mesh_area_mm2") or r.get("area_mm2") or 0.0)
                    / max(float(r.get("area_mm2") or 1e-6), 1e-6)
                    >= 0.90
                )
                / max(len(self.feuilles), 1),
                1,
            ),
            "top10_ink_sheets": ink_sheets[:10],
        }

    def get_cube_coverage(self) -> Dict[str, Any]:
        """Compute per-640^3-cube stitched coverage vs extracted fragments to spotlight weak/absent fit."""
        self._ensure_fresh_manifest()
        if self._cube_cov_cache is not None:
            return self._cube_cov_cache

        geom = self._build_or_load_overview_geom()
        pos = geom["positions"]  # (N, 3) in (X, Y, Z)
        fidx = geom["feuille_idx"]  # (N,)
        v_offsets = geom["v_offsets"]

        # Read extract_manifest.json if present alongside export/
        extract_mf_p = self.export_dir.parent / "extract" / "extract_manifest.json"
        has_extract = extract_mf_p.is_file()
        cube_size = 640
        origin_zyx = [0, 0, 0]
        phase_zyx = [0, 0, 0]
        extracted_map: Dict[Tuple[int, int, int], Dict[str, int]] = {}
        shape_zyx: Optional[List[int]] = None

        if has_extract:
            try:
                emf = json.loads(extract_mf_p.read_text(encoding="utf-8"))
                cube_size = int(emf.get("cube_size", 640))
                origin_zyx = [int(v) for v in emf.get("origin_zyx", [0, 0, 0])]
                phase_zyx = [int(v) for v in emf.get("phase_zyx", [0, 0, 0])]
                if isinstance(emf.get("shape_zyx"), list) and len(emf["shape_zyx"]) == 3:
                    shape_zyx = [int(v) for v in emf["shape_zyx"]]
                for c in emf.get("cubes", []):
                    cid = tuple(int(v) for v in c["cube_id"])
                    extracted_map[cid] = {
                        "n_fragments": int(c.get("n_fragments", 0)),
                        "n_splits": int(c.get("n_splits", 0)),
                    }
            except Exception:
                has_extract = False

        if not has_extract and len(pos) > 0:
            bmin = geom["bbox_min"]  # (X, Y, Z)
            origin_zyx = [
                int(np.floor(float(bmin[2]) / cube_size)) * cube_size,
                int(np.floor(float(bmin[1]) / cube_size)) * cube_size,
                int(np.floor(float(bmin[0]) / cube_size)) * cube_size,
            ]

        def _axis_idx(coord: np.ndarray, orig: int, phase: int) -> np.ndarray:
            rel = coord - float(orig)
            if phase > 0:
                idx_a = np.where(rel < phase, 0, 1 + np.floor((rel - phase) / cube_size).astype(np.int32))
            else:
                idx_a = np.floor(rel / cube_size).astype(np.int32)
            return np.maximum(0, idx_a)

        def _axis_bounds(ci: int, orig: int, phase: int, max_len: Optional[int]) -> Tuple[int, int]:
            if phase > 0:
                lo = orig if ci == 0 else orig + phase + (ci - 1) * cube_size
                hi = orig + phase if ci == 0 else orig + phase + ci * cube_size
            else:
                lo = orig + ci * cube_size
                hi = lo + cube_size
            if max_len is not None:
                hi = min(hi, orig + max_len)
            return int(lo), int(hi)

        # Normalize per-vertex area weight so cube areas sum exactly to each feuille's true mesh_area_mm2
        n_f = len(self.feuilles)
        v_weight = np.zeros(len(pos), dtype=np.float32)
        for idx, rec in enumerate(self.feuilles):
            v0, v1 = int(v_offsets[idx]), int(v_offsets[idx + 1])
            if v1 > v0:
                a_mm2 = float(rec.get("mesh_area_mm2") or rec.get("area_mm2") or 0.0)
                v_weight[v0:v1] = a_mm2 / float(v1 - v0)

        cube_area: Dict[Tuple[int, int, int], float] = {}
        cube_sheets: Dict[Tuple[int, int, int], Dict[int, float]] = {}

        if len(pos) > 0:
            cz = _axis_idx(pos[:, 2], origin_zyx[0], phase_zyx[0])
            cy = _axis_idx(pos[:, 1], origin_zyx[1], phase_zyx[1])
            cx = _axis_idx(pos[:, 0], origin_zyx[2], phase_zyx[2])

            # Group by (cz, cy, cx, feuille_idx) via compact 64-bit key for O(N log N) exact aggregation
            keys = (
                (cz.astype(np.int64) << 44)
                | (cy.astype(np.int64) << 30)
                | (cx.astype(np.int64) << 16)
                | fidx.astype(np.int64)
            )
            order = np.argsort(keys, kind="mergesort")
            ks = keys[order]
            ws = v_weight[order]
            change = np.empty(len(ks) + 1, dtype=np.int64)
            change[0] = 0
            change[-1] = len(ks)
            if len(ks) > 1:
                diffs = np.flatnonzero(ks[1:] != ks[:-1]) + 1
                change = np.concatenate(([0], diffs, [len(ks)]))
            sums = np.add.reduceat(ws, change[:-1])
            ukeys = ks[change[:-1]]

            for k_val, a_val in zip(ukeys.tolist(), sums.tolist()):
                fi = int(k_val & 0xFFFF)
                cxi = int((k_val >> 16) & 0x3FFF)
                cyi = int((k_val >> 30) & 0x3FFF)
                czi = int((k_val >> 44) & 0x3FFF)
                cid = (czi, cyi, cxi)
                cube_area[cid] = cube_area.get(cid, 0.0) + float(a_val)
                sd = cube_sheets.setdefault(cid, {})
                sd[fi] = sd.get(fi, 0.0) + float(a_val)

        # Determine active cube set: any cube with extracted fragments OR stitched area OR interior gap
        active_cids = set(cube_area.keys())
        for cid, info in extracted_map.items():
            if info["n_fragments"] > 0:
                active_cids.add(cid)
        if not has_extract and cube_area:
            # Also flag enclosed interior gap cubes (0 stitched area, >= 4 populated 6-neighbors)
            cand_gaps: Dict[Tuple[int, int, int], int] = {}
            for czi, cyi, cxi in cube_area.keys():
                for dz, dy, dx in ((1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)):
                    nb = (czi + dz, cyi + dy, cxi + dx)
                    if nb[0] >= 0 and nb[1] >= 0 and nb[2] >= 0 and nb not in cube_area:
                        cand_gaps[nb] = cand_gaps.get(nb, 0) + 1
            for nb, cnt in cand_gaps.items():
                if cnt >= 4:
                    active_cids.add(nb)

        counts = {"absent": 0, "weak": 0, "moderate": 0, "solid": 0}
        cubes_out: List[Dict[str, Any]] = []
        for cid in sorted(active_cids):
            czi, cyi, cxi = cid
            z_lo, z_hi = _axis_bounds(czi, origin_zyx[0], phase_zyx[0], shape_zyx[0] if shape_zyx else None)
            y_lo, y_hi = _axis_bounds(cyi, origin_zyx[1], phase_zyx[1], shape_zyx[1] if shape_zyx else None)
            x_lo, x_hi = _axis_bounds(cxi, origin_zyx[2], phase_zyx[2], shape_zyx[2] if shape_zyx else None)

            st_area = float(cube_area.get(cid, 0.0))
            sd = cube_sheets.get(cid, {})
            n_sh = len(sd)
            mean_per_sh = st_area / float(max(n_sh, 1)) if n_sh > 0 else 0.0
            ext_info = extracted_map.get(cid)
            n_ext_frags = int(ext_info["n_fragments"]) if ext_info is not None else -1

            if st_area < 25.0:
                status = "absent"
            elif st_area < 150.0 or mean_per_sh < 14.0 or (n_ext_frags > 0 and (st_area / n_ext_frags) < 1.5):
                status = "weak"
            elif st_area < 400.0 or mean_per_sh < 22.0:
                status = "moderate"
            else:
                status = "solid"
            counts[status] += 1

            top_sh = sorted(sd.items(), key=lambda kv: -kv[1])[:4]
            top_names = [
                {"id": self.feuilles[fi]["name"], "area_mm2": round(ar, 1)}
                for fi, ar in top_sh
                if 0 <= fi < len(self.feuilles)
            ]
            cubes_out.append(
                {
                    "cube_id": [czi, cyi, cxi],
                    "bbox_xyz": [[x_lo, y_lo, z_lo], [x_hi, y_hi, z_hi]],
                    "stitched_area_mm2": round(st_area, 1),
                    "n_exported_sheets": n_sh,
                    "mean_mm2_per_sheet": round(mean_per_sh, 1),
                    "n_extracted_fragments": n_ext_frags,
                    "status": status,
                    "top_sheets": top_names,
                }
            )

        res = {
            "track_id": self.track_id,
            "cube_size": cube_size,
            "origin_zyx": origin_zyx,
            "phase_zyx": phase_zyx,
            "has_extract_manifest": has_extract,
            "n_active_cubes": len(cubes_out),
            "counts": counts,
            "cubes": cubes_out,
        }
        self._cube_cov_cache = res
        return res


class DashboardRegistry:
    """Auto-discovers and refreshes available Stage 2 export tracks."""

    def __init__(
        self,
        runs_dir: Optional[Path] = None,
        explicit_tracks: Optional[List[Tuple[str, str, Path]]] = None,
        target_overview_verts: int = 1_250_000,
    ) -> None:
        self.runs_dir = runs_dir
        self.explicit_tracks = explicit_tracks or []
        self.target_overview_verts = target_overview_verts
        self.tracks: Dict[str, TrackState] = {}
        self.track_order: List[str] = []
        self._lock = threading.Lock()
        self.refresh()

    def refresh(self) -> None:
        with self._lock:
            candidates: List[Tuple[str, str, Path]] = list(self.explicit_tracks)
            if self.runs_dir is not None and self.runs_dir.is_dir():
                for tid, label, rel in DEFAULT_TRACK_SPECS:
                    p = self.runs_dir / rel
                    if (p / "export_manifest.json").is_file():
                        candidates.append((tid, label, p))
                # Also auto-discover any other `*/export/export_manifest.json`
                known_paths = {c[2].resolve() for c in candidates}
                for mf in sorted(self.runs_dir.glob("*/export/export_manifest.json")):
                    exp = mf.parent.resolve()
                    if exp not in known_paths:
                        tid = exp.parent.name
                        candidates.append((tid, tid, exp))
                        known_paths.add(exp)

            ordered_ids: List[str] = []
            for tid, label, exp in candidates:
                if tid not in self.tracks and (exp / "export_manifest.json").is_file():
                    try:
                        self.tracks[tid] = TrackState(
                            tid, label, exp, target_overview_verts=self.target_overview_verts
                        )
                    except Exception as e:
                        print(f"[dashboard] Warning: could not load track {tid} at {exp}: {e}", flush=True)
                if tid in self.tracks and tid not in ordered_ids:
                    ordered_ids.append(tid)
            for dead in list(self.tracks.keys()):
                if dead not in ordered_ids:
                    del self.tracks[dead]
            self.track_order = ordered_ids

    def list_tracks(self) -> List[Dict[str, Any]]:
        self.refresh()
        out = []
        for tid in self.track_order:
            st = self.tracks[tid]
            st._ensure_fresh_manifest()
            s_idx = st.get_studio_index()
            s_map = s_idx.get("feuilles", {})
            n_matched = sum(1 for f in st.feuilles if f["name"] in s_map)
            out.append(
                {
                    "id": tid,
                    "label": st.label,
                    "export_dir": str(st.export_dir),
                    "n_feuilles": len(st.feuilles),
                    "n_studio_scored": n_matched,
                    "voxel_um": st.voxel_um,
                }
            )
        return out

    def get(self, tid: str) -> Optional[TrackState]:
        if tid not in self.tracks:
            self.refresh()
        return self.tracks.get(tid)


    def get_ablation_payload(self) -> Dict[str, Any]:
        self.refresh()
        rows = []
        for tid in self.track_order:
            st = self.tracks[tid]
            rows.append(st.get_ablation_summary())
        return {
            "qual_reference": QUAL_REFERENCE_META,
            "tracks": rows,
        }


class PinStore:
    """Thread-safe atomic JSON persistence for Click-to-Pin Weakness Triage."""

    def __init__(self, pins_file: Path) -> None:
        self.pins_file = pins_file.resolve()
        self._lock = threading.Lock()
        self._pins: List[Dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if self.pins_file.is_file():
            try:
                data = json.loads(self.pins_file.read_text(encoding="utf-8"))
                if isinstance(data, dict) and isinstance(data.get("pins"), list):
                    self._pins = list(data["pins"])
                elif isinstance(data, list):
                    self._pins = list(data)
            except Exception:
                self._pins = []

    def _save_unlocked(self) -> None:
        self.pins_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.pins_file.with_suffix(self.pins_file.suffix + ".tmp")
        payload = {"schema_version": 1, "pins": self._pins}
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, self.pins_file)

    def list_pins(self, track_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._lock:
            if track_id:
                return [dict(p) for p in self._pins if p.get("track_id") == track_id]
            return [dict(p) for p in self._pins]

    def add_pin(self, body: Dict[str, Any]) -> Dict[str, Any]:
        xyz = body.get("xyz")
        if not isinstance(xyz, list) or len(xyz) != 3:
            raise ValueError("xyz must be a 3-element list [x, y, z]")
        x, y, z = float(xyz[0]), float(xyz[1]), float(xyz[2])
        cat = str(body.get("category", "other")).strip()
        if cat not in PIN_CATEGORIES:
            cat = "other"
        pin = {
            "id": uuid.uuid4().hex[:10],
            "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "track_id": str(body.get("track_id", "")),
            "scroll": str(body.get("scroll", "")),
            "feuille_id": str(body["feuille_id"]) if body.get("feuille_id") else None,
            "xyz": [round(x, 1), round(y, 1), round(z, 1)],
            "category": cat,
            "note": str(body.get("note", ""))[:400],
            "source": str(body.get("source", "3d"))[:24],
        }
        with self._lock:
            self._pins.append(pin)
            self._save_unlocked()
        return dict(pin)

    def delete_pin(self, pin_id: str) -> bool:
        with self._lock:
            before = len(self._pins)
            self._pins = [p for p in self._pins if p.get("id") != pin_id]
            if len(self._pins) < before:
                self._save_unlocked()
                return True
            return False


class _CTChunkCache:
    """Lightweight bounded LRU reader for remote HTTP(S) or local OME-Zarr v2 / NPZ uint8 CT."""

    def __init__(self, source: str, max_chunks: int = 128) -> None:
        self.source = source.rstrip("/")
        self.max_chunks = max(16, int(max_chunks))
        self._lock = threading.Lock()
        self._cache: OrderedDict[Tuple[int, int, int], Optional[np.ndarray]] = OrderedDict()
        self._mode = "http"
        self._origin_zyx = (0, 0, 0)
        self._local_arr: Optional[np.ndarray] = None
        self._codec = None
        self._dtype = np.dtype("uint8")
        self._order = "C"
        self._sep = "."
        self.shape = (0, 0, 0)
        self.chunks = (128, 128, 128)

        p = Path(self.source)
        if p.is_file() and p.suffix == ".npz":
            self._mode = "npz"
            with np.load(p, allow_pickle=False) as d:
                self._local_arr = np.ascontiguousarray(d["ct"], dtype=np.uint8)
                meta = json.loads(str(d["meta_json"])) if "meta_json" in d else {}
            self._origin_zyx = (int(meta.get("z0", 0)), int(meta.get("y0", 0)), int(meta.get("x0", 0)))
            self.shape = tuple(int(v) for v in self._local_arr.shape)
        elif self.source.startswith(("http://", "https://")):
            self._mode = "http"
            zmeta = None
            base = self.source
            for cand in (base, f"{base}/0"):
                try:
                    with urllib.request.urlopen(f"{cand}/.zarray", timeout=10) as r:
                        zmeta = json.loads(r.read().decode("utf-8"))
                        base = cand
                        break
                except Exception:
                    continue
            if zmeta is None:
                raise RuntimeError(f"Could not read .zarray at {self.source}")
            self.source = base
            self.shape = tuple(int(v) for v in zmeta["shape"])
            self.chunks = tuple(int(v) for v in zmeta["chunks"])
            self._dtype = np.dtype(zmeta["dtype"])
            self._order = str(zmeta.get("order", "C"))
            self._sep = str(zmeta.get("dimension_separator", "."))
            if zmeta.get("compressor"):
                import numcodecs
                self._codec = numcodecs.get_codec(zmeta["compressor"])
        elif p.is_dir():
            self._mode = "local_zarr"
            base = p / "0" if (p / "0" / ".zarray").is_file() else p
            zmeta = json.loads((base / ".zarray").read_text(encoding="utf-8"))
            self.source = str(base)
            self.shape = tuple(int(v) for v in zmeta["shape"])
            self.chunks = tuple(int(v) for v in zmeta["chunks"])
            self._dtype = np.dtype(zmeta["dtype"])
            self._order = str(zmeta.get("order", "C"))
            self._sep = str(zmeta.get("dimension_separator", "."))
            if zmeta.get("compressor"):
                import numcodecs
                self._codec = numcodecs.get_codec(zmeta["compressor"])
        else:
            raise FileNotFoundError(f"CT source not found: {self.source}")

    def _get_chunk(self, key: Tuple[int, int, int]) -> Optional[np.ndarray]:
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        cz, cy, cx = key
        dz, dy, dx = self.chunks
        D, H, W = self.shape
        if cz < 0 or cy < 0 or cx < 0 or cz * dz >= D or cy * dy >= H or cx * dx >= W:
            return None
        rel = self._sep.join((str(cz), str(cy), str(cx)))
        raw: Optional[bytes] = None
        if self._mode == "http":
            try:
                with urllib.request.urlopen(f"{self.source}/{rel}", timeout=15) as r:
                    raw = r.read()
            except urllib.error.HTTPError as e:
                if e.code in (403, 404):
                    raw = None
                else:
                    raise
        elif self._mode == "local_zarr":
            fp = Path(self.source) / rel
            raw = fp.read_bytes() if fp.is_file() else None
        arr: Optional[np.ndarray] = None
        if raw is not None:
            if self._codec is not None:
                raw = self._codec.decode(raw)
            arr = np.frombuffer(raw, dtype=self._dtype).reshape(self.chunks, order=self._order).astype(np.uint8, copy=True)
        with self._lock:
            self._cache[key] = arr
            while len(self._cache) > self.max_chunks:
                self._cache.popitem(last=False)
        return arr

    def read_slice_2d(self, plane: str, z: int, y: int, x: int, size: int) -> np.ndarray:
        half = size // 2
        out = np.zeros((size, size), dtype=np.uint8)
        if self._mode == "npz" and self._local_arr is not None:
            oz, oy, ox = self._origin_zyx
            D, H, W = self.shape
            if plane == "xy":
                zl = z - oz
                if 0 <= zl < D:
                    y0, y1 = y - half - oy, y - half + size - oy
                    x0, x1 = x - half - ox, x - half + size - ox
                    sy0, sy1 = max(0, y0), min(H, y1)
                    sx0, sx1 = max(0, x0), min(W, x1)
                    if sy0 < sy1 and sx0 < sx1:
                        out[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = self._local_arr[zl, sy0:sy1, sx0:sx1]
            elif plane == "xz":
                yl = y - oy
                if 0 <= yl < H:
                    z0, z1 = z - half - oz, z - half + size - oz
                    x0, x1 = x - half - ox, x - half + size - ox
                    sz0, sz1 = max(0, z0), min(D, z1)
                    sx0, sx1 = max(0, x0), min(W, x1)
                    if sz0 < sz1 and sx0 < sx1:
                        out[sz0 - z0 : sz1 - z0, sx0 - x0 : sx1 - x0] = self._local_arr[sz0:sz1, yl, sx0:sx1]
            else:  # yz
                xl = x - ox
                if 0 <= xl < W:
                    z0, z1 = z - half - oz, z - half + size - oz
                    y0, y1 = y - half - oy, y - half + size - oy
                    sz0, sz1 = max(0, z0), min(D, z1)
                    sy0, sy1 = max(0, y0), min(H, y1)
                    if sz0 < sz1 and sy0 < sy1:
                        out[sz0 - z0 : sz1 - z0, sy0 - y0 : sy1 - y0] = self._local_arr[sz0:sz1, sy0:sy1, xl]
            return out

        dz, dy, dx = self.chunks
        D, H, W = self.shape
        if plane == "xy":
            if not (0 <= z < D):
                return out
            cz, lz = z // dz, z % dz
            y0, y1 = y - half, y - half + size
            x0, x1 = x - half, x - half + size
            for cy in range(max(0, y0 // dy), min((H - 1) // dy + 1, (y1 - 1) // dy + 1)):
                for cx in range(max(0, x0 // dx), min((W - 1) // dx + 1, (x1 - 1) // dx + 1)):
                    blk = self._get_chunk((cz, cy, cx))
                    if blk is None:
                        continue
                    by0, bx0 = cy * dy, cx * dx
                    ly0, ly1 = max(by0, y0), min(by0 + dy, y1, H)
                    lx0, lx1 = max(bx0, x0), min(bx0 + dx, x1, W)
                    if ly0 < ly1 and lx0 < lx1:
                        out[ly0 - y0 : ly1 - y0, lx0 - x0 : lx1 - x0] = blk[lz, ly0 - by0 : ly1 - by0, lx0 - bx0 : lx1 - bx0]
        elif plane == "xz":
            if not (0 <= y < H):
                return out
            cy, ly = y // dy, y % dy
            z0, z1 = z - half, z - half + size
            x0, x1 = x - half, x - half + size
            for cz in range(max(0, z0 // dz), min((D - 1) // dz + 1, (z1 - 1) // dz + 1)):
                for cx in range(max(0, x0 // dx), min((W - 1) // dx + 1, (x1 - 1) // dx + 1)):
                    blk = self._get_chunk((cz, cy, cx))
                    if blk is None:
                        continue
                    bz0, bx0 = cz * dz, cx * dx
                    lz0, lz1 = max(bz0, z0), min(bz0 + dz, z1, D)
                    lx0, lx1 = max(bx0, x0), min(bx0 + dx, x1, W)
                    if lz0 < lz1 and lx0 < lx1:
                        out[lz0 - z0 : lz1 - z0, lx0 - x0 : lx1 - x0] = blk[lz0 - bz0 : lz1 - bz0, ly, lx0 - bx0 : lx1 - bx0]
        else:  # yz
            if not (0 <= x < W):
                return out
            cx, lx = x // dx, x % dx
            z0, z1 = z - half, z - half + size
            y0, y1 = y - half, y - half + size
            for cz in range(max(0, z0 // dz), min((D - 1) // dz + 1, (z1 - 1) // dz + 1)):
                for cy in range(max(0, y0 // dy), min((H - 1) // dy + 1, (y1 - 1) // dy + 1)):
                    blk = self._get_chunk((cz, cy, cx))
                    if blk is None:
                        continue
                    bz0, by0 = cz * dz, cy * dy
                    lz0, lz1 = max(bz0, z0), min(bz0 + dz, z1, D)
                    ly0, ly1 = max(by0, y0), min(by0 + dy, y1, H)
                    if lz0 < lz1 and ly0 < ly1:
                        out[lz0 - z0 : lz1 - z0, ly0 - y0 : ly1 - y0] = blk[lz0 - bz0 : lz1 - bz0, ly0 - by0 : ly1 - by0, lx]
        return out


class SliceService:
    """Live 3-panel (Raw CT | CT + Band Overlay | atlas-mini-h Band) slice renderer."""

    def __init__(
        self,
        registry: DashboardRegistry,
        default_pred_zarr: Optional[Path] = None,
        default_ct_url: Optional[str] = None,
    ) -> None:
        self.registry = registry
        self.default_pred_zarr = default_pred_zarr
        self.default_ct_url = default_ct_url
        self._lock = threading.Lock()
        self._ct_readers: Dict[str, _CTChunkCache] = {}
        self._band_handles: Dict[str, Tuple[Any, Tuple[int, int, int], Tuple[int, int, int]]] = {}

    def _discover_sources(self, track_id: Optional[str], z: int, y: int, x: int) -> Tuple[Optional[Path], Optional[str]]:
        pred_p: Optional[Path] = None
        ct_src: Optional[str] = None
        st = self.registry.get(track_id) if track_id else None

        if st is not None:
            # Check direct sibling stage1.zarr first (e.g. runs/pherc0211_full/stage1.zarr)
            sib_zarr = st.export_dir.parent / "stage1.zarr"
            if sib_zarr.is_dir() and (sib_zarr / ".zattrs").is_file():
                pred_p = sib_zarr

            for cand_mf in (
                st.export_dir / "export_manifest.json",
                st.export_dir.parent / "extract" / "extract_manifest.json",
                st.export_dir.parent / "stitch" / "feuilles_manifest.json",
            ):
                if not cand_mf.is_file():
                    continue
                try:
                    d = json.loads(cand_mf.read_text(encoding="utf-8"))
                    if pred_p is None and d.get("pred_path"):
                        p = Path(d["pred_path"])
                        if p.exists():
                            pred_p = p
                    if ct_src is None:
                        for k in ("scan_url", "ct_url"):
                            if d.get(k):
                                ct_src = str(d[k])
                                break
                except Exception:
                    pass

        # Fallback: scan runs_dir (top-level and nested run dirs) for any Stage 1 Zarr containing (z, y, x)
        if pred_p is None and self.registry.runs_dir and self.registry.runs_dir.is_dir():
            want_scroll = st.scroll.lower() if st is not None else ""
            cands: List[Tuple[int, int, Path, Optional[str]]] = []
            zattr_paths = list(self.registry.runs_dir.glob("*stage1*.zarr/.zattrs")) + list(
                self.registry.runs_dir.glob("*/*stage1*.zarr/.zattrs")
            )
            seen_z: set[Path] = set()
            for za in sorted(zattr_paths):
                zp = za.parent.resolve()
                if zp in seen_z:
                    continue
                seen_z.add(zp)
                try:
                    attrs = json.loads(za.read_text(encoding="utf-8"))
                    bb = attrs.get("bbox_zyx") or attrs.get("bbox")
                    if bb and len(bb) == 6:
                        if bb[0] <= z < bb[1] and bb[2] <= y < bb[3] and bb[4] <= x < bb[5]:
                            vol = (bb[1] - bb[0]) * (bb[3] - bb[2]) * (bb[5] - bb[4])
                            z_scroll = str(attrs.get("scroll") or za.parent.parent.name + "_" + za.parent.name).lower()
                            scroll_rank = 0 if (want_scroll and want_scroll in z_scroll) else 1
                            cands.append((scroll_rank, -vol, za.parent, attrs.get("scan_url") or attrs.get("ct_url")))
                except Exception:
                    continue
            if cands:
                cands.sort(key=lambda t: (t[0], t[1]))  # match scroll first, then largest covering Zarr
                pred_p = cands[0][2]
                if ct_src is None and cands[0][3]:
                    ct_src = str(cands[0][3])

        if pred_p is None and self.default_pred_zarr and self.default_pred_zarr.exists():
            pred_p = self.default_pred_zarr

        if ct_src is None and pred_p is not None and (pred_p / ".zattrs").is_file():
            try:
                attrs = json.loads((pred_p / ".zattrs").read_text(encoding="utf-8"))
                ct_src = attrs.get("scan_url") or attrs.get("ct_url")
            except Exception:
                pass
        if ct_src is None and self.default_ct_url:
            ct_src = self.default_ct_url
        return pred_p, ct_src

    def _read_band_slice(self, pred_p: Path, plane: str, z: int, y: int, x: int, size: int) -> Optional[np.ndarray]:
        key = str(pred_p.resolve())
        with self._lock:
            entry = self._band_handles.get(key)
        if entry is None:
            if pred_p.is_file() and pred_p.suffix == ".npz":
                with np.load(pred_p, allow_pickle=False) as d:
                    b_arr = np.ascontiguousarray(d["band"], dtype=np.uint8)
                    meta = json.loads(str(d["meta_json"])) if "meta_json" in d else {}
                orig = (int(meta.get("z0", 0)), int(meta.get("y0", 0)), int(meta.get("x0", 0)))
                entry = (b_arr, orig, tuple(int(v) for v in b_arr.shape))
            elif pred_p.is_dir():
                import zarr
                g = zarr.open_group(str(pred_p), mode="r")
                b_arr = g["band"]
                bb = g.attrs.get("bbox_zyx") or g.attrs.get("bbox")
                if "z0" in g.attrs:
                    orig = (int(g.attrs.get("z0", 0)), int(g.attrs.get("y0", 0)), int(g.attrs.get("x0", 0)))
                elif bb and len(bb) == 6:
                    orig = (int(bb[0]), int(bb[2]), int(bb[4]))
                else:
                    orig = (0, 0, 0)
                entry = (b_arr, orig, tuple(int(v) for v in b_arr.shape))
            else:
                return None
            with self._lock:
                self._band_handles[key] = entry

        b_arr, (oz, oy, ox), (D, H, W) = entry
        half = size // 2
        out = np.zeros((size, size), dtype=np.uint8)
        if plane == "xy":
            zl = z - oz
            if 0 <= zl < D:
                y0, y1 = y - half - oy, y - half + size - oy
                x0, x1 = x - half - ox, x - half + size - ox
                sy0, sy1 = max(0, y0), min(H, y1)
                sx0, sx1 = max(0, x0), min(W, x1)
                if sy0 < sy1 and sx0 < sx1:
                    out[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = np.asarray(b_arr[zl, sy0:sy1, sx0:sx1], dtype=np.uint8)
        elif plane == "xz":
            yl = y - oy
            if 0 <= yl < H:
                z0, z1 = z - half - oz, z - half + size - oz
                x0, x1 = x - half - ox, x - half + size - ox
                sz0, sz1 = max(0, z0), min(D, z1)
                sx0, sx1 = max(0, x0), min(W, x1)
                if sz0 < sz1 and sx0 < sx1:
                    out[sz0 - z0 : sz1 - z0, sx0 - x0 : sx1 - x0] = np.asarray(b_arr[sz0:sz1, yl, sx0:sx1], dtype=np.uint8)
        else:  # yz
            xl = x - ox
            if 0 <= xl < W:
                z0, z1 = z - half - oz, z - half + size - oz
                y0, y1 = y - half - oy, y - half + size - oy
                sz0, sz1 = max(0, z0), min(D, z1)
                sy0, sy1 = max(0, y0), min(H, y1)
                if sz0 < sz1 and sy0 < sy1:
                    out[sz0 - z0 : sz1 - z0, sy0 - y0 : sy1 - y0] = np.asarray(b_arr[sz0:sz1, sy0:sy1, xl], dtype=np.uint8)
        return out

    def render_triptych_png(
        self,
        track_id: Optional[str],
        z: int,
        y: int,
        x: int,
        plane: str = "xy",
        size: int = 512,
    ) -> Tuple[bytes, Dict[str, str]]:
        plane = plane.lower() if plane.lower() in ("xy", "xz", "yz") else "xy"
        size = max(64, min(1024, int(size)))
        pred_p, ct_src = self._discover_sources(track_id, z, y, x)

        ct_slice: Optional[np.ndarray] = None
        band_slice: Optional[np.ndarray] = None
        if ct_src:
            try:
                with self._lock:
                    cr = self._ct_readers.get(ct_src)
                if cr is None:
                    cr = _CTChunkCache(ct_src)
                    with self._lock:
                        self._ct_readers[ct_src] = cr
                ct_slice = cr.read_slice_2d(plane, z, y, x, size)
            except Exception:
                ct_slice = None
        if pred_p is not None:
            try:
                band_slice = self._read_band_slice(pred_p, plane, z, y, x, size)
            except Exception:
                band_slice = None

        has_ct = ct_slice is not None
        has_band = band_slice is not None
        ct_u8 = ct_slice if has_ct else np.zeros((size, size), dtype=np.uint8)
        bd_u8 = band_slice if has_band else np.zeros((size, size), dtype=np.uint8)

        # Panel 1: Raw CT (contrast-stretched slightly if non-empty for visibility)
        p1 = np.stack([ct_u8, ct_u8, ct_u8], axis=-1)
        # Panel 2: CT + Red atlas-mini-h band overlay
        alpha = np.clip(bd_u8.astype(np.float32) / 255.0, 0.0, 1.0) * 0.72
        p2 = p1.astype(np.float32)
        p2[..., 0] = p2[..., 0] * (1.0 - alpha) + 255.0 * alpha
        p2[..., 1] = p2[..., 1] * (1.0 - alpha) + 42.0 * alpha
        p2[..., 2] = p2[..., 2] * (1.0 - alpha) + 32.0 * alpha
        p2_u8 = np.clip(np.rint(p2), 0, 255).astype(np.uint8)
        # Panel 3: Band probability heatmap (cyan-white)
        p3_u8 = np.stack([bd_u8, np.clip(bd_u8.astype(np.int32) * 215 // 255, 0, 255).astype(np.uint8), np.clip(bd_u8.astype(np.int32) * 140 // 255, 0, 255).astype(np.uint8)], axis=-1)

        pad = 4
        hdr = 22
        total_w = size * 3 + pad * 2
        total_h = size + hdr
        canvas = np.full((total_h, total_w, 3), 14, dtype=np.uint8)
        canvas[hdr:, 0:size] = p1
        canvas[hdr:, size + pad : size * 2 + pad] = p2_u8
        canvas[hdr:, size * 2 + pad * 2 :] = p3_u8

        img = Image.fromarray(canvas)
        draw = ImageDraw.Draw(img)
        band_lbl = "Stage 1 Band"
        if pred_p is not None and (pred_p / ".zattrs").is_file():
            try:
                _ma = json.loads((pred_p / ".zattrs").read_text(encoding="utf-8"))
                _mr = str(_ma.get("model_repo") or _ma.get("model_type") or "").strip()
                if _mr:
                    band_lbl = f"{_mr.split('/')[-1]} Band"
            except Exception:
                pass
        labels = [
            f"Raw CT L0 ({plane.upper()})",
            f"CT + {band_lbl} @ Z={z} Y={y} X={x}",
            f"Band Prob ({'OK' if has_band else 'N/A'})",
        ]
        for pi, lbl in enumerate(labels):
            ox = pi * (size + pad)
            draw.text((ox + 6, 5), lbl, fill=(210, 224, 245))
            # Crisp crosshair at exact center pixel (with center gap so voxel itself is unobstructed)
            cx_p = ox + size // 2
            cy_p = hdr + size // 2
            draw.line([(cx_p - 14, cy_p), (cx_p - 4, cy_p)], fill=(56, 189, 248), width=1)
            draw.line([(cx_p + 4, cy_p), (cx_p + 14, cy_p)], fill=(56, 189, 248), width=1)
            draw.line([(cx_p, cy_p - 14), (cx_p, cy_p - 4)], fill=(56, 189, 248), width=1)
            draw.line([(cx_p, cy_p + 4), (cx_p, cy_p + 14)], fill=(56, 189, 248), width=1)

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        headers = {
            "X-Slice-Has-CT": "1" if has_ct else "0",
            "X-Slice-Has-Band": "1" if has_band else "0",
            "X-Slice-Plane": plane,
            "X-Slice-Center": f"{x},{y},{z}",
        }
        return buf.getvalue(), headers


def make_handler(
    registry: DashboardRegistry,
    static_dir: Path,
    ref_dir: Optional[Path] = None,
    pin_store: Optional[PinStore] = None,
    slice_service: Optional[SliceService] = None,
):
    class DashboardHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args) -> None:
            # Quiet high-frequency polling logs; print errors
            if args and str(args[1]).startswith(("4", "5")):
                super().log_message(fmt, *args)

        def _send_bytes(
            self,
            data: bytes,
            content_type: str,
            status: int = 200,
            cache: str = "no-cache",
            extra_headers: Optional[Dict[str, str]] = None,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", cache)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def do_OPTIONS(self) -> None:
            self._send_bytes(b"", "text/plain", status=204)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = unquote(parsed.path)
            if path == "/api/pins":
                if pin_store is None:
                    self._send_json({"error": "pin store unavailable"}, status=503)
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    raw = self.rfile.read(min(length, 65536))
                    body = json.loads(raw.decode("utf-8"))
                    pin = pin_store.add_pin(body)
                    self._send_json({"pin": pin}, status=201)
                except Exception as e:
                    self._send_json({"error": str(e)}, status=400)
                return
            self._send_json({"error": f"not found: {path}"}, status=404)

        def do_DELETE(self) -> None:
            parsed = urlparse(self.path)
            path = unquote(parsed.path)
            if path.startswith("/api/pins/"):
                if pin_store is None:
                    self._send_json({"error": "pin store unavailable"}, status=503)
                    return
                pid = path[len("/api/pins/"):].strip("/")
                if pin_store.delete_pin(pid):
                    self._send_json({"deleted": pid}, status=200)
                else:
                    self._send_json({"error": f"pin not found: {pid}"}, status=404)
                return
            self._send_json({"error": f"not found: {path}"}, status=404)

        def _send_json(self, obj: Any, status: int = 200) -> None:
            body = json.dumps(obj, separators=(",", ":")).encode("utf-8")
            self._send_bytes(body, "application/json; charset=utf-8", status=status)

        def _send_file(self, path: Path, content_type: str, cache: str = "no-cache") -> None:
            if not path.is_file():
                self._send_json({"error": "not found"}, status=404)
                return
            self._send_bytes(path.read_bytes(), content_type, status=200, cache=cache)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = unquote(parsed.path)

            if path in ("/", "/index.html"):
                self._send_file(static_dir / "index.html", "text/html; charset=utf-8")
                return

            if path == "/api/health":
                tracks = registry.list_tracks()
                self._send_json({"status": "ok", "n_tracks": len(tracks), "tracks": [t["id"] for t in tracks]})
                return

            if path == "/api/tracks":
                self._send_json({"tracks": registry.list_tracks()})
                return

            if path == "/api/ablation":
                self._send_json(registry.get_ablation_payload())
                return

            if path == "/api/pins":
                qs = parse_qs(parsed.query)
                tid = qs.get("track", [None])[0]
                pins = pin_store.list_pins(track_id=tid) if pin_store is not None else []
                self._send_json({"pins": pins, "categories": list(PIN_CATEGORIES)})
                return

            if path == "/api/slice":
                if slice_service is None:
                    self._send_json({"error": "slice service unavailable"}, status=503)
                    return
                qs = parse_qs(parsed.query)
                try:
                    tid = qs.get("track", [None])[0]
                    z = int(round(float(qs.get("z", ["0"])[0])))
                    y = int(round(float(qs.get("y", ["0"])[0])))
                    x = int(round(float(qs.get("x", ["0"])[0])))
                    plane = qs.get("plane", ["xy"])[0]
                    size = int(qs.get("size", ["512"])[0])
                    png_bytes, hdrs = slice_service.render_triptych_png(tid, z, y, x, plane=plane, size=size)
                    self._send_bytes(png_bytes, "image/png", status=200, cache="no-cache", extra_headers=hdrs)
                except Exception as e:
                    self._send_json({"error": str(e)}, status=400)
                return

            if path == "/api/reference":
                frames = []
                for f in QUAL_REFERENCE_META["frames"]:
                    avail = ref_dir is not None and (ref_dir / f["file"]).is_file()
                    frames.append({**f, "available": avail, "url": f"/api/reference/{f['file']}"})
                self._send_json({**QUAL_REFERENCE_META, "frames": frames})
                return

            if path.startswith("/api/reference/"):
                fname = path[len("/api/reference/"):]
                if fname not in ALLOWED_REFERENCE_FILES or ref_dir is None:
                    self._send_json({"error": "reference image not found"}, status=404)
                    return
                self._send_file(ref_dir / fname, "image/png", cache="public, max-age=3600")
                return

            parts = [p for p in path.split("/") if p]
            # /api/track/<track>/...
            if len(parts) >= 4 and parts[0] == "api" and parts[1] == "track":
                tid = parts[2]
                st = registry.get(tid)
                if st is None:
                    self._send_json({"error": f"unknown track: {tid}"}, status=404)
                    return

                sub = parts[3]
                if sub == "manifest" and len(parts) == 4:
                    self._send_json(st.get_manifest_payload())
                    return
                if sub == "cube_coverage.json" and len(parts) == 4:
                    self._send_json(st.get_cube_coverage())
                    return
                if sub == "overview_mesh.bin" and len(parts) == 4:
                    data = st.build_overview_mesh_bin()
                    self._send_bytes(data, "application/octet-stream")
                    return
                if sub == "overview_studio.bin" and len(parts) == 4:
                    data = st.build_overview_studio_bin()
                    self._send_bytes(data, "application/octet-stream")
                    return
                if sub == "feuille" and len(parts) == 6:
                    fid, asset = parts[4], parts[5]
                    if asset == "mesh.bin":
                        data = st.build_feuille_mesh_bin(fid)
                        if data is None:
                            self._send_json({"error": f"feuille not found: {fid}"}, status=404)
                            return
                        self._send_bytes(data, "application/octet-stream")
                        return
                    if asset == "thumb_overlay.png":
                        qs = parse_qs(parsed.query)
                        sz = int(qs.get("size", ["360"])[0])
                        thr = float(qs.get("thresh", ["0.28"])[0])
                        png_b = st.render_thumb_overlay_png(fid, max_size=sz, thresh=thr)
                        if png_b is None:
                            self._send_json({"error": f"thumbnail not available for {fid}"}, status=404)
                            return
                        self._send_bytes(png_b, "image/png", status=200, cache="no-cache")
                        return
                    if asset in ("ct.png", "studio.png", "unwrap.png", "unwrap_seams.png"):
                        img_p = st.resolve_image_path(fid, asset)
                        if img_p is None:
                            self._send_json({"error": f"{asset} not available for {fid}"}, status=404)
                            return
                        self._send_file(img_p, "image/png", cache="no-cache")
                        return

            self._send_json({"error": f"not found: {path}"}, status=404)

    return DashboardHandler


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs-dir", type=Path, default=Path("/home/ubuntu/qual-reverse-eng/runs"))
    p.add_argument(
        "--ref-dir",
        type=Path,
        default=Path("/home/ubuntu/qual-reverse-eng/reference_demo"),
        help="Directory holding Qual demo reference PNGs (frame_068/066/061/015.png)",
    )
    p.add_argument(
        "--pins-file",
        type=Path,
        default=None,
        help="JSON file persisting weakness triage pins (default: <runs-dir>/dashboard_pins.json)",
    )
    p.add_argument("--pred-zarr", type=Path, default=None, help="Fallback Stage 1 Zarr for /api/slice")
    p.add_argument("--ct-url", type=str, default=None, help="Fallback CT L0 OME-Zarr URL/path for /api/slice")
    p.add_argument(
        "--track",
        action="append",
        default=[],
        help="Explicit track mapping `id=Label=/path/to/export` (or `id=/path/to/export`); repeatable",
    )
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8910)
    p.add_argument("--target-overview-verts", type=int, default=1_250_000)
    p.add_argument("--prewarm", action="store_true", help="Pre-build overview cache for discovered tracks on startup")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    explicit: List[Tuple[str, str, Path]] = []
    for spec in args.track:
        segs = spec.split("=")
        if len(segs) == 2:
            explicit.append((segs[0], segs[0], Path(segs[1])))
        elif len(segs) >= 3:
            explicit.append((segs[0], segs[1], Path("=".join(segs[2:]))))
        else:
            raise ValueError(f"Invalid --track spec: {spec!r}")

    static_dir = Path(__file__).resolve().parent / "static"
    registry = DashboardRegistry(
        runs_dir=args.runs_dir if args.runs_dir and args.runs_dir.exists() else None,
        explicit_tracks=explicit,
        target_overview_verts=args.target_overview_verts,
    )
    tracks = registry.list_tracks()
    print(f"[dashboard] Discovered {len(tracks)} track(s): {[t['id'] for t in tracks]}", flush=True)
    if args.prewarm:
        for t in tracks:
            st = registry.get(t["id"])
            if st is not None:
                st._build_or_load_overview_geom()

    ref_dir: Optional[Path] = args.ref_dir
    if ref_dir is None or not ref_dir.is_dir():
        local_fb = Path(__file__).resolve().parent.parent.parent / "evidence" / "discord" / "frames"
        if local_fb.is_dir():
            ref_dir = local_fb

    pins_file = args.pins_file or ((args.runs_dir / "dashboard_pins.json") if args.runs_dir else Path("dashboard_pins.json"))
    pin_store = PinStore(pins_file)
    slice_service = SliceService(registry, default_pred_zarr=args.pred_zarr, default_ct_url=args.ct_url)

    server = ThreadingHTTPServer(
        (args.host, args.port),
        make_handler(registry, static_dir, ref_dir=ref_dir, pin_store=pin_store, slice_service=slice_service),
    )
    print(f"[dashboard] Listening on http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
