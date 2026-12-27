#!/usr/bin/env python3
"""Ultra-Fast 2D Ink Gallery Server (:8911) — Zero 3D Mesh Overhead.

Strictly 2D unwrapped CT + Studio Ink gallery designed for instantaneous browsing
across thousands of sheets:
  - Zero 3D mesh / tifxyz / overview_mesh.bin loading (<0.1s startup, <5ms JSON).
  - Pre-baked WebP preview thumbnails (`<export_dir>/studio/thumbs/<fid>_{overlay,ct,ink}.webp`)
    with instant on-demand fallback + HTTP ETag / Cache-Control caching.
  - Full-resolution CT + Studio Ink endpoints for instant lightbox inspection &
    60fps client-side opacity/threshold/mode switching.
  - Live auto-discovery & hot-reload of tracks under `--runs-dir` (so `pherc1545_v2`
    lights up automatically the moment it lands on disk!).
  - Atomic JSON persistence for quick Star/Flag triage (`gallery_stars.json`).

Example:
  python fast_gallery_server.py --host 127.0.0.1 --port 8911 \
    --runs-dir /home/ubuntu/qual-reverse-eng/runs \
    --stars-file /home/ubuntu/qual-reverse-eng/runs/gallery_stars.json
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import re
import threading
import time
from collections import OrderedDict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, unquote, urlparse

try:
    from .prebake_gallery_thumbs import (
        DEFAULT_MAX_SIZE,
        DEFAULT_OPACITY,
        DEFAULT_THRESH,
        THUMB_EXT,
        THUMB_MIME,
        THUMB_VERSION,
        THUMB_VERSION_FILE,
        ensure_thumbs_version,
        read_thumbs_version,
        render_full_image_bytes,
        render_sheet_thumbs,
    )
except ImportError:
    from prebake_gallery_thumbs import (  # type: ignore
        DEFAULT_MAX_SIZE,
        DEFAULT_OPACITY,
        DEFAULT_THRESH,
        THUMB_EXT,
        THUMB_MIME,
        THUMB_VERSION,
        THUMB_VERSION_FILE,
        ensure_thumbs_version,
        read_thumbs_version,
        render_full_image_bytes,
        render_sheet_thumbs,
    )

DEFAULT_TRACK_SPECS: List[Tuple[str, str, str]] = [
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

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _is_safe_id(s: str) -> bool:
    return bool(s) and ".." not in s and bool(_SAFE_ID_RE.match(s))


def _normalize_scroll_name(raw: str) -> str:
    s = raw.strip()
    m = re.search(r"pherc([0-9]+[a-z]?)", s, re.IGNORECASE)
    if m:
        return "PHerc" + m.group(1).upper()
    m2 = re.search(r"scroll([0-9]+[a-z]?)", s, re.IGNORECASE)
    if m2:
        return "Scroll" + m2.group(1).upper()
    return s or "Scroll"


def _infer_scroll_name(export_dir: Path, manifest: Dict[str, Any], label: str) -> str:
    for key in ("scroll", "scroll_id", "volume_name"):
        val = manifest.get(key)
        if isinstance(val, str) and val.strip():
            return _normalize_scroll_name(val)
    haystack = f"{export_dir} {label}"
    m = re.search(r"(pherc[0-9]+[a-z]?)", haystack, re.IGNORECASE)
    if m:
        return _normalize_scroll_name(m.group(1))
    m2 = re.search(r"(scroll[0-9]+[a-z]?)", haystack, re.IGNORECASE)
    if m2:
        return _normalize_scroll_name(m2.group(1))
    return "Scroll"


def _get_fit_timestamp(export_dir: Path) -> Tuple[float, str]:
    """Return `(epoch_seconds, 'YYYY-MM-DD HH:MM')` UTC for the date of fit."""
    candidates = [
        export_dir / "export_manifest.json",
        export_dir / "verify_tifxyz.json",
        export_dir / "studio" / "studio_index.json",
        export_dir,
    ]
    ts = 0.0
    for p in candidates:
        try:
            if p.exists():
                ts = float(p.stat().st_mtime)
                break
        except OSError:
            continue
    if ts <= 0.0:
        return 0.0, ""
    dt = datetime.datetime.fromtimestamp(ts, tz=datetime.timezone.utc)
    return ts, dt.strftime("%Y-%m-%d %H:%M")


class StarStore:
    """Thread-safe atomic JSON store for fast sheet Star/Flag triage."""

    def __init__(self, stars_file: Path) -> None:
        self.stars_file = stars_file.resolve()
        self._lock = threading.Lock()
        self._stars: Dict[str, Dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if not self.stars_file.is_file():
            self._stars = {}
            return
        try:
            raw = json.loads(self.stars_file.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("stars"), dict):
                self._stars = raw["stars"]
            elif isinstance(raw, dict):
                self._stars = raw
        except Exception:
            self._stars = {}

    def _save_locked(self) -> None:
        self.stars_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.stars_file.with_name(f".{self.stars_file.name}.{os.getpid()}.tmp")
        payload = {
            "schema_version": 1,
            "updated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "stars": self._stars,
        }
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, self.stars_file)

    def all_stars(self) -> Dict[str, Dict[str, Any]]:
        with self._lock:
            return dict(self._stars)

    def is_starred(self, track_id: str, fid: str) -> bool:
        with self._lock:
            return f"{track_id}:{fid}" in self._stars

    def toggle(self, track_id: str, fid: str, note: str = "") -> Tuple[bool, Dict[str, Dict[str, Any]]]:
        key = f"{track_id}:{fid}"
        with self._lock:
            if key in self._stars:
                del self._stars[key]
                starred = False
            else:
                self._stars[key] = {
                    "track": track_id,
                    "feuille": fid,
                    "note": note,
                    "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                }
                starred = True
            self._save_locked()
            return starred, dict(self._stars)


class GalleryTrack:
    """Lightweight 2D-only track metadata + fast thumbnail & full-res image cache."""

    def __init__(self, track_id: str, label: str, export_dir: Path) -> None:
        self.track_id = track_id
        self.label = label
        self.export_dir = export_dir.resolve()
        self.studio_dir = self.export_dir / "studio"
        self.thumbs_dir = self.studio_dir / "thumbs"
        self.models_dir = self.studio_dir / "models"

        self._lock = threading.Lock()
        self._manifest_mtime: float = -1.0
        self._studio_mtime: float = -1.0
        self._thumbs_mtime: float = -1.0
        self._models_mtime: float = -1.0
        self._thumbs_ver: str = ""
        self._thumbs_ver_mtime_ns: int = 0
        self._manifest: Dict[str, Any] = {}
        self._feuilles_by_name: Dict[str, Dict[str, Any]] = {}
        self._studio_index: Dict[str, Any] = {"n_scored": 0, "feuilles": {}}
        self._models_index: Dict[str, Any] = {"models": [], "feuilles": {}}
        self._sheets_cache: Optional[List[Dict[str, Any]]] = None
        self._sheets_cache_key: Tuple[float, float, float, float, str, int] = (-1.0, -1.0, -1.0, -1.0, "", 0)
        self._full_cache: OrderedDict[Tuple[str, str, str, str, int, int, float], Tuple[bytes, str]] = OrderedDict()
        self._bake_locks: Dict[str, threading.Lock] = {}

    def _reload_if_needed(self) -> None:
        mf_p = self.export_dir / "export_manifest.json"
        st_p = self.studio_dir / "studio_index.json"
        md_p = self.models_dir / "models_index.json"
        mf_mt = mf_p.stat().st_mtime if mf_p.is_file() else -1.0
        st_main_mt = st_p.stat().st_mtime if st_p.is_file() else -1.0
        shard_files: List[Path] = []
        shard_max_mt = -1.0
        if self.studio_dir.is_dir():
            try:
                shard_files = sorted(self.studio_dir.glob("studio_index_shard*.json"))
                for sf in shard_files:
                    try:
                        smt = sf.stat().st_mtime
                        if smt > shard_max_mt:
                            shard_max_mt = smt
                    except OSError:
                        pass
            except OSError:
                shard_files = []
        st_mt = max(st_main_mt, shard_max_mt)
        th_mt = self.thumbs_dir.stat().st_mtime if self.thumbs_dir.is_dir() else -1.0
        md_mt = md_p.stat().st_mtime if md_p.is_file() else (self.models_dir.stat().st_mtime if self.models_dir.is_dir() else -1.0)
        th_ver, th_ver_ns = read_thumbs_version(self.thumbs_dir)

        with self._lock:
            if th_mt != self._thumbs_mtime or th_ver != self._thumbs_ver or th_ver_ns != self._thumbs_ver_mtime_ns:
                self._thumbs_mtime = th_mt
                self._thumbs_ver = th_ver
                self._thumbs_ver_mtime_ns = th_ver_ns
                self._sheets_cache = None
            if md_mt != self._models_mtime:
                if md_p.is_file():
                    try:
                        data = json.loads(md_p.read_text(encoding="utf-8"))
                        self._models_index = data if isinstance(data, dict) else {"models": [], "feuilles": {}}
                    except Exception:
                        self._models_index = {"models": [], "feuilles": {}}
                else:
                    self._models_index = {"models": [], "feuilles": {}}
                self._models_mtime = md_mt
                self._sheets_cache = None
            if mf_mt != self._manifest_mtime:
                if mf_p.is_file():
                    try:
                        data = json.loads(mf_p.read_text(encoding="utf-8"))
                        self._manifest = data if isinstance(data, dict) else {}
                        flist = self._manifest.get("feuilles", [])
                        self._feuilles_by_name = {
                            str(r["name"]): r for r in flist if isinstance(r, dict) and "name" in r
                        }
                    except Exception:
                        pass
                else:
                    self._manifest = {}
                    self._feuilles_by_name = {}
                self._manifest_mtime = mf_mt
                self._sheets_cache = None

            if st_mt != self._studio_mtime:
                merged: Dict[str, Any] = {"n_scored": 0, "feuilles": {}}
                if st_p.is_file():
                    try:
                        data = json.loads(st_p.read_text(encoding="utf-8"))
                        if isinstance(data, dict):
                            merged = dict(data)
                            merged["feuilles"] = dict(data.get("feuilles") or {})
                    except Exception:
                        pass
                # Live streaming view during active sharded Studio Ink runs:
                # if studio_index.json is absent or older than any shard index, merge live shards!
                if shard_files and (not st_p.is_file() or shard_max_mt > st_main_mt):
                    fmap = merged.setdefault("feuilles", {})
                    for sf in shard_files:
                        try:
                            sdata = json.loads(sf.read_text(encoding="utf-8"))
                            if isinstance(sdata, dict):
                                if not merged.get("voxel_um") and sdata.get("voxel_um"):
                                    merged["voxel_um"] = sdata["voxel_um"]
                                if sdata.get("updated_utc"):
                                    merged["updated_utc"] = sdata["updated_utc"]
                                sfmap = sdata.get("feuilles")
                                if isinstance(sfmap, dict):
                                    fmap.update(sfmap)
                        except Exception:
                            pass
                    merged["n_scored"] = len(fmap)
                self._studio_index = merged
                self._studio_mtime = st_mt
                self._sheets_cache = None

    def _build_sheets_unlocked(self) -> List[Dict[str, Any]]:
        s_map = self._studio_index.get("feuilles", {})
        if not isinstance(s_map, dict):
            s_map = {}

        # Merge Studio-scored sheets + any manifest sheets (scored first)
        all_names = list(s_map.keys())
        seen = set(all_names)
        for name in self._feuilles_by_name.keys():
            if name not in seen:
                all_names.append(name)
                seen.add(name)

        thumbs_existing = set()
        if self.thumbs_dir.is_dir() and self._thumbs_ver == THUMB_VERSION and self._thumbs_ver_mtime_ns > 0:
            suffix = f"_overlay.{THUMB_EXT}"
            suf_len = len(suffix)
            ver_ns = self._thumbs_ver_mtime_ns
            try:
                with os.scandir(self.thumbs_dir) as it:
                    for entry in it:
                        fn = entry.name
                        if fn.endswith(suffix):
                            try:
                                if int(entry.stat().st_mtime_ns) >= ver_ns:
                                    thumbs_existing.add(fn[:-suf_len])
                            except OSError:
                                pass
            except OSError:
                pass

        models_feuilles = self._models_index.get("feuilles", {})
        if not isinstance(models_feuilles, dict):
            models_feuilles = {}
        raw_models_meta = self._models_index.get("models", [])
        model_label_map: Dict[str, str] = {}
        model_meta_map: Dict[str, Dict[str, Any]] = {}
        model_order: List[str] = []
        if isinstance(raw_models_meta, list):
            for entry in raw_models_meta:
                if isinstance(entry, dict) and isinstance(entry.get("id"), str):
                    mid = entry["id"].strip()
                    if _is_safe_id(mid):
                        model_order.append(mid)
                        model_label_map[mid] = str(entry.get("label") or mid)
                        model_meta_map[mid] = entry

        rows: List[Dict[str, Any]] = []
        for name in all_names:
            mrec = self._feuilles_by_name.get(name, {})
            srec = s_map.get(name)
            has_studio = isinstance(srec, dict)

            area_mm2 = float(mrec.get("area_mm2") or 0.0)
            if area_mm2 <= 0.0 and mrec.get("area_cm2"):
                area_mm2 = float(mrec["area_cm2"]) * 100.0
            area_cm2 = round(area_mm2 / 100.0, 3)

            bbox = mrec.get("bbox_zyx") or mrec.get("z_range")
            z_min = z_max = None
            if isinstance(mrec.get("z_min"), (int, float)) and isinstance(mrec.get("z_max"), (int, float)):
                z_min, z_max = int(mrec["z_min"]), int(mrec["z_max"])
            elif isinstance(bbox, list) and len(bbox) >= 2:
                if len(bbox) == 6:
                    z_min, z_max = int(bbox[0]), int(bbox[1])
                elif len(bbox) == 2 and isinstance(bbox[0], (int, float)):
                    z_min, z_max = int(bbox[0]), int(bbox[1])
                elif len(bbox) == 2 and isinstance(bbox[0], list) and len(bbox[0]) >= 1:
                    z_min, z_max = int(bbox[0][0]), int(bbox[1][0])

            ink_05 = float(srec.get("ink_area_mm2_gt05") or 0.0) if has_studio else 0.0
            ink_03 = float(srec.get("ink_area_mm2_gt03") or 0.0) if has_studio else 0.0
            p99 = float(srec.get("p99_prob") or 0.0) if has_studio else 0.0
            p95 = float(srec.get("p95_prob") or 0.0) if has_studio else 0.0
            max_p = float(srec.get("max_prob") or 0.0) if has_studio else 0.0
            best_sign = int(srec.get("best_sign") or 0) if has_studio else 0
            png_hw = srec.get("png_shape_hw") if has_studio else None

            raw_clarity = srec.get("text_clarity_score") if has_studio else None
            has_clarity = isinstance(raw_clarity, (int, float))
            clarity_score = round(float(raw_clarity), 2) if has_clarity else None

            def _opt_sub(k: str) -> Optional[float]:
                if not has_studio:
                    return None
                v = srec.get(k)
                return round(float(v), 3) if isinstance(v, (int, float)) else None

            if area_mm2 > 0.0 and has_studio:
                ink_pct = round(min(100.0, 100.0 * ink_05 / area_mm2), 2)
            elif has_studio and isinstance(srec.get("mean_prob"), (int, float)):
                ink_pct = round(100.0 * float(srec["mean_prob"]), 2)
            else:
                ink_pct = 0.0

            extra_models: List[Dict[str, Any]] = []
            fm_rec = models_feuilles.get(name)
            if isinstance(fm_rec, dict) and self.models_dir.is_dir():
                ordered_mids = [m for m in model_order if m in fm_rec] + [
                    m for m in fm_rec.keys() if m not in model_order and _is_safe_id(str(m))
                ]
                for mid in ordered_mids:
                    info = fm_rec.get(mid)
                    if not isinstance(info, dict):
                        continue
                    png_name = str(info.get("png") or f"{name}_{mid}.png")
                    if not _is_safe_id(png_name) or not (self.models_dir / png_name).is_file():
                        continue
                    mmeta = model_meta_map.get(mid, {})
                    is_studio_family = mid.lower() in ("studio", "softloss", "studiosoft", "expanded9") or mid.lower().startswith("studio")
                    default_style = "turbo" if is_studio_family else "reader_bw"
                    style = str(info.get("style") or mmeta.get("style") or default_style)
                    low_pct = info.get("low_pct", mmeta.get("low_pct", 64.0 if style == "reader_bw" else None))
                    high_pct = info.get("high_pct", mmeta.get("high_pct", 99.0 if style == "reader_bw" else None))
                    gamma = info.get("gamma", mmeta.get("gamma", 1.05 if style == "reader_bw" else None))
                    extra_models.append(
                        {
                            "id": mid,
                            "label": str(info.get("label") or model_label_map.get(mid) or mid),
                            "style": style,
                            "low_pct": float(low_pct) if isinstance(low_pct, (int, float)) else None,
                            "high_pct": float(high_pct) if isinstance(high_pct, (int, float)) else None,
                            "gamma": float(gamma) if isinstance(gamma, (int, float)) else None,
                            "ink_mm2_gt05": round(float(info["ink_mm2_gt05"]), 2)
                            if isinstance(info.get("ink_mm2_gt05"), (int, float))
                            else None,
                            "ink_mm2_gt03": round(float(info["ink_mm2_gt03"]), 2)
                            if isinstance(info.get("ink_mm2_gt03"), (int, float))
                            else None,
                            "p99": round(float(info["p99"]), 3)
                            if isinstance(info.get("p99"), (int, float))
                            else None,
                            "text_clarity_score": round(float(info["text_clarity_score"]), 2)
                            if isinstance(info.get("text_clarity_score"), (int, float))
                            else None,
                        }
                    )

            rows.append(
                {
                    "name": name,
                    "has_studio": has_studio,
                    "has_thumb": name in thumbs_existing,
                    "has_text_clarity": has_clarity,
                    "text_clarity_score": clarity_score,
                    "stroke_crispness": _opt_sub("stroke_crispness"),
                    "valley_dryness": _opt_sub("valley_dryness"),
                    "letter_cc_score": _opt_sub("letter_cc_score"),
                    "row_regularity": _opt_sub("row_regularity"),
                    "edge_contrast": _opt_sub("edge_contrast"),
                    "text_clarity_version": srec.get("text_clarity_version") if has_studio else None,
                    "area_mm2": round(area_mm2, 2),
                    "area_cm2": area_cm2,
                    "n_cubes": int(mrec.get("n_cubes") or mrec.get("n_frags") or 0),
                    "z_min": z_min,
                    "z_max": z_max,
                    "ink_mm2_gt05": round(ink_05, 3),
                    "ink_mm2_gt03": round(ink_03, 3),
                    "ink_pct": ink_pct,
                    "p99": round(p99, 4),
                    "p95": round(p95, 4),
                    "max_prob": round(max_p, 4),
                    "best_sign": best_sign,
                    "png_hw": png_hw,
                    "extra_models": extra_models,
                }
            )
        return rows

    def get_sheets(self) -> List[Dict[str, Any]]:
        self._reload_if_needed()
        with self._lock:
            key = (
                self._manifest_mtime,
                self._studio_mtime,
                self._thumbs_mtime,
                self._models_mtime,
                self._thumbs_ver,
                self._thumbs_ver_mtime_ns,
            )
            if self._sheets_cache is None or self._sheets_cache_key != key:
                self._sheets_cache = self._build_sheets_unlocked()
                self._sheets_cache_key = key
            return self._sheets_cache

    def summary(self) -> Dict[str, Any]:
        sheets = self.get_sheets()
        scored = [s for s in sheets if s["has_studio"]]
        clarity_vals = [float(s["text_clarity_score"]) for s in scored if s.get("has_text_clarity") and s.get("text_clarity_score") is not None]
        n_thumbs = sum(1 for s in scored if s["has_thumb"])
        total_ink_05 = round(sum(s["ink_mm2_gt05"] for s in scored), 2)
        total_area_cm2 = round(sum(s["area_cm2"] for s in sheets), 2)
        scroll = _infer_scroll_name(self.export_dir, self._manifest, self.label)
        fit_ts, fit_date = _get_fit_timestamp(self.export_dir)
        return {
            "id": self.track_id,
            "label": self.label,
            "scroll": scroll,
            "fit_ts": round(fit_ts, 3),
            "fit_date": fit_date,
            "thumb_version": THUMB_VERSION,
            "export_dir": str(self.export_dir),
            "n_feuilles": len(sheets),
            "n_studio_scored": len(scored),
            "n_clarity_scored": len(clarity_vals),
            "top_text_clarity": round(max(clarity_vals), 2) if clarity_vals else None,
            "n_thumbs_ready": n_thumbs,
            "total_ink_mm2_gt05": total_ink_05,
            "total_area_cm2": total_area_cm2,
            "voxel_um": float(self._studio_index.get("voxel_um") or self._manifest.get("voxel_um") or 9.362),
            "updated_utc": self._studio_index.get("updated_utc") or "",
        }

    def resolve_source_pngs(self, fid: str) -> Tuple[Optional[Path], Optional[Path]]:
        if not _is_safe_id(fid):
            return None, None
        self._reload_if_needed()
        srec = self._studio_index.get("feuilles", {}).get(fid, {})
        ct_name = srec.get("ct_png") if isinstance(srec, dict) else None
        st_name = srec.get("studio_png") if isinstance(srec, dict) else None
        ct_p = self.studio_dir / (ct_name or f"{fid}_ct.png")
        st_p = self.studio_dir / (st_name or f"{fid}_studio.png")
        if not ct_p.is_file():
            fb = self.export_dir / "unwraps" / f"unwrap_{fid}.png"
            ct_p = fb if fb.is_file() else None
        if not st_p.is_file():
            st_p = None
        return ct_p, st_p

    def resolve_model_png(self, fid: str, model_id: str) -> Optional[Path]:
        if not _is_safe_id(fid) or not _is_safe_id(model_id):
            return None
        self._reload_if_needed()
        if not self.models_dir.is_dir():
            return None
        fm = self._models_index.get("feuilles", {}).get(fid, {})
        info = fm.get(model_id) if isinstance(fm, dict) else None
        png_name = str(info.get("png")) if isinstance(info, dict) and info.get("png") else f"{fid}_{model_id}.png"
        if not _is_safe_id(png_name):
            return None
        cand = (self.models_dir / png_name).resolve()
        if cand.parent != self.models_dir.resolve() or not cand.is_file():
            return None
        return cand

    def _get_bake_lock(self, fid: str) -> threading.Lock:
        with self._lock:
            lk = self._bake_locks.get(fid)
            if lk is None:
                lk = threading.Lock()
                self._bake_locks[fid] = lk
            return lk

    def _ensure_thumbs_ver(self) -> int:
        with self._lock:
            ver_ns = ensure_thumbs_version(self.thumbs_dir)
            if self._thumbs_ver != THUMB_VERSION or self._thumbs_ver_mtime_ns != ver_ns:
                self._thumbs_ver = THUMB_VERSION
                self._thumbs_ver_mtime_ns = ver_ns
                self._sheets_cache = None
            return ver_ns

    def get_thumb_bytes(self, fid: str, mode: str) -> Optional[Tuple[bytes, str, str]]:
        """Return `(bytes, mime, etag)` for pre-baked thumb (`overlay`, `ct`, `ink`), baking on demand if absent or stale."""
        if not _is_safe_id(fid) or mode not in ("overlay", "ct", "ink"):
            return None
        thumb_p = self.thumbs_dir / f"{fid}_{mode}.{THUMB_EXT}"
        ver, ver_ns = read_thumbs_version(self.thumbs_dir)
        needs_bake = (
            ver != THUMB_VERSION
            or ver_ns <= 0
            or not thumb_p.is_file()
            or int(thumb_p.stat().st_mtime_ns) < ver_ns
        )
        if needs_bake:
            ct_p, st_p = self.resolve_source_pngs(fid)
            if ct_p is None and st_p is None:
                return None
            ver_ns = self._ensure_thumbs_ver()
            with self._get_bake_lock(fid):
                if not thumb_p.is_file() or int(thumb_p.stat().st_mtime_ns) < ver_ns:
                    render_sheet_thumbs(
                        ct_p,
                        st_p,
                        self.thumbs_dir,
                        fid,
                        max_size=DEFAULT_MAX_SIZE,
                        thresh=DEFAULT_THRESH,
                        opacity=DEFAULT_OPACITY,
                        force=True,
                        ver_mtime_ns=ver_ns,
                    )
        if not thumb_p.is_file():
            return None
        st = thumb_p.stat()
        etag = f'"{THUMB_VERSION}-{fid}-{mode}-{int(st.st_mtime)}-{st.st_size}"'
        return thumb_p.read_bytes(), THUMB_MIME, etag

    def get_full_bytes(
        self,
        fid: str,
        mode: str,
        *,
        thresh: float = DEFAULT_THRESH,
        opacity: float = DEFAULT_OPACITY,
        model: str = "studio",
    ) -> Optional[Tuple[bytes, str, str]]:
        if not _is_safe_id(fid) or mode not in ("ct", "studio", "ink", "overlay"):
            return None
        model_id = (model or "studio").strip() or "studio"
        ct_p, st_p = self.resolve_source_pngs(fid)
        if model_id != "studio":
            st_p = self.resolve_model_png(fid, model_id)
            if st_p is None and mode != "ct":
                return None
        if ct_p is None and st_p is None:
            return None

        # Direct zero-copy read for raw `ct` or `studio` (or extra model) PNGs
        if mode == "ct" and ct_p and ct_p.is_file():
            st = ct_p.stat()
            etag = f'"full-{fid}-ct-{int(st.st_mtime)}-{st.st_size}"'
            return ct_p.read_bytes(), "image/png", etag
        if mode == "studio" and st_p and st_p.is_file():
            st = st_p.stat()
            etag = f'"full-{fid}-{model_id}-{int(st.st_mtime)}-{st.st_size}"'
            return st_p.read_bytes(), "image/png", etag

        mt = max(
            ct_p.stat().st_mtime if ct_p and ct_p.is_file() else 0.0,
            st_p.stat().st_mtime if st_p and st_p.is_file() else 0.0,
        )
        thr_i = int(round(float(thresh) * 100))
        op_i = int(round(float(opacity) * 100))
        ckey = (THUMB_VERSION, fid, model_id, mode, thr_i, op_i, round(mt, 1))
        etag = f'"full-{THUMB_VERSION}-{hashlib.md5(repr(ckey).encode()).hexdigest()[:16]}"'
        with self._lock:
            hit = self._full_cache.get(ckey)
            if hit is not None:
                self._full_cache.move_to_end(ckey)
                return hit[0], hit[1], etag

        res = render_full_image_bytes(ct_p, st_p, mode, thresh=thresh, opacity=opacity)
        if res is None:
            return None
        with self._lock:
            self._full_cache[ckey] = res
            while len(self._full_cache) > 48:
                self._full_cache.popitem(last=False)
        return res[0], res[1], etag


class GalleryRegistry:
    def __init__(self, runs_dir: Optional[Path], explicit_tracks: Optional[List[Tuple[str, str, Path]]] = None) -> None:
        self.runs_dir = runs_dir.resolve() if runs_dir else None
        self.explicit_tracks = explicit_tracks or []
        self._lock = threading.Lock()
        self.tracks: Dict[str, GalleryTrack] = {}
        self.track_order: List[str] = []
        self.refresh()

    def refresh(self) -> None:
        with self._lock:
            candidates: List[Tuple[str, str, Path]] = list(self.explicit_tracks)
            if self.runs_dir is not None and self.runs_dir.is_dir():
                for tid, label, rel in DEFAULT_TRACK_SPECS:
                    p = self.runs_dir / rel
                    if (p / "studio" / "studio_index.json").is_file() or (p / "export_manifest.json").is_file():
                        candidates.append((tid, label, p))
                known_paths = {c[2].resolve() for c in candidates}
                for mf in sorted(
                    list(self.runs_dir.glob("*/export/studio/studio_index.json"))
                    + list(self.runs_dir.glob("*/export/export_manifest.json"))
                ):
                    exp = mf.parent.parent.resolve() if mf.name == "studio_index.json" else mf.parent.resolve()
                    if exp not in known_paths:
                        tid = exp.parent.name
                        candidates.append((tid, tid, exp))
                        known_paths.add(exp)

            ordered: List[str] = []
            for tid, label, exp in candidates:
                if tid not in self.tracks:
                    self.tracks[tid] = GalleryTrack(tid, label, exp)
                if tid not in ordered:
                    ordered.append(tid)
            for dead in list(self.tracks.keys()):
                if dead not in ordered:
                    del self.tracks[dead]
            self.track_order = ordered

    def list_tracks(self) -> List[Dict[str, Any]]:
        self.refresh()
        out = []
        for tid in self.track_order:
            tr = self.tracks.get(tid)
            if tr is not None:
                out.append(tr.summary())
        return out

    def get(self, tid: str) -> Optional[GalleryTrack]:
        if tid not in self.tracks:
            self.refresh()
        return self.tracks.get(tid)


def make_handler(registry: GalleryRegistry, stars: StarStore, static_dir: Path):
    html_path = static_dir / "gallery.html"

    class GalleryHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            # Quiet fast gallery logging; errors still print via log_error
            pass

        def _send_bytes(
            self,
            data: bytes,
            content_type: str,
            *,
            status: int = 200,
            cache_control: str = "no-cache",
            etag: Optional[str] = None,
        ) -> None:
            if etag and self.headers.get("If-None-Match") == etag:
                self.send_response(HTTPStatus.NOT_MODIFIED)
                self.send_header("ETag", etag)
                self.send_header("Cache-Control", cache_control)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", cache_control)
            self.send_header("Access-Control-Allow-Origin", "*")
            if etag:
                self.send_header("ETag", etag)
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _send_json(self, obj: Any, *, status: int = 200) -> None:
            data = json.dumps(obj, separators=(",", ":")).encode("utf-8")
            self._send_bytes(data, "application/json; charset=utf-8", status=status, cache_control="no-cache")

        def do_OPTIONS(self) -> None:
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = unquote(parsed.path)
            qs = parse_qs(parsed.query)

            if path in ("/", "/index.html", "/gallery.html"):
                if not html_path.is_file():
                    self._send_json({"error": "gallery.html missing"}, status=500)
                    return
                self._send_bytes(html_path.read_bytes(), "text/html; charset=utf-8", cache_control="no-cache")
                return

            if path == "/api/health":
                tracks = registry.list_tracks()
                self._send_json(
                    {
                        "ok": True,
                        "service": "fast_ink_gallery",
                        "tracks": len(tracks),
                        "thumb_ext": THUMB_EXT,
                        "thumb_version": THUMB_VERSION,
                    }
                )
                return

            if path == "/api/tracks":
                self._send_json(
                    {
                        "tracks": registry.list_tracks(),
                        "thumb_ext": THUMB_EXT,
                        "thumb_version": THUMB_VERSION,
                    }
                )
                return

            if path == "/api/stars":
                self._send_json({"stars": stars.all_stars()})
                return

            # /api/track/<tid>/...
            parts = [p for p in path.split("/") if p]
            if len(parts) >= 4 and parts[0] == "api" and parts[1] == "track":
                tid = parts[2]
                tr = registry.get(tid)
                if tr is None:
                    self._send_json({"error": f"Unknown track {tid}"}, status=404)
                    return

                sub = parts[3]
                if sub == "sheets" and len(parts) == 4:
                    all_stars = stars.all_stars()
                    sheets = tr.get_sheets()
                    only_scored = qs.get("scored_only", ["1"])[0] != "0"
                    out_sheets = []
                    for s in sheets:
                        if only_scored and not s["has_studio"]:
                            continue
                        rec = dict(s)
                        rec["starred"] = f"{tid}:{s['name']}" in all_stars
                        out_sheets.append(rec)
                    self._send_json({"track": tr.summary(), "sheets": out_sheets})
                    return

                if sub == "thumb" and len(parts) == 6:
                    fid, mode = parts[4], parts[5]
                    res = tr.get_thumb_bytes(fid, mode)
                    if res is None:
                        self._send_json({"error": f"thumb not found: {fid}/{mode}"}, status=404)
                        return
                    data, mime, etag = res
                    self._send_bytes(data, mime, cache_control="public, max-age=86400", etag=etag)
                    return

                if sub == "full" and len(parts) == 6:
                    fid, mode = parts[4], parts[5]
                    thr = float(qs.get("thresh", [str(DEFAULT_THRESH)])[0])
                    op = float(qs.get("opacity", [str(DEFAULT_OPACITY)])[0])
                    model = qs.get("model", ["studio"])[0].strip() or "studio"
                    res = tr.get_full_bytes(fid, mode, thresh=thr, opacity=op, model=model)
                    if res is None:
                        self._send_json({"error": f"full image not found: {fid}/{mode} (model={model})"}, status=404)
                        return
                    data, mime, etag = res
                    self._send_bytes(data, mime, cache_control="public, max-age=3600", etag=etag)
                    return

            self._send_json({"error": f"Not found: {path}"}, status=404)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = unquote(parsed.path)
            if path == "/api/stars/toggle":
                clen = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(min(clen, 65536)) if clen > 0 else b"{}"
                try:
                    body = json.loads(raw.decode("utf-8"))
                except Exception:
                    self._send_json({"error": "Invalid JSON"}, status=400)
                    return
                tid = str(body.get("track") or "").strip()
                fid = str(body.get("feuille") or "").strip()
                note = str(body.get("note") or "").strip()
                if not tid or not _is_safe_id(fid):
                    self._send_json({"error": "Missing or invalid track/feuille"}, status=400)
                    return
                starred, all_st = stars.toggle(tid, fid, note=note)
                self._send_json({"track": tid, "feuille": fid, "starred": starred, "count": len(all_st)})
                return
            self._send_json({"error": f"Not found: {path}"}, status=404)

    return GalleryHandler


def create_server(
    host: str,
    port: int,
    runs_dir: Optional[Path],
    stars_file: Path,
    *,
    explicit_tracks: Optional[List[Tuple[str, str, Path]]] = None,
    static_dir: Optional[Path] = None,
) -> ThreadingHTTPServer:
    sdir = static_dir or (Path(__file__).resolve().parent / "static")
    registry = GalleryRegistry(runs_dir, explicit_tracks=explicit_tracks)
    stars = StarStore(stars_file)
    handler = make_handler(registry, stars, sdir)
    ThreadingHTTPServer.allow_reuse_address = True
    srv = ThreadingHTTPServer((host, port), handler)
    srv.daemon_threads = True
    return srv


def main() -> int:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8911)
    p.add_argument("--runs-dir", type=Path, default=Path("/home/ubuntu/qual-reverse-eng/runs"))
    p.add_argument("--stars-file", type=Path, default=Path("/home/ubuntu/qual-reverse-eng/runs/gallery_stars.json"))
    p.add_argument("--track", action="append", default=[], help="Optional explicit track id=path")
    args = p.parse_args()

    explicit = []
    for item in args.track:
        if "=" in item:
            tid, pstr = item.split("=", 1)
            explicit.append((tid.strip(), tid.strip(), Path(pstr.strip())))

    srv = create_server(args.host, args.port, args.runs_dir, args.stars_file, explicit_tracks=explicit)
    print(f"[fast_gallery] Listening on http://{args.host}:{args.port} (runs={args.runs_dir}, thumb_ext={THUMB_EXT})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
