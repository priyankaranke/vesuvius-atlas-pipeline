#!/usr/bin/env python3
"""Scroll-Agnostic Zarr Geometry Auto-Detector & Seed Surface Discovery.

Eliminates ALL hardcoded scroll shapes, voxel sizes, bounding boxes, S3 URLs,
umbilicus coordinates, and seed paths from the Vesuvius Surface pipeline.

Given ANY Vesuvius CT Zarr URL (HTTP/HTTPS S3 or local filesystem path):
  1. Auto-detects volume shape `(D, H, W)`, chunk shape, dtype, Zarr format,
     and physical voxel size (`voxel_um`) from `.zarray`/`.zattrs`/URL.
  2. Auto-estimates scroll non-air papyrus bounding box `[z0, z1, y0, y1, x0, x1]`
     (even-aligned for 2-vx `embed_aff.zarr`) and radial umbilicus `(x, y)`
     centerline + Z-varying centerline profile directly from a fast coarse scan
     (using the coarsest multiscale pyramid level when available — ~1-2s over S3! —
     or Z-strided L0 chunks as fallback). Supports `--umbilicus X,Y` override.
  3. Auto-discovers available seed surfaces (`ATLAS-15k-meta` parquet patches,
     pre-packed `.npz` pools, and user-supplied `--seed-dir` `.tifxyz`/`.obj`
     surfaces) cleanly with ZERO hardcoded scroll names.

Example:
  python work/pipeline/scroll_config.py \
    --ct-url <S3_CT_ZARR_URL> \
    --out /tmp/scroll_config.json
"""
from __future__ import annotations

import argparse
import dataclasses
import gzip
import json
import math
import os
import re
import time
import urllib.error
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


_HTTP_TIMEOUT = 20.0
_SCROLL_RE = re.compile(r"(PHerc\d+[A-Za-z]?|Scroll\d+[A-Za-z]?)", re.IGNORECASE)
_VOXEL_UM_RE = re.compile(r"[-_/](\d+(?:\.\d+)?)\s*um(?:[-_/.]|$)", re.IGNORECASE)
_VOL_ID_RE = re.compile(r"(\d{10,14})")


def _is_http_url(path_or_url: str) -> bool:
    return path_or_url.startswith("http://") or path_or_url.startswith("https://")


def _join_zarr(base: str, rel: str) -> str:
    rel = rel.lstrip("/")
    if _is_http_url(base):
        return base.rstrip("/") + "/" + rel
    return str(Path(base) / rel)


def _parent_zarr(array_url: str) -> Tuple[str, str]:
    """Return `(group_url, level_name)` for a Zarr array URL/path."""
    clean = array_url.rstrip("/")
    if _is_http_url(clean):
        idx = clean.rfind("/")
        if idx < 0:
            return clean, "0"
        return clean[:idx], clean[idx + 1 :]
    p = Path(clean)
    return str(p.parent), p.name


def _fetch_bytes_optional(path_or_url: str, timeout: float = _HTTP_TIMEOUT) -> Optional[bytes]:
    if _is_http_url(path_or_url):
        req = urllib.request.Request(
            path_or_url,
            headers={"User-Agent": "vesuvius-surface-scroll-config/1.0"},
        )
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    return resp.read()
            except urllib.error.HTTPError as e:
                if e.code in (403, 404):
                    return None
                if attempt == 2:
                    raise
                time.sleep(0.3 * (attempt + 1))
            except Exception:
                if attempt == 2:
                    return None
                time.sleep(0.3 * (attempt + 1))
        return None
    p = Path(path_or_url)
    if not p.is_file():
        return None
    return p.read_bytes()


def _fetch_json_optional(path_or_url: str) -> Optional[Dict[str, Any]]:
    raw = _fetch_bytes_optional(path_or_url)
    if raw is None:
        return None
    try:
        obj = json.loads(raw.decode("utf-8"))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _normalize_scroll_name(raw: str) -> str:
    s = raw.strip()
    m = re.search(r"pherc(\d+[a-z]?)", s, re.IGNORECASE)
    if m:
        return "PHerc" + m.group(1).upper()
    m2 = re.search(r"scroll(\d+[a-z]?)", s, re.IGNORECASE)
    if m2:
        return "Scroll" + m2.group(1).upper()
    return s or "UnknownScroll"


def infer_scroll_id_from_url(ct_url: str) -> str:
    m = _SCROLL_RE.search(ct_url)
    if m:
        return _normalize_scroll_name(m.group(1))
    # Fallback: use sanitized volume parent folder name
    clean = ct_url.rstrip("/")
    parts = [p for p in re.split(r"[/\\]", clean) if p and not p.endswith(".zarr") and not p.isdigit()]
    if parts:
        return re.sub(r"[^A-Za-z0-9_-]+", "_", parts[-1])
    return "Scroll"


def infer_volume_id_from_url(ct_url: str) -> str:
    m = _VOL_ID_RE.search(ct_url)
    if m:
        return m.group(1)
    grp, _ = _parent_zarr(ct_url)
    base = grp.rstrip("/").split("/")[-1]
    return re.sub(r"\.zarr$", "", base)


def normalize_ct_array_url(ct_url: str) -> str:
    """Ensure `ct_url` points to a concrete Zarr array (appending `/0` if given a group root)."""
    clean = ct_url.rstrip("/")
    if _fetch_json_optional(_join_zarr(clean, ".zarray")) is not None:
        return clean
    if _fetch_json_optional(_join_zarr(clean, "zarr.json")) is not None:
        z3 = _fetch_json_optional(_join_zarr(clean, "zarr.json")) or {}
        if z3.get("node_type") == "array" or "shape" in z3:
            return clean
    # Check if `/0` is the L0 array inside a multiscale group
    cand0 = _join_zarr(clean, "0")
    if _fetch_json_optional(_join_zarr(cand0, ".zarray")) is not None:
        return cand0
    if _fetch_json_optional(_join_zarr(cand0, "zarr.json")) is not None:
        return cand0
    return clean


def _parse_voxel_um_from_zattrs(zattrs: Optional[Dict[str, Any]], level_name: str) -> Optional[float]:
    if not isinstance(zattrs, dict):
        return None
    # Direct custom attribute
    for k in ("voxel_um", "voxel_size_um", "voxelsize", "voxel_size"):
        v = zattrs.get(k)
        if isinstance(v, (int, float)) and 0.1 <= float(v) <= 200.0:
            return float(v)
    # OME-NGFF multiscales physical unit check (only if axes declare micrometer/millimeter)
    ms_list = zattrs.get("multiscales")
    if isinstance(ms_list, list) and ms_list:
        ms = ms_list[0] if isinstance(ms_list[0], dict) else {}
        axes = ms.get("axes") or []
        units = [a.get("unit") for a in axes if isinstance(a, dict) and a.get("unit")]
        unit = str(units[0]).lower() if units else ""
        if unit in ("micrometer", "micrometre", "um", "µm", "millimeter", "millimetre", "mm"):
            for ds in ms.get("datasets") or []:
                if isinstance(ds, dict) and str(ds.get("path", "")) == str(level_name):
                    for ct in ds.get("coordinateTransformations") or []:
                        if isinstance(ct, dict) and ct.get("type") == "scale":
                            sc = ct.get("scale") or []
                            if sc and all(isinstance(x, (int, float)) for x in sc):
                                val = float(sc[0])
                                if unit in ("millimeter", "millimetre", "mm"):
                                    val *= 1000.0
                                if 0.1 <= val <= 200.0:
                                    return val
    return None


def _parse_voxel_um_from_url(ct_url: str, level_scale: float = 1.0) -> Optional[float]:
    m = _VOXEL_UM_RE.search(ct_url)
    if m:
        val = float(m.group(1)) * float(level_scale)
        if 0.1 <= val <= 500.0:
            return round(val, 4)
    return None


def _decode_zarr_chunk(
    raw: Optional[bytes],
    chunk_shape: Tuple[int, int, int],
    dtype: np.dtype,
    compressor: Optional[Dict[str, Any]],
    fill_value: Any = 0,
    order: str = "C",
) -> np.ndarray:
    if raw is None:
        return np.full(chunk_shape, fill_value or 0, dtype=dtype)
    buf = raw
    if compressor is not None:
        cid = str(compressor.get("id", "")).lower()
        if cid in ("zlib", "deflate"):
            buf = zlib.decompress(raw)
        elif cid == "gzip":
            buf = gzip.decompress(raw)
        elif cid == "zstd":
            import zstandard as zstd  # type: ignore
            buf = zstd.ZstdDecompressor().decompress(raw)
        elif cid == "blosc":
            try:
                import numcodecs  # type: ignore
                codec = numcodecs.get_codec(compressor)
                buf = codec.decode(raw)
            except ImportError as e:
                raise RuntimeError("Compressed blosc Zarr chunk requires `numcodecs`") from e
        else:
            import numcodecs  # type: ignore
            codec = numcodecs.get_codec(compressor)
            buf = codec.decode(raw)
    arr = np.frombuffer(buf, dtype=dtype)
    expected = int(chunk_shape[0]) * int(chunk_shape[1]) * int(chunk_shape[2])
    if arr.size != expected:
        raise ValueError(f"Chunk size mismatch: got {arr.size} elements, expected {expected}")
    return arr.reshape(chunk_shape, order=order)


@dataclasses.dataclass
class ZarrMetadata:
    ct_url: str
    group_url: str
    level_name: str
    shape_zyx: Tuple[int, int, int]
    chunks_zyx: Tuple[int, int, int]
    dtype: str
    dimension_separator: str
    zarr_format: int
    compressor: Optional[Dict[str, Any]]
    fill_value: Any
    order: str
    voxel_um: float
    voxel_um_source: str
    multiscale_levels: List[Dict[str, Any]]


def detect_zarr_metadata(
    ct_url: str,
    *,
    voxel_um_override: Optional[float] = None,
) -> ZarrMetadata:
    """Auto-detect Zarr shape, chunks, dtype, multiscale pyramid, and voxel size."""
    arr_url = normalize_ct_array_url(ct_url)
    grp_url, lvl_name = _parent_zarr(arr_url)

    zarray = _fetch_json_optional(_join_zarr(arr_url, ".zarray"))
    zarr_format = 2
    if zarray is None:
        z3 = _fetch_json_optional(_join_zarr(arr_url, "zarr.json"))
        if z3 is None:
            raise FileNotFoundError(f"Could not read .zarray or zarr.json at {arr_url}")
        zarr_format = 3
        shape = tuple(int(v) for v in z3["shape"])
        cg = z3.get("chunk_grid", {}).get("configuration", {}).get("chunk_shape", [128, 128, 128])
        chunks = tuple(int(v) for v in cg)
        dtype = str(z3.get("data_type", "uint8"))
        dim_sep = str(z3.get("chunk_key_encoding", {}).get("configuration", {}).get("separator", "/"))
        compressor = None
        fill_value = z3.get("fill_value", 0)
        order = "C"
    else:
        shape = tuple(int(v) for v in zarray["shape"])
        chunks = tuple(int(v) for v in zarray["chunks"])
        dtype = str(zarray["dtype"])
        dim_sep = str(zarray.get("dimension_separator", "."))
        compressor = zarray.get("compressor")
        fill_value = zarray.get("fill_value", 0)
        order = str(zarray.get("order", "C"))

    if len(shape) != 3 or len(chunks) != 3:
        raise ValueError(f"Expected 3D ZYX Zarr array, got shape={shape}, chunks={chunks}")

    zattrs_grp = _fetch_json_optional(_join_zarr(grp_url, ".zattrs"))
    zattrs_arr = _fetch_json_optional(_join_zarr(arr_url, ".zattrs"))

    # Discover multiscale pyramid levels
    ms_levels: List[Dict[str, Any]] = []
    level_scale = 1.0
    if isinstance(zattrs_grp, dict) and isinstance(zattrs_grp.get("multiscales"), list) and zattrs_grp["multiscales"]:
        ms0 = zattrs_grp["multiscales"][0]
        for ds in ms0.get("datasets") or []:
            if not isinstance(ds, dict) or "path" not in ds:
                continue
            p_str = str(ds["path"])
            sc = [1.0, 1.0, 1.0]
            for ct in ds.get("coordinateTransformations") or []:
                if isinstance(ct, dict) and ct.get("type") == "scale":
                    raw_sc = ct.get("scale")
                    if isinstance(raw_sc, list) and len(raw_sc) == 3:
                        sc = [float(x) for x in raw_sc]
            ms_levels.append({"path": p_str, "scale_zyx": sc})
            if p_str == lvl_name:
                level_scale = float(sc[0])

    # Determine physical voxel_um
    voxel_um: Optional[float] = None
    voxel_src = "default"
    if voxel_um_override is not None and voxel_um_override > 0:
        voxel_um = float(voxel_um_override)
        voxel_src = "cli_override"
    else:
        v_arr = _parse_voxel_um_from_zattrs(zattrs_arr, lvl_name)
        v_grp = _parse_voxel_um_from_zattrs(zattrs_grp, lvl_name)
        v_url = _parse_voxel_um_from_url(arr_url, level_scale=level_scale)
        if v_arr is not None:
            voxel_um, voxel_src = v_arr, "array_zattrs"
        elif v_grp is not None:
            voxel_um, voxel_src = v_grp, "group_zattrs"
        elif v_url is not None:
            voxel_um, voxel_src = v_url, "url_regex"
        else:
            voxel_um, voxel_src = 9.362, "fallback_default"

    return ZarrMetadata(
        ct_url=arr_url,
        group_url=grp_url,
        level_name=lvl_name,
        shape_zyx=(int(shape[0]), int(shape[1]), int(shape[2])),
        chunks_zyx=(int(chunks[0]), int(chunks[1]), int(chunks[2])),
        dtype=dtype,
        dimension_separator=dim_sep,
        zarr_format=zarr_format,
        compressor=compressor,
        fill_value=fill_value,
        order=order,
        voxel_um=round(float(voxel_um), 4),
        voxel_um_source=voxel_src,
        multiscale_levels=ms_levels,
    )


def _even_floor(v: int) -> int:
    return int(v) & ~1


def _even_ceil(v: int, limit: int) -> int:
    ev = int(v) + (int(v) & 1)
    lim_ev = _even_floor(limit)
    return min(ev, lim_ev)


def _load_coarse_volume(
    meta: ZarrMetadata,
    *,
    max_coarse_dim: int = 800,
    workers: int = 16,
) -> Optional[Tuple[np.ndarray, Tuple[float, float, float], str]]:
    """Fetch the coarsest multiscale pyramid level whose max dim <= `max_coarse_dim`."""
    candidates: List[Tuple[str, Tuple[float, float, float]]] = []
    if meta.multiscale_levels:
        # Sort coarsest first (largest scale)
        sorted_lvls = sorted(
            meta.multiscale_levels,
            key=lambda d: float(d["scale_zyx"][0]),
            reverse=True,
        )
        for d in sorted_lvls:
            if str(d["path"]) == meta.level_name and max(meta.shape_zyx) > max_coarse_dim:
                continue
            sc = tuple(float(x) for x in d["scale_zyx"])
            candidates.append((str(d["path"]), (sc[0], sc[1], sc[2])))
    else:
        for p_str, sc_f in (("5", 32.0), ("4", 16.0), ("3", 8.0)):
            candidates.append((p_str, (sc_f, sc_f, sc_f)))

    for lvl_path, _scale_hint in candidates:
        lvl_url = _join_zarr(meta.group_url, lvl_path)
        za = _fetch_json_optional(_join_zarr(lvl_url, ".zarray"))
        if za is None:
            continue
        c_shape = tuple(int(v) for v in za["shape"])
        if max(c_shape) > max_coarse_dim * 2:
            continue
        c_chunks = tuple(int(v) for v in za["chunks"])
        c_dtype = np.dtype(za["dtype"])
        c_sep = str(za.get("dimension_separator", "."))
        c_comp = za.get("compressor")
        c_fill = za.get("fill_value", 0)
        c_order = str(za.get("order", "C"))

        nz = math.ceil(c_shape[0] / c_chunks[0])
        ny = math.ceil(c_shape[1] / c_chunks[1])
        nx = math.ceil(c_shape[2] / c_chunks[2])
        if nz * ny * nx > 256:
            continue

        coords = [(iz, iy, ix) for iz in range(nz) for iy in range(ny) for ix in range(nx)]

        def _get(ijk: Tuple[int, int, int]):
            iz, iy, ix = ijk
            key = c_sep.join((str(iz), str(iy), str(ix)))
            raw = _fetch_bytes_optional(_join_zarr(lvl_url, key))
            arr = _decode_zarr_chunk(raw, c_chunks, c_dtype, c_comp, c_fill, c_order)
            return ijk, arr

        vol = np.zeros(c_shape, dtype=c_dtype)
        with ThreadPoolExecutor(max_workers=min(workers, max(1, len(coords)))) as ex:
            for (iz, iy, ix), chunk in ex.map(_get, coords):
                z0, y0, x0 = iz * c_chunks[0], iy * c_chunks[1], ix * c_chunks[2]
                z1 = min(c_shape[0], z0 + c_chunks[0])
                y1 = min(c_shape[1], y0 + c_chunks[1])
                x1 = min(c_shape[2], x0 + c_chunks[2])
                vol[z0:z1, y0:y1, x0:x1] = chunk[: z1 - z0, : y1 - y0, : x1 - x0]

        scale_zyx = (
            float(meta.shape_zyx[0]) / float(c_shape[0]),
            float(meta.shape_zyx[1]) / float(c_shape[1]),
            float(meta.shape_zyx[2]) / float(c_shape[2]),
        )
        return vol, scale_zyx, f"multiscale_level_{lvl_path}"
    return None


def _estimate_from_coarse_volume(
    vol: np.ndarray,
    scale_zyx: Tuple[float, float, float],
    full_shape_zyx: Tuple[int, int, int],
    *,
    air_thr: int = 20,
    pad_vx: int = 128,
    min_slice_px: int = 16,
) -> Dict[str, Any]:
    """Compute non-air papyrus bbox, foreground fraction, and Z-varying umbilicus from coarse 3D CT."""
    sz, sy, sx = scale_zyx
    D, H, W = full_shape_zyx
    cD, cH, cW = vol.shape

    # Normalize uint16 -> uint8 equivalent threshold if needed
    if vol.dtype == np.uint16:
        fg = vol >= int(air_thr) * 256
    elif np.issubdtype(vol.dtype, np.floating):
        vmax = float(np.nanmax(vol)) if vol.size else 1.0
        thr_f = float(air_thr) / 255.0 if vmax <= 1.5 else float(air_thr)
        fg = vol >= thr_f
    else:
        fg = vol >= int(air_thr)

    fg_frac = float(fg.mean()) if fg.size else 0.0
    if not np.any(fg):
        # Empty fallback -> full volume center
        return {
            "papyrus_bbox_zyx": [0, _even_floor(D), 0, _even_floor(H), 0, _even_floor(W)],
            "active_z_range": [0, _even_floor(D)],
            "umbilicus_xy": [round(W / 2.0, 1), round(H / 2.0, 1)],
            "umbilicus_profile_zxy": [[round(D / 2.0, 1), round(W / 2.0, 1), round(H / 2.0, 1)]],
            "foreground_frac": 0.0,
        }

    # Per-Z slice centroids & radial extent (robust against isolated specks via min_slice_px)
    z_counts = fg.sum(axis=(1, 2))
    valid_z = np.nonzero(z_counts >= min_slice_px)[0]
    if valid_z.size == 0:
        valid_z = np.nonzero(z_counts > 0)[0]

    # Restrict bbox to valid Z slices
    fg_valid = fg[valid_z]
    y_any = np.any(fg_valid, axis=(0, 2))
    x_any = np.any(fg_valid, axis=(0, 1))
    valid_y = np.nonzero(y_any)[0]
    valid_x = np.nonzero(x_any)[0]

    z0 = max(0, _even_floor(int(math.floor(valid_z[0] * sz)) - pad_vx))
    z1 = _even_ceil(int(math.ceil((valid_z[-1] + 1) * sz)) + pad_vx, D)
    y0 = max(0, _even_floor(int(math.floor(valid_y[0] * sy)) - pad_vx))
    y1 = _even_ceil(int(math.ceil((valid_y[-1] + 1) * sy)) + pad_vx, H)
    x0 = max(0, _even_floor(int(math.floor(valid_x[0] * sx)) - pad_vx))
    x1 = _even_ceil(int(math.ceil((valid_x[-1] + 1) * sx)) + pad_vx, W)

    # Umbilicus centerline: intensity-weighted (or binary) centroid per active Z slice,
    # sampled cleanly into up to 16 Z knots + robust median (x, y) across middle 60% of Z
    yy = np.arange(cH, dtype=np.float64)[:, None]
    xx = np.arange(cW, dtype=np.float64)[None, :]
    z_xs: List[float] = []
    z_ys: List[float] = []
    z_zs: List[float] = []

    step = max(1, len(valid_z) // 48)
    for zi in valid_z[::step]:
        sl = fg[zi]
        cnt = float(sl.sum())
        if cnt < min_slice_px:
            continue
        cy_c = float((sl * yy).sum() / cnt)
        cx_c = float((sl * xx).sum() / cnt)
        z_zs.append(round((float(zi) + 0.5) * sz, 1))
        z_xs.append(round((cx_c + 0.5) * sx, 1))
        z_ys.append(round((cy_c + 0.5) * sy, 1))

    if z_xs:
        n_pts = len(z_xs)
        lo = n_pts // 5
        hi = max(lo + 1, n_pts - n_pts // 5)
        umb_x = round(float(np.median(z_xs[lo:hi])), 1)
        umb_y = round(float(np.median(z_ys[lo:hi])), 1)
        # Subsample profile to <= 16 knots
        p_idx = np.linspace(0, n_pts - 1, min(16, n_pts)).round().astype(int)
        profile = [[z_zs[i], z_xs[i], z_ys[i]] for i in sorted(set(p_idx.tolist()))]
    else:
        umb_x, umb_y = round(W / 2.0, 1), round(H / 2.0, 1)
        profile = [[round(D / 2.0, 1), umb_x, umb_y]]

    return {
        "papyrus_bbox_zyx": [z0, z1, y0, y1, x0, x1],
        "active_z_range": [
            max(0, int(math.floor(valid_z[0] * sz))),
            min(D, int(math.ceil((valid_z[-1] + 1) * sz))),
        ],
        "umbilicus_xy": [umb_x, umb_y],
        "umbilicus_profile_zxy": profile,
        "foreground_frac": round(fg_frac, 4),
    }


def _estimate_from_l0_strided(
    meta: ZarrMetadata,
    *,
    z_samples: int = 8,
    air_thr: int = 20,
    pad_vx: int = 128,
    workers: int = 16,
) -> Dict[str, Any]:
    """Fallback coarse geometry estimator when no multiscale pyramid exists (Z-strided L0 chunks)."""
    D, H, W = meta.shape_zyx
    cz, cy, cx = meta.chunks_zyx
    nz = math.ceil(D / cz)
    ny = math.ceil(H / cy)
    nx = math.ceil(W / cx)
    z_idxs = sorted(set(np.linspace(0, nz - 1, min(z_samples, nz)).round().astype(int).tolist()))
    y_step = max(1, ny // 12)
    x_step = max(1, nx // 12)
    y_idxs = list(range(0, ny, y_step))
    x_idxs = list(range(0, nx, x_step))
    coords = [(iz, iy, ix) for iz in z_idxs for iy in y_idxs for ix in x_idxs]
    dt = np.dtype(meta.dtype)

    def _probe(ijk: Tuple[int, int, int]):
        iz, iy, ix = ijk
        key = meta.dimension_separator.join((str(iz), str(iy), str(ix)))
        raw = _fetch_bytes_optional(_join_zarr(meta.ct_url, key))
        if raw is None:
            return ijk, 0.0
        arr = _decode_zarr_chunk(raw, meta.chunks_zyx, dt, meta.compressor, meta.fill_value, meta.order)
        # Subsample 8x for speed
        sub = arr[::8, ::8, ::8]
        thr = int(air_thr) * 256 if dt == np.uint16 else int(air_thr)
        return ijk, float((sub >= thr).mean())

    hits: List[Tuple[int, int, int, float]] = []
    with ThreadPoolExecutor(max_workers=min(workers, max(1, len(coords)))) as ex:
        for (iz, iy, ix), frac in ex.map(_probe, coords):
            if frac >= 0.01:
                hits.append((iz, iy, ix, frac))

    if not hits:
        return {
            "papyrus_bbox_zyx": [0, _even_floor(D), 0, _even_floor(H), 0, _even_floor(W)],
            "active_z_range": [0, _even_floor(D)],
            "umbilicus_xy": [round(W / 2.0, 1), round(H / 2.0, 1)],
            "umbilicus_profile_zxy": [[round(D / 2.0, 1), round(W / 2.0, 1), round(H / 2.0, 1)]],
            "foreground_frac": 0.0,
        }

    zs = [h[0] * cz + cz / 2.0 for h in hits]
    ys = [h[1] * cy + cy / 2.0 for h in hits]
    xs = [h[2] * cx + cx / 2.0 for h in hits]
    ws = np.array([h[3] for h in hits], dtype=np.float64)
    umb_x = round(float(np.sum(np.array(xs) * ws) / ws.sum()), 1)
    umb_y = round(float(np.sum(np.array(ys) * ws) / ws.sum()), 1)

    z0 = max(0, _even_floor(int(min(h[0] for h in hits) * cz) - pad_vx))
    z1 = _even_ceil(int((max(h[0] for h in hits) + 1) * cz) + pad_vx, D)
    y0 = max(0, _even_floor(int(min(h[1] for h in hits) * cy) - pad_vx))
    y1 = _even_ceil(int((max(h[1] for h in hits) + 1) * cy) + pad_vx, H)
    x0 = max(0, _even_floor(int(min(h[2] for h in hits) * cx) - pad_vx))
    x1 = _even_ceil(int((max(h[2] for h in hits) + 1) * cx) + pad_vx, W)
    fg_frac = round(float(sum(h[3] for h in hits) / max(len(coords), 1)), 4)

    return {
        "papyrus_bbox_zyx": [z0, z1, y0, y1, x0, x1],
        "active_z_range": [z0, z1],
        "umbilicus_xy": [umb_x, umb_y],
        "umbilicus_profile_zxy": [[round(float(np.median(zs)), 1), umb_x, umb_y]],
        "foreground_frac": fg_frac,
    }


def estimate_scroll_geometry(
    meta: ZarrMetadata,
    *,
    air_thr: int = 20,
    pad_vx: int = 128,
    workers: int = 16,
    umbilicus_override: Optional[Tuple[float, float]] = None,
    bbox_override: Optional[Sequence[int]] = None,
    skip_coarse_scan: bool = False,
) -> Dict[str, Any]:
    """Estimate scroll bounding box & umbilicus (with optional CLI overrides)."""
    t0 = time.perf_counter()
    D, H, W = meta.shape_zyx
    full_even = [0, _even_floor(D), 0, _even_floor(H), 0, _even_floor(W)]

    if skip_coarse_scan:
        geom = {
            "papyrus_bbox_zyx": list(full_even),
            "active_z_range": [0, _even_floor(D)],
            "umbilicus_xy": [round(W / 2.0, 1), round(H / 2.0, 1)],
            "umbilicus_profile_zxy": [[round(D / 2.0, 1), round(W / 2.0, 1), round(H / 2.0, 1)]],
            "foreground_frac": None,
        }
        source = "skipped_full_bounds"
    else:
        coarse = _load_coarse_volume(meta, workers=workers)
        if coarse is not None:
            vol, sc_zyx, source = coarse
            geom = _estimate_from_coarse_volume(
                vol, sc_zyx, meta.shape_zyx, air_thr=air_thr, pad_vx=pad_vx
            )
        else:
            source = "l0_z_strided_chunks"
            geom = _estimate_from_l0_strided(
                meta, air_thr=air_thr, pad_vx=pad_vx, workers=workers
            )

    umb_src = source
    if umbilicus_override is not None:
        geom["umbilicus_xy"] = [round(float(umbilicus_override[0]), 1), round(float(umbilicus_override[1]), 1)]
        umb_src = "cli_override"

    bbox_src = source
    if bbox_override is not None:
        if len(bbox_override) != 6:
            raise ValueError(f"Expected 6 integers for bbox, got {bbox_override}")
        b = [int(v) for v in bbox_override]
        b = [
            max(0, _even_floor(b[0])),
            _even_ceil(b[1], D),
            max(0, _even_floor(b[2])),
            _even_ceil(b[3], H),
            max(0, _even_floor(b[4])),
            _even_ceil(b[5], W),
        ]
        geom["inference_bbox_zyx"] = b
        bbox_src = "cli_override"
    else:
        geom["inference_bbox_zyx"] = list(geom["papyrus_bbox_zyx"])

    geom["full_even_bbox_zyx"] = full_even
    geom["geometry_source"] = source
    geom["umbilicus_source"] = umb_src
    geom["bbox_source"] = bbox_src
    geom["scan_elapsed_s"] = round(time.perf_counter() - t0, 2)
    return geom


def discover_seed_surfaces(
    scroll_id: str,
    *,
    seed_dirs: Optional[Sequence[str | Path]] = None,
    datasets_root: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Auto-discover available seed surfaces & training pools for `scroll_id` (zero hardcoded scroll names)."""
    scroll_low = scroll_id.lower()
    # Also match numeric digits without leading zeros (e.g. PHerc0211 -> 211 / 0211)
    m_num = re.search(r"(\d+[a-z]?)$", scroll_low)
    scroll_tokens = {scroll_low}
    if m_num:
        scroll_tokens.add(f"pherc{m_num.group(1)}")

    def _matches_scroll(text: str) -> bool:
        tl = text.lower()
        return any(tok in tl for tok in scroll_tokens)

    # 1. Check ATLAS-15k metadata parquet (if present under datasets_root)
    atlas_patches = 0
    atlas_meta_dir: Optional[Path] = None
    if datasets_root is not None:
        droot = Path(datasets_root).expanduser()
        cand_meta = droot / "ATLAS-15k-meta" / "data"
        if cand_meta.is_dir():
            atlas_meta_dir = cand_meta.parent
            try:
                import pyarrow.parquet as pq  # type: ignore
                for pq_file in sorted(cand_meta.glob("*.parquet")):
                    tbl = pq.read_table(pq_file, columns=["scroll"])
                    vals = tbl["scroll"].to_pylist()
                    atlas_patches += sum(1 for v in vals if isinstance(v, str) and v.lower() == scroll_low)
            except Exception:
                pass

    # 2. Check existing packed .npz pools under datasets_root
    packed_pools: List[Dict[str, Any]] = []
    if datasets_root is not None:
        droot = Path(datasets_root).expanduser()
        if droot.is_dir():
            for sub in sorted(droot.glob("*")):
                if not sub.is_dir() or sub.name.startswith("."):
                    continue
                for candidate_dir in [sub, *(p for p in sub.iterdir() if p.is_dir())] if sub.name in ("v2_data", "surface_model_windows") else [sub]:
                    try:
                        n_npz = sum(
                            1
                            for f in os.scandir(candidate_dir)
                            if f.is_file() and f.name.endswith(".npz") and f.name.lower().startswith(scroll_low + "_")
                        )
                        if n_npz > 0:
                            packed_pools.append({"dir": str(candidate_dir), "n_windows": n_npz})
                    except OSError:
                        pass

    # 3. Check user-supplied --seed-dir (plus ~/spiral-studio if it exists)
    search_roots: List[Path] = []
    for sd in seed_dirs or ():
        p = Path(sd).expanduser()
        if p.exists():
            search_roots.append(p)
    default_spiral = Path.home() / "spiral-studio"
    if default_spiral.is_dir() and default_spiral not in search_roots:
        search_roots.append(default_spiral)

    tifxyz_dirs: List[str] = []
    obj_files: List[str] = []
    for root in search_roots:
        # Bounded depth walk (max depth 4) so discovery stays fast
        root_depth = len(root.parts)
        for dirpath, dirnames, filenames in os.walk(root):
            cur = Path(dirpath)
            depth = len(cur.parts) - root_depth
            if depth > 4:
                dirnames[:] = []
                continue
            # Check if this directory is itself a .tifxyz surface
            if "x.tif" in filenames and "y.tif" in filenames and "z.tif" in filenames:
                if _matches_scroll(str(cur)) or root in [Path(x).expanduser() for x in (seed_dirs or ())]:
                    tifxyz_dirs.append(str(cur))
                dirnames[:] = []
                continue
            for fn in filenames:
                if fn.endswith(".obj") and (_matches_scroll(fn) or _matches_scroll(dirpath)):
                    obj_files.append(str(cur / fn))

    return {
        "atlas_15k_meta_dir": str(atlas_meta_dir) if atlas_meta_dir else None,
        "atlas_15k_patches": atlas_patches,
        "packed_npz_pools": packed_pools,
        "seed_tifxyz_dirs": sorted(tifxyz_dirs),
        "seed_obj_files": sorted(obj_files),
        "n_seed_tifxyz": len(tifxyz_dirs),
        "n_seed_obj": len(obj_files),
        "has_any_gt_or_seeds": bool(atlas_patches > 0 or packed_pools or tifxyz_dirs or obj_files),
    }


def build_scroll_config(
    ct_url: str,
    *,
    scroll: Optional[str] = None,
    voxel_um: Optional[float] = None,
    umbilicus_xy: Optional[Tuple[float, float]] = None,
    bbox_zyx: Optional[Sequence[int]] = None,
    seed_dirs: Optional[Sequence[str | Path]] = None,
    datasets_root: Optional[str | Path] = None,
    air_thr: int = 20,
    pad_vx: int = 128,
    workers: int = 16,
    skip_coarse_scan: bool = False,
) -> Dict[str, Any]:
    """Build a complete, self-contained scroll configuration dictionary."""
    meta = detect_zarr_metadata(ct_url, voxel_um_override=voxel_um)
    scroll_id = _normalize_scroll_name(scroll) if scroll else infer_scroll_id_from_url(meta.ct_url)
    vol_id = infer_volume_id_from_url(meta.ct_url)

    geom = estimate_scroll_geometry(
        meta,
        air_thr=air_thr,
        pad_vx=pad_vx,
        workers=workers,
        umbilicus_override=umbilicus_xy,
        bbox_override=bbox_zyx,
        skip_coarse_scan=skip_coarse_scan,
    )
    seeds = discover_seed_surfaces(
        scroll_id,
        seed_dirs=seed_dirs,
        datasets_root=datasets_root,
    )

    return {
        "schema_version": 1,
        "scroll": scroll_id,
        "volume_id": vol_id,
        "ct_url": meta.ct_url,
        "group_url": meta.group_url,
        "level_name": meta.level_name,
        "vol_shape_zyx": list(meta.shape_zyx),
        "chunks_zyx": list(meta.chunks_zyx),
        "dtype": meta.dtype,
        "dimension_separator": meta.dimension_separator,
        "zarr_format": meta.zarr_format,
        "voxel_um": meta.voxel_um,
        "voxel_um_source": meta.voxel_um_source,
        "multiscale_levels": meta.multiscale_levels,
        "geometry": geom,
        "seeds": seeds,
    }


def parse_umbilicus_arg(raw: Optional[str]) -> Optional[Tuple[float, float]]:
    if not raw:
        return None
    parts = [p.strip() for p in re.split(r"[,:\s]+", raw.strip()) if p.strip()]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"Expected --umbilicus X,Y, got {raw!r}")
    return (float(parts[0]), float(parts[1]))


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ct-url", required=True, help="CT Zarr URL (HTTP/S3) or local Zarr path")
    ap.add_argument("--scroll", default=None, help="Optional scroll name (auto-parsed from URL if omitted)")
    ap.add_argument("--voxel-um", type=float, default=None, help="Optional physical voxel size override in microns")
    ap.add_argument("--umbilicus", default=None, help="Optional umbilicus X,Y override in L0 voxels (e.g. 3850,4150)")
    ap.add_argument("--bbox", type=int, nargs=6, default=None, help="Optional bbox override: z0 z1 y0 y1 x0 x1")
    ap.add_argument("--seed-dir", action="append", default=[], help="Optional seed surface directory (repeatable)")
    ap.add_argument("--datasets-root", default=None, help="Optional datasets root for ATLAS-15k/packed pool discovery")
    ap.add_argument("--air-thr", type=int, default=20, help="Non-air CT threshold (uint8 scale, default 20)")
    ap.add_argument("--pad-vx", type=int, default=128, help="Papyrus bbox padding in L0 voxels (default 128)")
    ap.add_argument("--workers", type=int, default=16, help="Parallel chunk fetch threads")
    ap.add_argument("--skip-coarse-scan", action="store_true", help="Skip coarse CT scan (use full volume bounds)")
    ap.add_argument("--out", default=None, help="Optional output JSON path")
    args = ap.parse_args(argv)

    cfg = build_scroll_config(
        args.ct_url,
        scroll=args.scroll,
        voxel_um=args.voxel_um,
        umbilicus_xy=parse_umbilicus_arg(args.umbilicus),
        bbox_zyx=args.bbox,
        seed_dirs=args.seed_dir,
        datasets_root=args.datasets_root,
        air_thr=args.air_thr,
        pad_vx=args.pad_vx,
        workers=args.workers,
        skip_coarse_scan=args.skip_coarse_scan,
    )
    txt = json.dumps(cfg, indent=2)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(txt + "\n", encoding="utf-8")
        print(f"[scroll_config] Wrote {out_p}", flush=True)
    else:
        print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
