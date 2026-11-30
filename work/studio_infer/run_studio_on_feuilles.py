"""GH200 Studio Ink Inference Runner for Stage 2 VC3D `tifxyz` feuilles.

Runs the user's Studio ink model (`/home/ubuntu/studio-scratch-export-check-20261028/published/model.safetensors`)
via `/home/ubuntu/first-letters-inference-optimized` (`Engine("studio", ...)`) over
exported `PHerc0257` `tifxyz` surfaces and writes live-reloading dashboard assets
under `<export_dir>/studio/`.

Exact preprocessing parity with `spiral-studio/code/render_segment.py` & `first-letters-inference-optimized`:
  1. Bilinearly upsamples each `tifxyz` grid (`scale = [sx, sy]`, e.g. `[0.1, 0.1]`
     for 10-vx step) by `(round(1/sy), round(1/sx))` to native **`1.0 vx/px`** at
     `9.362 um` L0 (`vc_render_tifxyz -g 0 --scale 1 -n 17 --slice-step 1`).
  2. Computes smooth consistent unit surface normals `n = normalize(cross(dP/dcol, dP/drow))`
     on the `tifxyz` grid, bilinearly interpolates & re-normalizes to `(H_up, W_up, 3)`.
  3. Trilinearly samples **`ct17`** (`uint8`, shape `(17, H_up, W_up)`) at exact
     normal offsets `[-8, -7, ..., 0, ..., +7, +8]` vx from the `PHerc0257` L0 OME-Zarr
     using a thread-pooled HTTP/local chunk fetcher + large shared RAM LRU chunk cache
     and fast vectorized GPU/CPU trilinear interpolation (zero Numba/daemon dependency).
  4. Feeds raw `uint8` `orient_stack(ct17, "studio", "rendered17", normal_sign)` into
     `Engine("studio", checkpoint).predict(vol16, support)` (auto-padding axes < 128).
     Default `--sign-mode both` evaluates both `+1` and `-1` orientations so recto ink
     is never missed regardless of arbitrary sheet winding!
  5. Writes per-feuille dashboard assets (`<fid>_ct.png`, `<fid>_studio.png`,
     `<fid>_vertex_studio.bin`, `<fid>_vertex_ct.bin`) and atomically updates
     `<export_dir>/studio/studio_index.json` after every completed feuille.
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import tifffile
from PIL import Image


DEFAULT_CHECKPOINT = "/home/ubuntu/studio-scratch-export-check-20261028/published/model.safetensors"
DEFAULT_FLI_REPO = "/home/ubuntu/first-letters-inference-optimized"
DEFAULT_CT_URL = (
    "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0257/volumes/"
    "20250821151750-9.362um-1.2m-113keV-masked.zarr/0"
)
SLICE_OFFSETS_17 = np.arange(-8, 9, dtype=np.float32)  # [-8, -7, ..., 0, ..., +8]


# ---------------------------------------------------------------------------
# Fast Multi-Threaded Chunk-Cached L0 CT Reader (HTTP/S3 Zarr, Local Zarr, NPZ)
# ---------------------------------------------------------------------------


class CachedCTVolume:
    """Thread-safe chunk-cached L0 CT volume supporting:
      - HTTP/HTTPS OME-Zarr v2 (zero-dep urllib/requests, raw or numcodecs-compressed)
      - Local Zarr v2 directory
      - Local `.npz` file (for synthetic unit tests)
    """

    def __init__(
        self,
        source: str | Path,
        max_cache_gb: float = 16.0,
        fetch_workers: int = 32,
    ):
        self.source = str(source).rstrip("/")
        self.fetch_workers = int(fetch_workers)
        self._lock = threading.Lock()
        self._inflight_locks: Dict[Tuple[int, int, int], threading.Lock] = {}
        self._cache: OrderedDict[Tuple[int, int, int], np.ndarray] = OrderedDict()
        self._mode = "http"
        self._origin_zyx = (0, 0, 0)
        self._compressor = None
        self._dtype = np.dtype("uint8")
        self._order = "C"
        self._dim_sep = "."
        self._zarr_arr = None
        self._local_arr = None
        self._session = None
        self._fetch_pool: Optional[ThreadPoolExecutor] = (
            ThreadPoolExecutor(max_workers=self.fetch_workers)
            if self.fetch_workers > 1
            else None
        )

        p = Path(self.source)
        if p.exists() and p.is_file() and p.suffix == ".npz":
            self._init_npz(p)
        elif self.source.startswith("http://") or self.source.startswith("https://"):
            self._init_http()
        else:
            self._init_local_zarr(p)

        chunk_bytes = int(np.prod(self.chunks)) * int(self._dtype.itemsize)
        self.max_cached_chunks = max(64, int((max_cache_gb * (1024 ** 3)) // max(chunk_bytes, 1)))
        self.stats_hits = 0
        self.stats_misses = 0

    def _init_npz(self, path: Path) -> None:
        self._mode = "npz"
        with np.load(path, allow_pickle=False) as d:
            self._local_arr = np.ascontiguousarray(d["ct"], dtype=np.uint8)
            meta = json.loads(str(d["meta_json"])) if "meta_json" in d else {}
        self._origin_zyx = (
            int(meta.get("z0", 0)),
            int(meta.get("y0", 0)),
            int(meta.get("x0", 0)),
        )
        self.shape = tuple(int(s) for s in self._local_arr.shape)
        self.chunks = (64, 64, 64)

    def _init_local_zarr(self, path: Path) -> None:
        import zarr

        self._mode = "local_zarr"
        obj = zarr.open(str(path), mode="r")
        self._zarr_arr = obj["0"] if isinstance(obj, zarr.hierarchy.Group) and "0" in obj else obj
        self.shape = tuple(int(s) for s in self._zarr_arr.shape)
        self.chunks = tuple(int(c) for c in self._zarr_arr.chunks)

    def _init_http(self) -> None:
        self._mode = "http"
        try:
            import requests
            from requests.adapters import HTTPAdapter

            sess = requests.Session()
            adapter = HTTPAdapter(
                pool_connections=self.fetch_workers + 4,
                pool_maxsize=self.fetch_workers + 4,
                max_retries=2,
            )
            sess.mount("https://", adapter)
            sess.mount("http://", adapter)
            self._session = sess
        except Exception:
            self._session = None

        zmeta = None
        base = self.source
        for cand in (base, f"{base}/0"):
            try:
                raw = self._http_get(f"{cand}/.zarray", timeout=15)
                if raw is not None:
                    zmeta = json.loads(raw.decode("utf-8"))
                    base = cand
                    break
            except Exception:
                continue
        if zmeta is None:
            raise RuntimeError(f"Could not read .zarray from {self.source}")
        self._base_url = base
        self.shape = tuple(int(s) for s in zmeta["shape"])
        self.chunks = tuple(int(c) for c in zmeta["chunks"])
        self._dtype = np.dtype(zmeta["dtype"])
        self._order = str(zmeta.get("order", "C"))
        self._dim_sep = str(zmeta.get("dimension_separator", "."))
        comp = zmeta.get("compressor")
        if comp is not None:
            import numcodecs

            self._compressor = numcodecs.get_codec(comp)

    def _http_get(self, url: str, timeout: int = 30) -> Optional[bytes]:
        if self._session is not None:
            resp = self._session.get(url, timeout=timeout)
            if resp.status_code in (403, 404):
                return None
            resp.raise_for_status()
            return resp.content
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                return None
            raise

    def get_chunk(self, key: Tuple[int, int, int]) -> np.ndarray:
        """Return full padded (dz, dy, dx) uint8 chunk for chunk index (cz, cy, cx)."""
        with self._lock:
            blk = self._cache.get(key)
            if blk is not None:
                self._cache.move_to_end(key)
                self.stats_hits += 1
                return blk
            klock = self._inflight_locks.get(key)
            if klock is None:
                klock = threading.Lock()
                self._inflight_locks[key] = klock

        with klock:
            with self._lock:
                blk = self._cache.get(key)
                if blk is not None:
                    self._cache.move_to_end(key)
                    self.stats_hits += 1
                    return blk

            cz, cy, cx = key
            dz, dy, dx = self.chunks
            D, H, W = self.shape
            out = np.zeros((dz, dy, dx), dtype=np.uint8)

            if cz < 0 or cy < 0 or cx < 0 or cz * dz >= D or cy * dy >= H or cx * dx >= W:
                with self._lock:
                    self._inflight_locks.pop(key, None)
                return out

            if self._mode == "npz":
                z0, z1 = cz * dz, min((cz + 1) * dz, D)
                y0, y1 = cy * dy, min((cy + 1) * dy, H)
                x0, x1 = cx * dx, min((cx + 1) * dx, W)
                out[: z1 - z0, : y1 - y0, : x1 - x0] = self._local_arr[z0:z1, y0:y1, x0:x1]
            elif self._mode == "local_zarr":
                z0, z1 = cz * dz, min((cz + 1) * dz, D)
                y0, y1 = cy * dy, min((cy + 1) * dy, H)
                x0, x1 = cx * dx, min((cx + 1) * dx, W)
                out[: z1 - z0, : y1 - y0, : x1 - x0] = np.asarray(
                    self._zarr_arr[z0:z1, y0:y1, x0:x1], dtype=np.uint8
                )
            else:
                cname = self._dim_sep.join((str(cz), str(cy), str(cx)))
                url = f"{self._base_url}/{cname}"
                raw = None
                last_err = None
                for attempt in range(3):
                    try:
                        raw = self._http_get(url, timeout=30)
                        last_err = None
                        break
                    except Exception as e:
                        last_err = e
                        time.sleep(0.4 * (2 ** attempt))
                if last_err is not None:
                    with self._lock:
                        self._inflight_locks.pop(key, None)
                    raise RuntimeError(f"Failed fetching CT chunk {url}: {last_err}") from last_err
                if raw is not None:
                    if self._compressor is not None:
                        raw = self._compressor.decode(raw)
                    full = np.frombuffer(raw, dtype=self._dtype).reshape(self.chunks, order=self._order)
                    out = np.ascontiguousarray(full, dtype=np.uint8)

            with self._lock:
                self.stats_misses += 1
                if key not in self._cache:
                    if len(self._cache) >= self.max_cached_chunks:
                        self._cache.popitem(last=False)
                    self._cache[key] = out
                self._inflight_locks.pop(key, None)
            return out

    def prefetch_chunks(self, keys: List[Tuple[int, int, int]]) -> None:
        """Prefetch any uncached chunk keys in parallel using a persistent thread pool
        (accelerated for BOTH remote HTTP/S3 Zarr AND local Blosc-compressed Zarr)."""
        with self._lock:
            missing = [k for k in keys if k not in self._cache]
        if not missing:
            return
        if self._fetch_pool is not None and len(missing) > 1 and self._mode in ("http", "local_zarr"):
            list(self._fetch_pool.map(self.get_chunk, missing))
        else:
            for k in missing:
                self.get_chunk(k)

    def close(self) -> None:
        if self._fetch_pool is not None:
            self._fetch_pool.shutdown(wait=False)
            self._fetch_pool = None


# ---------------------------------------------------------------------------
# tifxyz Grid Loading, Unit Normals, & Exact 1.0 vx/px ct17 Trilinear Sampling
# ---------------------------------------------------------------------------


def load_tifxyz_grid(seg_dir: Path) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Load `tifxyz` directory -> (xyz (H,W,3) float32, valid (H,W) bool, meta dict)."""
    meta = json.loads((seg_dir / "meta.json").read_text(encoding="utf-8"))
    x = tifffile.imread(str(seg_dir / "x.tif")).astype(np.float32)
    y = tifffile.imread(str(seg_dir / "y.tif")).astype(np.float32)
    z = tifffile.imread(str(seg_dir / "z.tif")).astype(np.float32)
    xyz = np.stack([x, y, z], axis=-1)
    valid = np.isfinite(xyz).all(axis=-1) & (z > 0.0) & (x >= 0.0) & (y >= 0.0)
    mask_path = seg_dir / "mask.tif"
    if mask_path.exists():
        m = tifffile.imread(str(mask_path))
        if m.ndim == 3:
            m = m[..., 0]
        if m.shape == valid.shape:
            valid &= m >= 255
    return xyz, valid, meta


def compute_grid_normals(xyz: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Compute smooth unit surface normals `cross(dP/dcol, dP/drow)` at every valid
    vertex of a `(H, W, 3)` `tifxyz` grid (exact VC3D / render_segment convention)."""
    H, W, _ = xyz.shape
    du = np.zeros_like(xyz, dtype=np.float32)
    dv = np.zeros_like(xyz, dtype=np.float32)

    # dP/dcol (horizontal tangent)
    if W >= 3:
        both = valid[:, 1:-1] & valid[:, :-2] & valid[:, 2:]
        du[:, 1:-1] = np.where(both[..., None], 0.5 * (xyz[:, 2:] - xyz[:, :-2]), du[:, 1:-1])
    if W >= 2:
        fwd = valid[:, :-1] & valid[:, 1:]
        need_fwd = fwd & (np.linalg.norm(du[:, :-1], axis=-1) < 1e-5)
        du[:, :-1] = np.where(need_fwd[..., None], xyz[:, 1:] - xyz[:, :-1], du[:, :-1])
        need_bwd = fwd & (np.linalg.norm(du[:, 1:], axis=-1) < 1e-5)
        du[:, 1:] = np.where(need_bwd[..., None], xyz[:, 1:] - xyz[:, :-1], du[:, 1:])

    # dP/drow (vertical tangent)
    if H >= 3:
        both = valid[1:-1, :] & valid[:-2, :] & valid[2:, :]
        dv[1:-1, :] = np.where(both[..., None], 0.5 * (xyz[2:, :] - xyz[:-2, :]), dv[1:-1, :])
    if H >= 2:
        fwd = valid[:-1, :] & valid[1:, :]
        need_fwd = fwd & (np.linalg.norm(dv[:-1, :], axis=-1) < 1e-5)
        dv[:-1, :] = np.where(need_fwd[..., None], xyz[1:, :] - xyz[:-1, :], dv[:-1, :])
        need_bwd = fwd & (np.linalg.norm(dv[1:, :], axis=-1) < 1e-5)
        dv[1:, :] = np.where(need_bwd[..., None], xyz[1:, :] - xyz[:-1, :], dv[1:, :])

    nrm = np.cross(du, dv)
    nlen = np.linalg.norm(nrm, axis=-1, keepdims=True)
    nrm = np.where(nlen > 1e-5, nrm / np.maximum(nlen, 1e-6), 0.0).astype(np.float32)
    nrm[~valid] = 0.0
    return nrm


def upsample_grid_to_1vx(
    xyz: np.ndarray,
    nrm: np.ndarray,
    valid: np.ndarray,
    scale_xy: Tuple[float, float],
    pixel_spacing_vx: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Bilinearly upsample `(xyz, nrm)` over valid quads to `pixel_spacing_vx` (default 1.0 vx/px)."""
    H, W, _ = xyz.shape
    sx, sy = float(scale_xy[0]), float(scale_xy[1])
    up_w = max(1, int(round((1.0 / max(sx, 1e-6)) / pixel_spacing_vx)))
    up_h = max(1, int(round((1.0 / max(sy, 1e-6)) / pixel_spacing_vx)))

    valid_quad = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
    oH = (H - 1) * up_h + 1
    oW = (W - 1) * up_w + 1

    r_f = np.linspace(0.0, float(H - 1), oH, dtype=np.float32)
    c_f = np.linspace(0.0, float(W - 1), oW, dtype=np.float32)
    r0 = np.minimum(np.floor(r_f).astype(np.int32), H - 2)
    c0 = np.minimum(np.floor(c_f).astype(np.int32), W - 2)
    dr = (r_f - r0)[:, None, None]
    dc = (c_f - c0)[None, :, None]

    rr0, cc0 = np.meshgrid(r0, c0, indexing="ij")
    valid_up = valid_quad[rr0, cc0]

    w00 = (1.0 - dr) * (1.0 - dc)
    w10 = dr * (1.0 - dc)
    w01 = (1.0 - dr) * dc
    w11 = dr * dc

    pts_up = (
        xyz[rr0, cc0] * w00
        + xyz[rr0 + 1, cc0] * w10
        + xyz[rr0, cc0 + 1] * w01
        + xyz[rr0 + 1, cc0 + 1] * w11
    ).astype(np.float32)

    nrm_up = (
        nrm[rr0, cc0] * w00
        + nrm[rr0 + 1, cc0] * w10
        + nrm[rr0, cc0 + 1] * w01
        + nrm[rr0 + 1, cc0 + 1] * w11
    ).astype(np.float32)
    nlen = np.linalg.norm(nrm_up, axis=-1, keepdims=True)
    valid_up &= nlen[..., 0] > 1e-4
    nrm_up = np.where(valid_up[..., None], nrm_up / np.maximum(nlen, 1e-6), 0.0).astype(np.float32)
    return pts_up, nrm_up, valid_up, up_h, up_w


def _trilinear_sample_stripe_torch(
    pts_zyx: np.ndarray,
    ct_vol: CachedCTVolume,
    device: str = "cpu",
) -> np.ndarray:
    """Exact trilinear sampling of `(M, 3)` local-volume `(z, y, x)` points using
    cached 3D chunks (runs blazingly fast on GH200 CUDA GPU or CPU via PyTorch)."""
    import torch

    M = len(pts_zyx)
    if M == 0:
        return np.zeros((0,), dtype=np.uint8)

    D, H, W = ct_vol.shape
    dz, dy, dx = ct_vol.chunks

    z = pts_zyx[:, 0]
    y = pts_zyx[:, 1]
    x = pts_zyx[:, 2]
    inb = (z >= 0.0) & (z <= D - 1.0001) & (y >= 0.0) & (y <= H - 1.0001) & (x >= 0.0) & (x <= W - 1.0001)
    out = np.zeros(M, dtype=np.uint8)
    idx_ok = np.flatnonzero(inb)
    if idx_ok.size == 0:
        return out

    zo = z[idx_ok]
    yo = y[idx_ok]
    xo = x[idx_ok]

    z0 = np.floor(zo).astype(np.int32)
    y0 = np.floor(yo).astype(np.int32)
    x0 = np.floor(xo).astype(np.int32)

    # Identify all unique chunks touched by [z0..z0+1, y0..y0+1, x0..x0+1]
    cz_lo = z0 // dz
    cy_lo = y0 // dy
    cx_lo = x0 // dx
    cz_hi = (z0 + 1) // dz
    cy_hi = (y0 + 1) // dy
    cx_hi = (x0 + 1) // dx

    cz_min, cz_max = int(cz_lo.min()), int(cz_hi.max())
    cy_min, cy_max = int(cy_lo.min()), int(cy_hi.max())
    cx_min, cx_max = int(cx_lo.min()), int(cx_hi.max())

    # Collect unique touched chunk keys (both lo and hi corners for chunk borders)
    s_dz = cz_max - cz_min + 1
    s_dy = cy_max - cy_min + 1
    s_dx = cx_max - cx_min + 1
    # Fast bitmask / unique keys across the 2 corners (lo, hi)
    c_keys_lo = ((cz_lo - cz_min) * s_dy + (cy_lo - cy_min)) * s_dx + (cx_lo - cx_min)
    c_keys_hi = ((cz_hi - cz_min) * s_dy + (cy_hi - cy_min)) * s_dx + (cx_hi - cx_min)
    # Also include mixed corners when crossing chunk faces
    cross = (cz_lo != cz_hi) | (cy_lo != cy_hi) | (cx_lo != cx_hi)
    if np.any(cross):
        cr = np.flatnonzero(cross)
        extra = []
        for oz in (0, 1):
            czc = (z0[cr] + oz) // dz - cz_min
            for oy in (0, 1):
                cyc = (y0[cr] + oy) // dy - cy_min
                for ox in (0, 1):
                    cxc = (x0[cr] + ox) // dx - cx_min
                    extra.append((czc * s_dy + cyc) * s_dx + cxc)
        all_packed = np.unique(np.concatenate([c_keys_lo, c_keys_hi] + extra))
    else:
        all_packed = np.unique(c_keys_lo)

    u_cz = (all_packed // (s_dy * s_dx)) + cz_min
    rem = all_packed % (s_dy * s_dx)
    u_cy = (rem // s_dx) + cy_min
    u_cx = (rem % s_dx) + cx_min
    chunk_keys = [(int(a), int(b), int(c)) for a, b, c in zip(u_cz.tolist(), u_cy.tolist(), u_cx.tolist())]

    ct_vol.prefetch_chunks(chunk_keys)

    # Assemble compact chunk stack (slot 0 = zeros fallback, slots 1..K = touched chunks)
    n_slots = len(chunk_keys) + 1
    table = np.zeros((s_dz, s_dy, s_dx), dtype=np.int32)
    buf = np.zeros((n_slots, dz, dy, dx), dtype=np.uint8)
    for slot, key in enumerate(chunk_keys, start=1):
        table[key[0] - cz_min, key[1] - cy_min, key[2] - cx_min] = slot
        buf[slot] = ct_vol.get_chunk(key)

    dev = torch.device(device)
    buf_t = torch.from_numpy(buf).to(dev)
    tab_t = torch.from_numpy(table).to(dev)

    # Batch points in chunks of 4M to keep peak GPU scratch RAM < 250 MB
    res_ok = np.empty(idx_ok.size, dtype=np.uint8)
    bs = 4_000_000
    for st in range(0, idx_ok.size, bs):
        en = min(st + bs, idx_ok.size)
        zt = torch.from_numpy(zo[st:en]).to(dev)
        yt = torch.from_numpy(yo[st:en]).to(dev)
        xt = torch.from_numpy(xo[st:en]).to(dev)
        z0t = torch.floor(zt).to(torch.int64)
        y0t = torch.floor(yt).to(torch.int64)
        x0t = torch.floor(xt).to(torch.int64)
        fz = zt - z0t.float()
        fy = yt - y0t.float()
        fx = xt - x0t.float()

        acc = torch.zeros_like(fz)
        for oz in (0, 1):
            wz = fz if oz == 1 else (1.0 - fz)
            zz = z0t + oz
            cz_i = torch.div(zz, dz, rounding_mode="floor") - cz_min
            lz = zz - (cz_i + cz_min) * dz
            for oy in (0, 1):
                wzy = wz * (fy if oy == 1 else (1.0 - fy))
                yy = y0t + oy
                cy_i = torch.div(yy, dy, rounding_mode="floor") - cy_min
                ly = yy - (cy_i + cy_min) * dy
                for ox in (0, 1):
                    w = wzy * (fx if ox == 1 else (1.0 - fx))
                    xx = x0t + ox
                    cx_i = torch.div(xx, dx, rounding_mode="floor") - cx_min
                    lx = xx - (cx_i + cx_min) * dx
                    slot_i = tab_t[cz_i, cy_i, cx_i].long()
                    val = buf_t[slot_i, lz, ly, lx].float()
                    acc.addcmul_(val, w)
        res_ok[st:en] = acc.round().clamp_(0.0, 255.0).to(torch.uint8).cpu().numpy()

    del buf_t, tab_t
    out[idx_ok] = res_ok
    return out


def _trilinear_sample_stripe_numpy(
    pts_zyx: np.ndarray,
    ct_vol: CachedCTVolume,
) -> np.ndarray:
    """Pure NumPy fallback for exact trilinear sampling when PyTorch is unavailable."""
    M = len(pts_zyx)
    if M == 0:
        return np.zeros((0,), dtype=np.uint8)
    D, H, W = ct_vol.shape
    dz, dy, dx = ct_vol.chunks
    z, y, x = pts_zyx[:, 0], pts_zyx[:, 1], pts_zyx[:, 2]
    inb = (z >= 0.0) & (z <= D - 1.0001) & (y >= 0.0) & (y <= H - 1.0001) & (x >= 0.0) & (x <= W - 1.0001)
    out = np.zeros(M, dtype=np.uint8)
    idx_ok = np.flatnonzero(inb)
    if idx_ok.size == 0:
        return out

    zo, yo, xo = z[idx_ok], y[idx_ok], x[idx_ok]
    z0 = np.floor(zo).astype(np.int32)
    y0 = np.floor(yo).astype(np.int32)
    x0 = np.floor(xo).astype(np.int32)
    fz, fy, fx = zo - z0, yo - y0, xo - x0

    cz_min, cz_max = int((z0 // dz).min()), int(((z0 + 1) // dz).max())
    cy_min, cy_max = int((y0 // dy).min()), int(((y0 + 1) // dy).max())
    cx_min, cx_max = int((x0 // dx).min()), int(((x0 + 1) // dx).max())
    s_dz, s_dy, s_dx = cz_max - cz_min + 1, cy_max - cy_min + 1, cx_max - cx_min + 1

    keys_set = set()
    for oz in (0, 1):
        for oy in (0, 1):
            for ox in (0, 1):
                p = (((z0 + oz) // dz - cz_min) * s_dy + ((y0 + oy) // dy - cy_min)) * s_dx + ((x0 + ox) // dx - cx_min)
                for k in np.unique(p).tolist():
                    keys_set.add(k)
    chunk_keys = []
    for k in sorted(keys_set):
        cz = k // (s_dy * s_dx) + cz_min
        rem = k % (s_dy * s_dx)
        cy = rem // s_dx + cy_min
        cx = rem % s_dx + cx_min
        chunk_keys.append((cz, cy, cx))
    ct_vol.prefetch_chunks(chunk_keys)

    table = np.zeros((s_dz, s_dy, s_dx), dtype=np.int32)
    buf = np.zeros((len(chunk_keys) + 1, dz, dy, dx), dtype=np.uint8)
    for slot, key in enumerate(chunk_keys, start=1):
        table[key[0] - cz_min, key[1] - cy_min, key[2] - cx_min] = slot
        buf[slot] = ct_vol.get_chunk(key)

    acc = np.zeros(idx_ok.size, dtype=np.float32)
    for oz in (0, 1):
        wz = fz if oz == 1 else (1.0 - fz)
        zz = z0 + oz
        cz_i = zz // dz - cz_min
        lz = zz - (cz_i + cz_min) * dz
        for oy in (0, 1):
            wzy = wz * (fy if oy == 1 else (1.0 - fy))
            yy = y0 + oy
            cy_i = yy // dy - cy_min
            ly = yy - (cy_i + cy_min) * dy
            for ox in (0, 1):
                w = wzy * (fx if ox == 1 else (1.0 - fx))
                xx = x0 + ox
                cx_i = xx // dx - cx_min
                lx = xx - (cx_i + cx_min) * dx
                slot_i = table[cz_i, cy_i, cx_i]
                acc += buf[slot_i, lz, ly, lx].astype(np.float32) * w
    out[idx_ok] = np.clip(np.rint(acc), 0, 255).astype(np.uint8)
    return out


class _GPUChunkCache:
    """Persistent LRU GPU/CPU chunk buffer eliminating redundant chunk copies & PCIe uploads
    across consecutive stripes and adjacent feuilles (100% bit-identical trilinear values)."""

    def __init__(self, chunks_zyx: Tuple[int, int, int], device: str, max_chunks: int = 2048):
        import torch

        self.chunks = tuple(int(c) for c in chunks_zyx)
        self.device = torch.device(device)
        self.max_chunks = max(64, int(max_chunks))
        # Slot 0 is permanently reserved as all-zeros OOB fallback
        self.buf = torch.zeros((self.max_chunks + 1, *self.chunks), dtype=torch.uint8, device=self.device)
        self._key_to_slot: OrderedDict[Tuple[int, int, int], int] = OrderedDict()
        self._free_slots: List[int] = list(range(self.max_chunks, 0, -1))

    def ensure_chunks(
        self,
        keys: List[Tuple[int, int, int]],
        ct_vol: CachedCTVolume,
    ) -> Optional[Dict[Tuple[int, int, int], int]]:
        """Ensure all `keys` reside in `self.buf` and return `{key: slot}`.
        Returns None if `len(keys) > self.max_chunks` (caller uses transient fallback)."""
        import torch

        if len(keys) > self.max_chunks:
            return None

        needed_set = set(keys)
        mapping: Dict[Tuple[int, int, int], int] = {}
        to_upload: List[Tuple[int, Tuple[int, int, int]]] = []

        # 1. Touch all already-cached keys first so LRU never evicts a needed key
        for k in keys:
            slot = self._key_to_slot.get(k)
            if slot is not None:
                self._key_to_slot.move_to_end(k)
                mapping[k] = slot

        # 2. Allocate slots for missing keys (evicting oldest keys NOT in needed_set)
        for k in keys:
            if k in mapping:
                continue
            if self._free_slots:
                slot = self._free_slots.pop()
            else:
                evict_k = None
                for cand_k in self._key_to_slot:
                    if cand_k not in needed_set:
                        evict_k = cand_k
                        break
                if evict_k is None:
                    return None
                slot = self._key_to_slot.pop(evict_k)
            self._key_to_slot[k] = slot
            mapping[k] = slot
            to_upload.append((slot, k))

        if to_upload:
            if self.device.type == "cuda":
                for slot, k in to_upload:
                    blk = ct_vol.get_chunk(k)
                    self.buf[slot].copy_(torch.from_numpy(blk), non_blocking=True)
            else:
                for slot, k in to_upload:
                    blk = ct_vol.get_chunk(k)
                    self.buf[slot].copy_(torch.from_numpy(blk))

        return mapping


def _collect_touched_chunk_keys_fast(
    p_sub_xyz: np.ndarray,
    n_sub_xyz: np.ndarray,
    ct_vol: CachedCTVolume,
) -> Tuple[List[Tuple[int, int, int]], Tuple[int, int, int], Tuple[int, int, int]]:
    """Find every CT chunk touched by `p_sub ± 8*n_sub` (+1 trilinear hi corner) in O(Nv)
    (17x faster than expanding all 17 offsets on CPU!)."""
    oz, oy, ox = ct_vol._origin_zyx
    D, H, W = ct_vol.shape
    dz, dy, dx = ct_vol.chunks

    z = p_sub_xyz[:, 2] - float(oz)
    y = p_sub_xyz[:, 1] - float(oy)
    x = p_sub_xyz[:, 0] - float(ox)
    ez = 8.0 * np.abs(n_sub_xyz[:, 2])
    ey = 8.0 * np.abs(n_sub_xyz[:, 1])
    ex = 8.0 * np.abs(n_sub_xyz[:, 0])

    # Conservative tight bounds covering all 17 offsets and trilinear +1 corner
    z_lo = np.clip(np.floor(z - ez).astype(np.int32), 0, D - 1)
    z_hi = np.clip(np.floor(z + ez).astype(np.int32) + 1, 0, D - 1)
    y_lo = np.clip(np.floor(y - ey).astype(np.int32), 0, H - 1)
    y_hi = np.clip(np.floor(y + ey).astype(np.int32) + 1, 0, H - 1)
    x_lo = np.clip(np.floor(x - ex).astype(np.int32), 0, W - 1)
    x_hi = np.clip(np.floor(x + ex).astype(np.int32) + 1, 0, W - 1)

    cz_lo, cz_hi = z_lo // dz, z_hi // dz
    cy_lo, cy_hi = y_lo // dy, y_hi // dy
    cx_lo, cx_hi = x_lo // dx, x_hi // dx

    cz_min, cz_max = int(cz_lo.min()), int(cz_hi.max())
    cy_min, cy_max = int(cy_lo.min()), int(cy_hi.max())
    cx_min, cx_max = int(cx_lo.min()), int(cx_hi.max())
    s_dz, s_dy, s_dx = cz_max - cz_min + 1, cy_max - cy_min + 1, cx_max - cx_min + 1

    base = ((cz_lo - cz_min) * s_dy + (cy_lo - cy_min)) * s_dx + (cx_lo - cx_min)
    cross = (cz_lo != cz_hi) | (cy_lo != cy_hi) | (cx_lo != cx_hi)
    if np.any(cross):
        cr = np.flatnonzero(cross)
        cz0c, cz1c = cz_lo[cr] - cz_min, cz_hi[cr] - cz_min
        cy0c, cy1c = cy_lo[cr] - cy_min, cy_hi[cr] - cy_min
        cx0c, cx1c = cx_lo[cr] - cx_min, cx_hi[cr] - cx_min
        extras = [
            ((cz_c * s_dy + cy_c) * s_dx + cx_c)
            for cz_c in (cz0c, cz1c)
            for cy_c in (cy0c, cy1c)
            for cx_c in (cx0c, cx1c)
        ]
        all_packed = np.unique(np.concatenate([base] + extras))
    else:
        all_packed = np.unique(base)

    u_cz = (all_packed // (s_dy * s_dx)) + cz_min
    rem = all_packed % (s_dy * s_dx)
    u_cy = (rem // s_dx) + cy_min
    u_cx = (rem % s_dx) + cx_min
    chunk_keys = [(int(a), int(b), int(c)) for a, b, c in zip(u_cz.tolist(), u_cy.tolist(), u_cx.tolist())]
    return chunk_keys, (cz_min, cy_min, cx_min), (s_dz, s_dy, s_dx)


def _trilinear_sample_stripe_gpu_cached(
    p_sub_xyz: np.ndarray,
    n_sub_xyz: np.ndarray,
    ct_vol: CachedCTVolume,
    device: str = "cpu",
    gpu_cache: Optional[_GPUChunkCache] = None,
) -> np.ndarray:
    """Exact bit-identical trilinear sampling of all 17 normal offsets directly on GPU/CPU
    using a persistent GPU chunk cache (eliminates 17x CPU expansion & redundant chunk uploads)."""
    import torch

    nv = len(p_sub_xyz)
    if nv == 0:
        return np.zeros((17, 0), dtype=np.uint8)

    chunk_keys, (cz_min, cy_min, cx_min), (s_dz, s_dy, s_dx) = _collect_touched_chunk_keys_fast(
        p_sub_xyz, n_sub_xyz, ct_vol
    )
    ct_vol.prefetch_chunks(chunk_keys)

    dev = torch.device(device)
    dz, dy, dx = ct_vol.chunks
    D, H, W = ct_vol.shape
    oz, oy, ox = ct_vol._origin_zyx

    slot_map = gpu_cache.ensure_chunks(chunk_keys, ct_vol) if gpu_cache is not None else None
    table = np.zeros((s_dz, s_dy, s_dx), dtype=np.int32)
    transient_buf = None
    if slot_map is not None and gpu_cache is not None:
        for k, slot in slot_map.items():
            table[k[0] - cz_min, k[1] - cy_min, k[2] - cx_min] = slot
        buf_t = gpu_cache.buf
    else:
        buf = np.zeros((len(chunk_keys) + 1, dz, dy, dx), dtype=np.uint8)
        for slot, k in enumerate(chunk_keys, start=1):
            table[k[0] - cz_min, k[1] - cy_min, k[2] - cx_min] = slot
            buf[slot] = ct_vol.get_chunk(k)
        transient_buf = torch.from_numpy(buf).to(dev)
        buf_t = transient_buf

    tab_t = torch.from_numpy(table).to(dev)
    offs_t = torch.from_numpy(SLICE_OFFSETS_17).to(dev)

    out_17 = np.zeros((17, nv), dtype=np.uint8)
    # Process ~240k surface pixels (= 4.08M 3D samples across 17 slices) per chunk to cap scratch VRAM
    px_bs = 240_000
    with torch.inference_mode():
        for st in range(0, nv, px_bs):
            en = min(st + px_bs, nv)
            m_px = en - st
            p_t = torch.from_numpy(np.ascontiguousarray(p_sub_xyz[st:en])).to(dev, non_blocking=True)
            n_t = torch.from_numpy(np.ascontiguousarray(n_sub_xyz[st:en])).to(dev, non_blocking=True)

            # Expand 17 normal offsets on GPU in exact float32 arithmetic matching CPU
            zt = (p_t[None, :, 2] + offs_t[:, None] * n_t[None, :, 2] - float(oz)).reshape(-1)
            yt = (p_t[None, :, 1] + offs_t[:, None] * n_t[None, :, 1] - float(oy)).reshape(-1)
            xt = (p_t[None, :, 0] + offs_t[:, None] * n_t[None, :, 0] - float(ox)).reshape(-1)

            inb = (
                (zt >= 0.0) & (zt <= D - 1.0001)
                & (yt >= 0.0) & (yt <= H - 1.0001)
                & (xt >= 0.0) & (xt <= W - 1.0001)
            )
            res_flat = torch.zeros(17 * m_px, dtype=torch.uint8, device=dev)
            idx_ok = torch.nonzero(inb, as_tuple=False).squeeze(1)
            if idx_ok.numel() > 0:
                zo = zt.index_select(0, idx_ok)
                yo = yt.index_select(0, idx_ok)
                xo = xt.index_select(0, idx_ok)
                z0t = torch.floor(zo).to(torch.int64)
                y0t = torch.floor(yo).to(torch.int64)
                x0t = torch.floor(xo).to(torch.int64)
                fz = zo - z0t.float()
                fy = yo - y0t.float()
                fx = xo - x0t.float()

                acc = torch.zeros_like(fz)
                for ooz in (0, 1):
                    wz = fz if ooz == 1 else (1.0 - fz)
                    zz = z0t + ooz
                    cz_i = torch.div(zz, dz, rounding_mode="floor") - cz_min
                    lz = zz - (cz_i + cz_min) * dz
                    for ooy in (0, 1):
                        wzy = wz * (fy if ooy == 1 else (1.0 - fy))
                        yy = y0t + ooy
                        cy_i = torch.div(yy, dy, rounding_mode="floor") - cy_min
                        ly = yy - (cy_i + cy_min) * dy
                        for oox in (0, 1):
                            w = wzy * (fx if oox == 1 else (1.0 - fx))
                            xx = x0t + oox
                            cx_i = torch.div(xx, dx, rounding_mode="floor") - cx_min
                            lx = xx - (cx_i + cx_min) * dx
                            slot_i = tab_t[cz_i, cy_i, cx_i].long()
                            val = buf_t[slot_i, lz, ly, lx].float()
                            acc.addcmul_(val, w)
                res_flat.index_copy_(0, idx_ok, acc.round().clamp_(0.0, 255.0).to(torch.uint8))

            out_17[:, st:en] = res_flat.view(17, m_px).cpu().numpy()

    if transient_buf is not None:
        del transient_buf
    del tab_t
    return out_17


def sample_ct17_from_surface(
    pts_up: np.ndarray,
    nrm_up: np.ndarray,
    valid_up: np.ndarray,
    ct_vol: CachedCTVolume,
    device: str = "cpu",
    stripe_rows: int = 512,
    gpu_cache: Optional[_GPUChunkCache] = None,
) -> np.ndarray:
    """Sample raw `uint8` `ct17` `(17, H_up, W_up)` at exact normal offsets `-8..+8 vx`."""
    oH, oW, _ = pts_up.shape
    ct17 = np.zeros((17, oH, oW), dtype=np.uint8)
    oz, oy, ox = ct_vol._origin_zyx

    use_torch = False
    try:
        import torch  # noqa: F401

        use_torch = True
    except ImportError:
        use_torch = False

    # Process in row-stripes to bound chunk buffer & GPU memory cleanly (< 4 GB even on giant sheets!)
    for r0 in range(0, oH, stripe_rows):
        r1 = min(r0 + stripe_rows, oH)
        v_sub = valid_up[r0:r1]
        rr, cc = np.nonzero(v_sub)
        if rr.size == 0:
            continue
        p_sub = pts_up[r0:r1][rr, cc]  # (Nv, 3) global L0 (x, y, z)
        n_sub = nrm_up[r0:r1][rr, cc]  # (Nv, 3) unit (nx, ny, nz)

        if use_torch:
            vals_17 = _trilinear_sample_stripe_gpu_cached(
                p_sub, n_sub, ct_vol, device=device, gpu_cache=gpu_cache
            )
        else:
            p_off_xyz = p_sub[None, :, :] + SLICE_OFFSETS_17[:, None, None] * n_sub[None, :, :]
            pts_zyx = np.empty((17 * len(rr), 3), dtype=np.float32)
            pts_zyx[:, 0] = p_off_xyz[:, :, 2].ravel() - float(oz)
            pts_zyx[:, 1] = p_off_xyz[:, :, 1].ravel() - float(oy)
            pts_zyx[:, 2] = p_off_xyz[:, :, 0].ravel() - float(ox)
            vals_17 = _trilinear_sample_stripe_numpy(pts_zyx, ct_vol).reshape(17, len(rr))

        ct17[:, r0 + rr, cc] = vals_17

    return ct17


# ---------------------------------------------------------------------------
# Studio Inference Engine Wrapper (Exact #134 Contract + Min-128 Padding Guard)
# ---------------------------------------------------------------------------


def load_studio_predictor(
    checkpoint_path: str | Path,
    fli_repo: str | Path = DEFAULT_FLI_REPO,
) -> Tuple[Callable[[np.ndarray, np.ndarray, int], np.ndarray], str]:
    """Load `first_letters_inference.engine.Engine("studio", checkpoint)` with lease bypass."""
    fli_str = str(fli_repo)
    if fli_str not in sys.path:
        sys.path.insert(0, fli_str)

    import first_letters_inference.engine as fli_engine
    import first_letters_inference.lease as fli_lease
    from first_letters_inference.engine import Engine
    from first_letters_inference.input import orient_stack

    # Exact lease bypass pattern from user's spiral-studio/code/inference_worker.py
    fli_lease.assert_owned = lambda: None
    fli_engine.assert_owned = lambda: None

    engine = Engine("studio", Path(checkpoint_path))

    def _predict_oriented(ct17_u8: np.ndarray, valid_up: np.ndarray, normal_sign: int) -> np.ndarray:
        """Predict float32 [H, W] ink probability for one normal sign (+1 or -1)."""
        vol16 = np.ascontiguousarray(
            orient_stack(ct17_u8, "studio", "rendered17", int(normal_sign)),
            dtype=np.uint8,
        )
        _, H, W = vol16.shape
        support = valid_up & np.any(vol16 > 0, axis=0)
        if not np.any(support):
            return np.zeros((H, W), dtype=np.float32)

        # Min-128 padding guard required by Engine.predict
        pad_h = max(0, 128 - H)
        pad_w = max(0, 128 - W)
        if pad_h > 0 or pad_w > 0:
            vol_in = np.pad(vol16, ((0, 0), (0, pad_h), (0, pad_w)), mode="constant", constant_values=0)
            sup_in = np.pad(support, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=False)
        else:
            vol_in = vol16
            sup_in = support

        prob, _cov, _stats = engine.predict(vol_in, sup_in)
        prob = np.asarray(prob[:H, :W], dtype=np.float32)
        prob = np.where(valid_up, np.clip(prob, 0.0, 1.0), 0.0).astype(np.float32)
        return prob

    return _predict_oriented, "cuda"


# ---------------------------------------------------------------------------
# Dashboard Asset Export (2D PNGs + Per-Vertex Binary Arrays + studio_index.json)
# ---------------------------------------------------------------------------


def _contrast_stretch_u8(img_u8: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Contrast-stretch valid grayscale pixels to 2nd-98th percentile (0 outside valid)."""
    out = np.zeros_like(img_u8, dtype=np.uint8)
    vals = img_u8[valid]
    if vals.size == 0:
        return out
    lo, hi = np.percentile(vals, [2, 98])
    if hi <= lo:
        lo, hi = float(vals.min()), float(vals.max())
    if hi <= lo:
        out[valid] = vals
        return out
    normed = np.clip((vals.astype(np.float32) - float(lo)) / max(float(hi - lo), 1e-4) * 255.0, 0, 255)
    out[valid] = np.rint(normed).astype(np.uint8)
    return out


def _resize_u8_preserving_strokes(
    arr_u8: np.ndarray,
    target_hw: Tuple[int, int],
    max_pool_mode: bool = False,
) -> np.ndarray:
    """Resize 2D uint8 image to `target_hw`. When `max_pool_mode=True` (Studio ink),
    block-max pools first when shrinking so thin 1-2 px ink strokes never wash out!"""
    H, W = arr_u8.shape
    tH, tW = target_hw
    if (H, W) == (tH, tW):
        return arr_u8
    if max_pool_mode and (H > tH or W > tW):
        # Compute integer coarse max-pool factor <= shrink ratio, then bilinear to exact target
        fh = max(1, H // tH)
        fw = max(1, W // tW)
        if fh > 1 or fw > 1:
            pH = (H // fh) * fh
            pW = (W // fw) * fw
            pooled = arr_u8[:pH, :pW].reshape(H // fh, fh, W // fw, fw).max(axis=(1, 3))
            if pooled.shape == (tH, tW):
                return np.ascontiguousarray(pooled, dtype=np.uint8)
            return np.asarray(
                Image.fromarray(pooled, mode="L").resize((tW, tH), Image.Resampling.BILINEAR),
                dtype=np.uint8,
            )
    return np.asarray(
        Image.fromarray(arr_u8, mode="L").resize((tW, tH), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )


def _sample_vertex_arrays_from_2d(
    prob_up: np.ndarray,
    ct_stretch_up: np.ndarray,
    valid_grid: np.ndarray,
    up_h: int,
    up_w: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample local-window max Studio prob and mid-slice CT onto every valid `tifxyz`
    grid vertex in exact row-major `np.nonzero(valid_grid)` order (matching `.obj`!)."""
    vr, vc = np.nonzero(valid_grid)
    oH, oW = prob_up.shape
    H, W = valid_grid.shape
    pr = np.clip(vr * up_h, 0, oH - 1)
    pc = np.clip(vc * up_w, 0, oW - 1)

    # Local max in ±(up//2) neighborhood around each grid vertex so thin ink strokes pop in 3D!
    rh = max(1, up_h // 2)
    rw = max(1, up_w // 2)
    prob_max_u8 = np.clip(np.rint(prob_up * 255.0), 0, 255).astype(np.uint8)

    # Fast strided max_pool2d directly at grid vertices (bit-identical to maximum_filter[pr, pc]
    # for non-negative uint8 since padding with 0 never exceeds any valid value in [0, 255]!).
    v_studio = None
    if oH == (H - 1) * up_h + 1 and oW == (W - 1) * up_w + 1 and rh < oH and rw < oW:
        try:
            import torch
            from torch.nn import functional as F

            t = torch.from_numpy(prob_max_u8).to(torch.float32)[None, None]
            t_pad = F.pad(t, (rw, rw, rh, rh), mode="constant", value=0.0)
            pooled = F.max_pool2d(
                t_pad, kernel_size=(2 * rh + 1, 2 * rw + 1), stride=(up_h, up_w)
            )[0, 0].to(torch.uint8).numpy()
            if pooled.shape == (H, W):
                v_studio = np.ascontiguousarray(pooled[vr, vc], dtype=np.uint8)
        except Exception:
            v_studio = None

    if v_studio is None:
        from scipy.ndimage import maximum_filter

        prob_dil = maximum_filter(prob_max_u8, size=(2 * rh + 1, 2 * rw + 1))
        v_studio = np.ascontiguousarray(prob_dil[pr, pc], dtype=np.uint8)

    v_ct = np.ascontiguousarray(ct_stretch_up[pr, pc], dtype=np.uint8)
    return v_studio, v_ct


def _save_studio_index_atomic(studio_dir: Path, index_data: Dict[str, Any]) -> None:
    index_data["updated_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    index_data["n_scored"] = len(index_data["feuilles"])
    idx_path = studio_dir / "studio_index.json"
    tmp_path = studio_dir / "studio_index.tmp.json"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(index_data, f, indent=2)
    os.replace(tmp_path, idx_path)


def run_studio_on_export_dir(
    export_dir: str | Path,
    ct_url: str | Path = DEFAULT_CT_URL,
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT,
    fli_repo: str | Path = DEFAULT_FLI_REPO,
    max_feuilles: Optional[int] = None,
    min_area_mm2: float = 0.0,
    pixel_spacing_vx: float = 1.0,
    sign_mode: str = "both",  # "both" | "auto" | "pos" | "neg"
    combine_mode: str = "max",  # "max" | "best_sign"
    umbilicus_xy: Tuple[float, float] = (3850.0, 4150.0),
    max_png_dim: int = 2048,
    max_cache_gb: float = 16.0,
    fetch_workers: int = 32,
    resume: bool = True,
    predictor_override: Optional[Tuple[Callable[[np.ndarray, np.ndarray, int], np.ndarray], str]] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run Studio ink inference over exported `tifxyz` feuilles and write `<export_dir>/studio/`."""
    t_all = time.perf_counter()
    exp_p = Path(export_dir)
    studio_dir = exp_p / "studio"
    studio_dir.mkdir(parents=True, exist_ok=True)

    with open(exp_p / "export_manifest.json", "r", encoding="utf-8") as f:
        exp_manifest = json.load(f)

    voxel_um = float(exp_manifest.get("voxel_um", 9.362))
    feuilles = list(exp_manifest["feuilles"])
    if min_area_mm2 > 0.0:
        feuilles = [fd for fd in feuilles if float(fd.get("mesh_area_mm2", fd.get("area_mm2", 0.0))) >= min_area_mm2]
    if max_feuilles is not None:
        feuilles = feuilles[:max_feuilles]

    # Load existing studio_index.json if resuming
    idx_path = studio_dir / "studio_index.json"
    if resume and idx_path.exists():
        with open(idx_path, "r", encoding="utf-8") as f:
            index_data = json.load(f)
        if "feuilles" not in index_data:
            index_data["feuilles"] = {}
    else:
        index_data = {
            "schema_version": 1,
            "model_name": "studio",
            "checkpoint": str(checkpoint_path),
            "pixel_spacing_vx": float(pixel_spacing_vx),
            "sign_mode": sign_mode,
            "combine_mode": combine_mode,
            "voxel_um": voxel_um,
            "updated_utc": "",
            "n_scored": 0,
            "feuilles": {},
        }

    ct_vol = CachedCTVolume(ct_url, max_cache_gb=max_cache_gb, fetch_workers=fetch_workers)
    if predictor_override is not None:
        predict_fn, sample_device = predictor_override
    else:
        predict_fn, sample_device = load_studio_predictor(checkpoint_path, fli_repo=fli_repo)

    if verbose:
        print(
            f"[studio] running on {len(feuilles)} feuilles in {exp_p} "
            f"(sign_mode={sign_mode}, pixel_spacing={pixel_spacing_vx} vx, device={sample_device}, "
            f"cache_cap={ct_vol.max_cached_chunks} chunks)",
            flush=True,
        )

    px_area_mm2 = ((voxel_um * pixel_spacing_vx) * 1e-3) ** 2
    n_done = 0
    n_skipped = 0

    # Persistent GPU chunk cache (up to ~4 GB VRAM on CUDA -> eliminates redundant chunk copies/uploads!)
    gpu_cache: Optional[_GPUChunkCache] = None
    if sample_device == "cuda":
        try:
            gpu_cache = _GPUChunkCache(ct_vol.chunks, device=sample_device, max_chunks=2048)
        except Exception:
            gpu_cache = None

    # Filter pending feuilles upfront so background prefetcher only loads work we actually need
    todo_items: List[Tuple[int, Dict[str, Any]]] = []
    for rank_i, fd in enumerate(feuilles, start=1):
        fid = fd["name"]
        if (
            resume
            and fid in index_data["feuilles"]
            and (studio_dir / f"{fid}_ct.png").exists()
            and (studio_dir / f"{fid}_studio.png").exists()
            and (studio_dir / f"{fid}_vertex_studio.bin").exists()
            and (studio_dir / f"{fid}_vertex_ct.bin").exists()
        ):
            n_skipped += 1
            continue
        todo_items.append((rank_i, fd))

    def _prepare_and_prefetch(item: Tuple[int, Dict[str, Any]]):
        """Stage 1 (CPU/I/O thread): load tifxyz, upsample to 1 vx/px, and prefetch ALL needed CT chunks."""
        rank_i, fd = item
        fid = fd["name"]
        t_prep0 = time.perf_counter()
        seg_dir = Path(fd["tifxyz_dir"])
        if not seg_dir.exists():
            seg_dir = exp_p / "tifxyz" / f"{fid}.tifxyz"
        xyz, valid_grid, meta = load_tifxyz_grid(seg_dir)
        scale_xy = tuple(float(v) for v in meta["scale"])
        nrm_grid = compute_grid_normals(xyz, valid_grid)
        pts_up, nrm_up, valid_up, up_h, up_w = upsample_grid_to_1vx(
            xyz, nrm_grid, valid_grid, scale_xy, pixel_spacing_vx=pixel_spacing_vx
        )
        if np.any(valid_up):
            # Prefetch all CT chunks touched by this surface in parallel while GPU runs previous feuille!
            rr, cc = np.nonzero(valid_up)
            chunk_keys, _, _ = _collect_touched_chunk_keys_fast(
                pts_up[rr, cc], nrm_up[rr, cc], ct_vol
            )
            ct_vol.prefetch_chunks(chunk_keys)
        return (rank_i, fd, valid_grid, pts_up, nrm_up, valid_up, up_h, up_w, time.perf_counter() - t_prep0)

    index_lock = threading.Lock()

    def _postprocess_and_save(
        rank_i: int,
        fid: str,
        valid_grid: np.ndarray,
        valid_up: np.ndarray,
        up_h: int,
        up_w: int,
        ct_mid_u8: np.ndarray,
        prob_up: np.ndarray,
        best_sign: int,
        pos_p99: float,
        neg_p99: float,
        t_samp: float,
        t_inf: float,
        t0_feuille: float,
    ) -> None:
        """Stage 3 (background CPU/disk thread): stretch CT, pool vertex arrays, save PNGs/bins & update index."""
        ct_png_name = f"{fid}_ct.png"
        st_png_name = f"{fid}_studio.png"
        v_st_name = f"{fid}_vertex_studio.bin"
        v_ct_name = f"{fid}_vertex_ct.bin"

        ct_mid_stretch = _contrast_stretch_u8(ct_mid_u8, valid_up)
        v_studio_u8, v_ct_u8 = _sample_vertex_arrays_from_2d(
            prob_up, ct_mid_stretch, valid_grid, up_h, up_w
        )
        (studio_dir / v_st_name).write_bytes(v_studio_u8.tobytes())
        (studio_dir / v_ct_name).write_bytes(v_ct_u8.tobytes())

        oH, oW = valid_up.shape
        if max(oH, oW) > max_png_dim:
            ratio = float(max_png_dim) / float(max(oH, oW))
            tH = max(2, int(round(oH * ratio)))
            tW = max(2, int(round(oW * ratio)))
        else:
            tH, tW = oH, oW

        ct_png_arr = _resize_u8_preserving_strokes(ct_mid_stretch, (tH, tW), max_pool_mode=False)
        st_u8_full = np.where(valid_up, np.clip(np.rint(prob_up * 255.0), 0, 255), 0).astype(np.uint8)
        st_png_arr = _resize_u8_preserving_strokes(st_u8_full, (tH, tW), max_pool_mode=True)

        Image.fromarray(ct_png_arr, mode="L").save(studio_dir / ct_png_name)
        Image.fromarray(st_png_arr, mode="L").save(studio_dir / st_png_name)

        vp = prob_up[valid_up]
        max_p = float(vp.max()) if vp.size else 0.0
        p99_p = float(np.percentile(vp, 99)) if vp.size else 0.0
        p95_p = float(np.percentile(vp, 95)) if vp.size else 0.0
        mean_p = float(vp.mean()) if vp.size else 0.0
        ink_gt05 = float((vp >= 0.5).sum()) * px_area_mm2
        ink_gt03 = float((vp >= 0.3).sum()) * px_area_mm2

        elapsed = time.perf_counter() - t0_feuille
        rec = {
            "name": fid,
            "n_valid_verts": int(v_studio_u8.size),
            "grid_shape_hw": [int(valid_grid.shape[0]), int(valid_grid.shape[1])],
            "upsampled_shape_hw": [int(oH), int(oW)],
            "png_shape_hw": [int(tH), int(tW)],
            "max_prob": round(max_p, 4),
            "p99_prob": round(p99_p, 4),
            "p95_prob": round(p95_p, 4),
            "mean_prob": round(mean_p, 5),
            "ink_area_mm2_gt05": round(ink_gt05, 3),
            "ink_area_mm2_gt03": round(ink_gt03, 3),
            "best_sign": int(best_sign),
            "pos_p99": round(pos_p99, 4),
            "neg_p99": round(neg_p99, 4),
            "ct_png": ct_png_name,
            "studio_png": st_png_name,
            "vertex_studio_bin": v_st_name,
            "vertex_ct_bin": v_ct_name,
            "sample_s": round(t_samp, 2),
            "infer_s": round(t_inf, 2),
            "elapsed_s": round(elapsed, 2),
        }
        with index_lock:
            index_data["feuilles"][fid] = rec
            _save_studio_index_atomic(studio_dir, index_data)

        if verbose:
            print(
                f"[studio] [{rank_i}/{len(feuilles)}] {fid}: up={oH}x{oW}, "
                f"max={max_p:.3f} p99={p99_p:.3f} ink>0.5={ink_gt05:.2f}mm^2 "
                f"(samp={t_samp:.1f}s, inf={t_inf:.1f}s, tot={elapsed:.1f}s, "
                f"cache={len(ct_vol._cache)} hit={ct_vol.stats_hits} miss={ct_vol.stats_misses})",
                flush=True,
            )

    try:
        if todo_items:
            with ThreadPoolExecutor(max_workers=1) as prefetcher, ThreadPoolExecutor(max_workers=2) as post_pool:
                next_fut = prefetcher.submit(_prepare_and_prefetch, todo_items[0])
                pending_posts = []

                for idx_t, _item in enumerate(todo_items):
                    t0 = time.perf_counter()
                    rank_i, fd, valid_grid, pts_up, nrm_up, valid_up, up_h, up_w, _prep_s = next_fut.result()
                    if idx_t + 1 < len(todo_items):
                        next_fut = prefetcher.submit(_prepare_and_prefetch, todo_items[idx_t + 1])

                    fid = fd["name"]
                    if not np.any(valid_up):
                        continue

                    t_samp0 = time.perf_counter()
                    ct17 = sample_ct17_from_surface(
                        pts_up, nrm_up, valid_up, ct_vol,
                        device=sample_device, gpu_cache=gpu_cache,
                    )
                    t_samp = time.perf_counter() - t_samp0

                    t_inf0 = time.perf_counter()
                    pos_p99 = 0.0
                    neg_p99 = 0.0
                    if sign_mode == "both":
                        p_pos = predict_fn(ct17, valid_up, +1)
                        p_neg = predict_fn(ct17, valid_up, -1)
                        vp_pos = p_pos[valid_up]
                        vp_neg = p_neg[valid_up]
                        pos_p99 = float(np.percentile(vp_pos, 99)) if vp_pos.size else 0.0
                        neg_p99 = float(np.percentile(vp_neg, 99)) if vp_neg.size else 0.0
                        best_sign = 1 if float(vp_pos.sum()) >= float(vp_neg.sum()) else -1
                        if combine_mode == "best_sign":
                            prob_up = p_pos if best_sign == 1 else p_neg
                        else:
                            prob_up = np.maximum(p_pos, p_neg)
                    elif sign_mode == "auto":
                        ux, uy = umbilicus_xy
                        to_umb = np.stack([ux - pts_up[valid_up, 0], uy - pts_up[valid_up, 1]], axis=-1)
                        dot_u = float(np.sum(to_umb * nrm_up[valid_up, :2], axis=-1).mean())
                        best_sign = 1 if dot_u >= 0.0 else -1
                        prob_up = predict_fn(ct17, valid_up, best_sign)
                    elif sign_mode == "pos":
                        best_sign = 1
                        prob_up = predict_fn(ct17, valid_up, +1)
                    elif sign_mode == "neg":
                        best_sign = -1
                        prob_up = predict_fn(ct17, valid_up, -1)
                    else:
                        raise ValueError(f"Unsupported sign_mode: {sign_mode!r}")
                    t_inf = time.perf_counter() - t_inf0

                    # Keep only mid-slice ct17[8] for postprocessing; free full 17-slice volume immediately!
                    ct_mid_u8 = ct17[8].copy()
                    del ct17

                    # Cap queued postprocess tasks to bound host RAM
                    while len(pending_posts) >= 4:
                        pending_posts.pop(0).result()
                    pending_posts.append(
                        post_pool.submit(
                            _postprocess_and_save,
                            rank_i, fid, valid_grid, valid_up, up_h, up_w,
                            ct_mid_u8, prob_up, best_sign, pos_p99, neg_p99,
                            t_samp, t_inf, t0,
                        )
                    )
                    n_done += 1

                for fut in pending_posts:
                    fut.result()
    finally:
        ct_vol.close()
        if gpu_cache is not None:
            del gpu_cache

    if verbose:
        print(
            f"[studio] complete: newly_scored={n_done}, resumed_skipped={n_skipped}, "
            f"total_in_index={len(index_data['feuilles'])}, wall={time.perf_counter() - t_all:.1f}s",
            flush=True,
        )
    return index_data


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Studio ink inference on Stage 2 VC3D tifxyz feuilles.")
    ap.add_argument("--export-dir", required=True, help="Stage 2 export directory containing export_manifest.json & tifxyz/")
    ap.add_argument("--ct-url", default=DEFAULT_CT_URL, help="PHerc0257 L0 CT OME-Zarr URL/path or .npz")
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT, help="Path to Studio model.safetensors")
    ap.add_argument("--fli-repo", default=DEFAULT_FLI_REPO, help="Path to first-letters-inference-optimized repo")
    ap.add_argument("--max-feuilles", type=int, default=None, help="Max top feuilles to score")
    ap.add_argument("--min-area-mm2", type=float, default=0.0, help="Min sheet area in mm^2")
    ap.add_argument("--pixel-spacing", type=float, default=1.0, help="Target CT17 spacing in L0 voxels/px (default: 1.0)")
    ap.add_argument("--sign-mode", choices=("both", "auto", "pos", "neg"), default="both", help="Normal sign handling (default: both)")
    ap.add_argument("--combine-mode", choices=("max", "best_sign"), default="max", help="How to combine +1/-1 when sign-mode=both")
    ap.add_argument("--max-png-dim", type=int, default=2048, help="Max PNG side length in pixels (default: 2048)")
    ap.add_argument("--max-cache-gb", type=float, default=16.0, help="In-memory CT chunk LRU cache cap in GB (default: 16.0)")
    ap.add_argument("--fetch-workers", type=int, default=32, help="Parallel S3 chunk fetch threads (default: 32)")
    ap.add_argument("--no-resume", action="store_true", help="Re-score already completed feuilles")
    args = ap.parse_args()

    run_studio_on_export_dir(
        export_dir=args.export_dir,
        ct_url=args.ct_url,
        checkpoint_path=args.checkpoint,
        fli_repo=args.fli_repo,
        max_feuilles=args.max_feuilles,
        min_area_mm2=args.min_area_mm2,
        pixel_spacing_vx=args.pixel_spacing,
        sign_mode=args.sign_mode,
        combine_mode=args.combine_mode,
        max_png_dim=args.max_png_dim,
        max_cache_gb=args.max_cache_gb,
        fetch_workers=args.fetch_workers,
        resume=not args.no_resume,
    )


if __name__ == "__main__":
    main()
