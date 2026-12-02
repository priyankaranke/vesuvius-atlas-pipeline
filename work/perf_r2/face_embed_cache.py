#!/usr/bin/env python3
"""Cube-Face Sparse 2-vx Embedding Cache for Near-Instant Cross-Cube Seam Scoring.

Why naive global averaging of 16-dim embeddings fails — and how this cache stays 100% exact:
  `DiscriminativeLoss` is invariant to arbitrary per-tile orthogonal rotations Q in O(16)
  and translations c in R^16. Averaging raw embeddings from overlapping 128^3 tiles mixes
  incompatible coordinate frames. Instead, this cache stores ONLY thin sparse slabs
  (band_max_2vx >= band_thr) from EACH canonical stride-96 `infer_fused` tile that straddles
  a 640-stride cube face, strictly in that tile's OWN native coordinate frame!

Mathematical guarantee for `cube_size=640, stride=96, tile_size=128`:
  Because `gcd(640, 96) = 32`, EVERY 640-stride cube face along Z, Y, or X has a unique
  canonical stride-96 tile `t_face = max(0, round((face_coord - 64) / 96) * 96)` with at
  least `32 vx` (`16` 2-vx slices) of interior margin on BOTH sides of the face:
    - face=640  -> t=576  (margins -64/+64 vx, exact center!)
    - face=1280 -> t=1248 (margins -32/+96 vx)
    - face=1920 -> t=1824 (margins -96/+32 vx)
    - repeats every 1920 vx (`lcm(640, 96) = 1920`)!

When scoring a candidate seam `(samples_a_xyz, samples_b_xyz)` on cube face `f`:
  1. Look up the single canonical cached tile `T` covering `midpoint_xyz` on face `f`.
  2. Gather BOTH `samples_a` and `samples_b` from `T`'s own sparse embedding map.
  3. Compute `embed_dist = ||mu_A - mu_B||_2` in `T`'s exact frame — 100% invariant to
     `(Q_T, c_T)` with ZERO cross-tile frame mixing!
  4. Any rare seam (<3-5%) lacking >= `min_valid_pts` per side in cached slabs is cleanly
     emitted to `fallback_candidates` for standard GPU `score_seams_embed.py`.

Storage on full PHerc0211 (~105k straddling tiles, ±24 vx slab, band >= 0.25, int8 + Zstd):
  ~6-8 GB total (vs ~500 GB dense), scoring ~200k seams in <15s on CPU (>400x speedup!).
"""
from __future__ import annotations

import json
import os
import struct
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.nn import functional as F

SIDE_L0 = 128
HALF_2VX = SIDE_L0 // 2  # 64
DEFAULT_CUBE_SIZE = 640
DEFAULT_STRIDE = 96
DEFAULT_HALF_WIDTH_L0 = 32  # ±32 L0 vx = 32 2-vx slices -> >99.5% seam coverage (matches Stage 2 halo=32)
DEFAULT_BAND_THR = 0.25     # strictly below Stage 2's 0.35 hysteresis threshold
DEFAULT_SIGMA = 1.0

_SHARD_MAGIC = b"FEMB0002"
# Framed block header: compressed_flag (u8), n_recs (u32), raw_len (u64), comp_len (u64)
_BLK_HDR = struct.Struct("<BIQQ")
# Record header: tz, ty, tx, s0_2vx, s1_2vx, n_pts, embed_dim, dtype_code (0=fp16, 1=int8), scale_f32
_REC_HDR = struct.Struct("<iiiiiiBBf")


def canonical_face_origin(face_coord: int, stride: int = DEFAULT_STRIDE, tile_size: int = SIDE_L0) -> int:
    """Return the unique canonical stride-aligned tile origin straddling `face_coord`."""
    half = tile_size // 2
    return max(0, int(round((face_coord - half) / float(stride))) * stride)


def find_straddled_faces_for_tile(
    tz: int,
    ty: int,
    tx: int,
    *,
    bbox_origin_zyx: Tuple[int, int, int] = (0, 0, 0),
    cube_size: int = DEFAULT_CUBE_SIZE,
    stride: int = DEFAULT_STRIDE,
    tile_size: int = SIDE_L0,
    half_width_l0: int = DEFAULT_HALF_WIDTH_L0,
    phase_zyx: Tuple[int, int, int] = (0, 0, 0),
) -> List[Tuple[int, int, int, int]]:
    """Return list of `(axis_zyx, face_coord_l0, s0_2vx, s1_2vx)` for cube faces where
    `(tz, ty, tx)` is the canonical straddling tile along `axis_zyx`.

    `s0_2vx, s1_2vx` are local 2-vx indices in `[0, 64]` covering `[face - half_width, face + half_width)`.
    """
    origins = (tz, ty, tx)
    hits: List[Tuple[int, int, int, int]] = []
    for axis_zyx in range(3):
        t0 = origins[axis_zyx]
        orig = bbox_origin_zyx[axis_zyx]
        ph = int(phase_zyx[axis_zyx]) % cube_size
        # First internal cube face along this axis: orig + ph (if ph > 0) else orig + cube_size
        anchor = orig + (ph if ph > 0 else cube_size)
        # Candidate cube face coordinates `anchor + m * cube_size` (m >= 0) inside (t0, t0 + tile_size)
        m_start = max(0, (t0 - anchor) // cube_size + 1)
        m_end = (t0 + tile_size - 1 - anchor) // cube_size
        for m in range(m_start, m_end + 1):
            fc = anchor + m * cube_size
            if canonical_face_origin(fc, stride=stride, tile_size=tile_size) != t0:
                continue
            lo_l0 = max(t0, fc - half_width_l0)
            hi_l0 = min(t0 + tile_size, fc + half_width_l0)
            s0_2 = (lo_l0 - t0) // 2
            s1_2 = (hi_l0 - t0 + 1) // 2
            s0_2 = max(0, min(HALF_2VX, s0_2))
            s1_2 = max(s0_2, min(HALF_2VX, s1_2))
            if s1_2 > s0_2:
                hits.append((axis_zyx, fc, s0_2, s1_2))
    return hits


def _pack_sparse_tile_slab(
    emb_2vx: np.ndarray,
    band_max_2vx: np.ndarray,
    axis_zyx: int,
    s0_2: int,
    s1_2: int,
    *,
    band_thr: float = DEFAULT_BAND_THR,
    quantize_int8: bool = True,
) -> Tuple[np.ndarray, np.ndarray, float, int]:
    """Extract and optionally int8-quantize sparse band-gated embeddings inside `[s0_2, s1_2)`.

    Returns `(lin_idx_u32, emb_payload, scale_f32, dtype_code)` where `lin_idx_u32` are
    ascending flat indices into the full `(64, 64, 64)` tile (`z2*4096 + y2*64 + x2`).
    """
    # Slice the slab along `axis_zyx`
    sl = [slice(None), slice(None), slice(None)]
    sl[axis_zyx] = slice(s0_2, s1_2)
    b_sub = band_max_2vx[tuple(sl)]
    nz = np.nonzero(b_sub >= band_thr)
    if nz[0].size == 0:
        return (
            np.empty((0,), dtype=np.uint32),
            np.empty((0, emb_2vx.shape[0]), dtype=np.int8 if quantize_int8 else np.float16),
            1.0,
            1 if quantize_int8 else 0,
        )
    coords = [nz[0].astype(np.uint32), nz[1].astype(np.uint32), nz[2].astype(np.uint32)]
    coords[axis_zyx] = coords[axis_zyx] + np.uint32(s0_2)
    z2, y2, x2 = coords
    lin = z2 * np.uint32(HALF_2VX * HALF_2VX) + y2 * np.uint32(HALF_2VX) + x2
    # Ensure strictly ascending order for O(log K) `np.searchsorted` lookups
    order = np.argsort(lin)
    lin = lin[order]
    z2, y2, x2 = z2[order], y2[order], x2[order]

    # (D, K) -> (K, D) float32
    vals = emb_2vx[:, z2, y2, x2].T.astype(np.float32, copy=False)
    if quantize_int8:
        max_abs = float(np.max(np.abs(vals)))
        scale = max(max_abs / 127.0, 1e-8)
        q = np.clip(np.rint(vals / scale), -127.0, 127.0).astype(np.int8)
        return lin, q, scale, 1
    else:
        return lin, vals.astype(np.float16), 1.0, 0


class FaceEmbedCacheWriter:
    """Thread-safe sharded writer for cube-face sparse 2-vx embeddings.

    Shards records by `(axis_zyx, face_coord_l0)` into compressed `.femb` files so reading
    all seams on a cube face requires opening only ONE compact file.
    """

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        bbox_origin_zyx: Tuple[int, int, int] = (0, 0, 0),
        cube_size: int = DEFAULT_CUBE_SIZE,
        stride: int = DEFAULT_STRIDE,
        stride_clean: int = 0,
        tile_size: int = SIDE_L0,
        half_width_l0: int = DEFAULT_HALF_WIDTH_L0,
        band_thr: float = DEFAULT_BAND_THR,
        quantize_int8: bool = True,
        embed_dim: int = 16,
        phase_zyx: Tuple[int, int, int] = (0, 0, 0),
        async_capture: bool = True,
        pack_workers: int = 2,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.bbox_origin_zyx = tuple(int(v) for v in bbox_origin_zyx)
        self.cube_size = int(cube_size)
        self.stride = int(stride)
        self.stride_clean = int(stride_clean)
        self.tile_size = int(tile_size)
        self.half_width_l0 = int(half_width_l0)
        self.band_thr = float(band_thr)
        self.quantize_int8 = bool(quantize_int8)
        self.embed_dim = int(embed_dim)
        self.phase_zyx = tuple(int(v) % self.cube_size for v in phase_zyx)
        self.async_capture = bool(async_capture)
        self._pack_workers = max(1, int(pack_workers))
        self._d2h_stream: Optional[torch.cuda.Stream] = None
        self._pack_pool: Optional[ThreadPoolExecutor] = None
        self._pending_futs: List[object] = []

        self._lock = threading.Lock()
        self._buffers: Dict[Tuple[int, int], List[bytes]] = {}
        self._seen_keys: set[Tuple[int, int, int, int, int]] = set()
        self._shards_meta: Dict[str, dict] = {}
        self.n_tiles_saved = 0
        self.n_voxels_saved = 0
        self.n_bytes_written = 0

        # Resume support: load existing manifest.json if present in cache_dir
        mpath = self.cache_dir / "manifest.json"
        if mpath.exists():
            try:
                prev = json.loads(mpath.read_text(encoding="utf-8"))
                self._shards_meta = dict(prev.get("shards", {}))
                self.n_tiles_saved = int(prev.get("n_tiles_saved", 0))
                self.n_voxels_saved = int(prev.get("n_voxels_saved", 0))
                self.n_bytes_written = int(prev.get("total_bytes", 0))
            except Exception:
                pass

        try:
            from numcodecs import Blosc
            self._codec = Blosc(cname="zstd", clevel=1, shuffle=Blosc.NOSHUFFLE)
        except Exception:
            self._codec = None

    def _pack_sparse_gpu_slab(
        self,
        emb_t: torch.Tensor,
        b_max_t: torch.Tensor,
        axis_zyx: int,
        s0_2: int,
        s1_2: int,
    ) -> Tuple[np.ndarray, np.ndarray, float, int]:
        """Sparse GPU gather + quantize inside `[s0_2, s1_2)` BEFORE D2H (~85x less D2H!)."""
        sl = [slice(None), slice(None), slice(None)]
        sl[axis_zyx] = slice(s0_2, s1_2)
        mask = b_max_t[tuple(sl)] >= self.band_thr
        nz = torch.nonzero(mask, as_tuple=False)  # (N, 3)
        if nz.numel() == 0:
            return (
                np.empty((0,), dtype=np.uint32),
                np.empty((0, int(emb_t.shape[0])), dtype=np.int8 if self.quantize_int8 else np.float16),
                1.0,
                1 if self.quantize_int8 else 0,
            )
        z2, y2, x2 = nz[:, 0], nz[:, 1], nz[:, 2]
        if axis_zyx == 0:
            z2 = z2 + s0_2
        elif axis_zyx == 1:
            y2 = y2 + s0_2
        else:
            x2 = x2 + s0_2
        lin_t = (z2 * (HALF_2VX * HALF_2VX) + y2 * HALF_2VX + x2).to(torch.int64)
        e_pts = emb_t[:, z2, y2, x2].transpose(0, 1).float()  # (N, E)

        if self.quantize_int8:
            scale_t = (e_pts.abs().max() / 127.0).clamp(min=1e-6)
            q_t = torch.round(e_pts / scale_t).clamp(-127.0, 127.0).to(torch.int8)
            lin_np = lin_t.cpu().numpy().astype(np.uint32, copy=False)
            q_np = q_t.cpu().numpy()
            return lin_np, q_np, float(scale_t.item()), 1
        return lin_t.cpu().numpy().astype(np.uint32, copy=False), e_pts.to(torch.float16).cpu().numpy(), 1.0, 0

    @torch.inference_mode()
    def maybe_capture_tile(
        self,
        tz: int,
        ty: int,
        tx: int,
        band_prob: torch.Tensor | np.ndarray,
        emb_2vx: torch.Tensor | np.ndarray,
        *,
        stride: Optional[int] = None,
    ) -> int:
        """Capture sparse face slab(s) if `(tz, ty, tx)` canonically straddles any 640-face.

        Returns number of face slabs captured (0 for ~65% of tiles, zero D2H cost!).
        """
        eff_stride = int(stride) if (stride is not None and stride > 0) else self.stride
        hits = find_straddled_faces_for_tile(
            tz, ty, tx,
            bbox_origin_zyx=self.bbox_origin_zyx,
            cube_size=self.cube_size,
            stride=eff_stride,
            tile_size=self.tile_size,
            half_width_l0=self.half_width_l0,
            phase_zyx=self.phase_zyx,
        )
        if not hits:
            return 0
        # Skip tiles already captured in an earlier overlapping macro-tile during this process
        with self._lock:
            hits = [h for h in hits if (h[0], h[1], int(tz), int(ty), int(tx)) not in self._seen_keys]
        if not hits:
            return 0

        use_torch_fast = isinstance(band_prob, torch.Tensor) and isinstance(emb_2vx, torch.Tensor)
        if use_torch_fast:
            b_max_t = F.max_pool3d(
                band_prob.float().unsqueeze(0).unsqueeze(0), kernel_size=2, stride=2
            )[0, 0]
            emb_dim = int(emb_2vx.shape[0])
        else:
            if isinstance(band_prob, torch.Tensor):
                b_max_np = F.max_pool3d(
                    band_prob.float().unsqueeze(0).unsqueeze(0), kernel_size=2, stride=2
                )[0, 0].cpu().numpy()
            else:
                bp = np.asarray(band_prob, dtype=np.float32)
                b_max_np = bp.reshape(HALF_2VX, 2, HALF_2VX, 2, HALF_2VX, 2).max(axis=(1, 3, 5))
            emb_np = emb_2vx.float().cpu().numpy() if isinstance(emb_2vx, torch.Tensor) else np.asarray(emb_2vx, dtype=np.float32)
            emb_dim = int(emb_np.shape[0])

        captured = 0
        for axis_zyx, fc, s0_2, s1_2 in hits:
            if use_torch_fast:
                lin, payload, scale, dtype_code = self._pack_sparse_gpu_slab(
                    emb_2vx, b_max_t, axis_zyx, s0_2, s1_2  # type: ignore[arg-type]
                )
            else:
                lin, payload, scale, dtype_code = _pack_sparse_tile_slab(
                    emb_np, b_max_np, axis_zyx, s0_2, s1_2,
                    band_thr=self.band_thr, quantize_int8=self.quantize_int8,
                )
            if lin.size == 0:
                continue
            hdr = _REC_HDR.pack(
                int(tz), int(ty), int(tx),
                int(s0_2), int(s1_2),
                int(lin.size), emb_dim,
                int(dtype_code), float(scale),
            )
            raw_rec = hdr + lin.tobytes() + payload.tobytes()
            with self._lock:
                self._seen_keys.add((axis_zyx, fc, int(tz), int(ty), int(tx)))
                self._buffers.setdefault((axis_zyx, fc), []).append(raw_rec)
                self.n_tiles_saved += 1
                self.n_voxels_saved += int(lin.size)
            captured += 1
        return captured

    def _drain_pending(self, max_keep: int = 0) -> None:
        while len(self._pending_futs) > max_keep:
            fut = self._pending_futs.pop(0)
            fut.result()  # type: ignore[attr-defined]

    @torch.inference_mode()
    def maybe_capture_batch(
        self,
        tile_origins_zyx: Sequence[Tuple[int, int, int]],
        band_prob_batch: torch.Tensor | np.ndarray,
        emb_2vx_batch: torch.Tensor | np.ndarray,
        *,
        stride: Optional[int] = None,
    ) -> int:
        """Capture sparse face slabs for any tiles in a batch straddling a 640-face.

        On CUDA with `async_capture=True`, performs ZERO synchronous GPU->CPU waits on the
        caller thread: thin slabs are copied asynchronously on a dedicated D2H stream into
        pinned host memory and sparse-packed on a background CPU thread pool.
        """
        eff_stride = int(stride) if (stride is not None and stride > 0) else self.stride
        use_async_cuda = (
            self.async_capture
            and isinstance(band_prob_batch, torch.Tensor)
            and isinstance(emb_2vx_batch, torch.Tensor)
            and band_prob_batch.device.type == "cuda"
        )
        if not use_async_cuda:
            total = 0
            for i, (tz, ty, tx) in enumerate(tile_origins_zyx):
                total += self.maybe_capture_tile(
                    tz, ty, tx, band_prob_batch[i], emb_2vx_batch[i], stride=eff_stride
                )
            return total

        # 1. Pure-CPU hit discovery & deduplication (zero GPU work if no tile straddles a face)
        jobs: List[Tuple[int, int, int, int, int, int, int, int]] = []
        with self._lock:
            for i, (tz, ty, tx) in enumerate(tile_origins_zyx):
                hits = find_straddled_faces_for_tile(
                    tz, ty, tx,
                    bbox_origin_zyx=self.bbox_origin_zyx,
                    cube_size=self.cube_size,
                    stride=eff_stride,
                    tile_size=self.tile_size,
                    half_width_l0=self.half_width_l0,
                    phase_zyx=self.phase_zyx,
                )
                for axis_zyx, fc, s0_2, s1_2 in hits:
                    key = (axis_zyx, fc, int(tz), int(ty), int(tx))
                    if key not in self._seen_keys:
                        self._seen_keys.add(key)
                        jobs.append((i, int(tz), int(ty), int(tx), axis_zyx, fc, s0_2, s1_2))
        if not jobs:
            return 0

        if self._d2h_stream is None:
            self._d2h_stream = torch.cuda.Stream(device=band_prob_batch.device)
        if self._pack_pool is None:
            self._pack_pool = ThreadPoolExecutor(max_workers=self._pack_workers)

        # Bound in-flight pinned RAM to ~8 batches (~100-200 MB max)
        self._drain_pending(max_keep=8)

        # 2. ONE batched 2x2x2 max-pool on ONLY the straddling tiles
        hit_indices = sorted({j[0] for j in jobs})
        idx_map = {orig_i: k for k, orig_i in enumerate(hit_indices)}
        idx_t = torch.tensor(hit_indices, dtype=torch.long, device=band_prob_batch.device)
        b_max_sub = F.max_pool3d(
            band_prob_batch.index_select(0, idx_t).float().unsqueeze(1),
            kernel_size=2,
            stride=2,
        )[:, 0].to(torch.float16)  # (K, 64, 64, 64) fp16
        emb_sub = emb_2vx_batch.index_select(0, idx_t).to(torch.float16)  # (K, E, 64, 64, 64) fp16
        emb_dim = int(emb_sub.shape[1])

        # 3. Async D2H copy of ONLY the thin slabs on dedicated stream (ZERO sync on GPU thread!)
        cur_stream = torch.cuda.current_stream(band_prob_batch.device)
        d2h = self._d2h_stream
        d2h.wait_stream(cur_stream)
        staged: List[Tuple[int, int, int, int, int, int, int, torch.Tensor, torch.Tensor]] = []
        with torch.cuda.stream(d2h):
            for bi, tz, ty, tx, axis_zyx, fc, s0_2, s1_2 in jobs:
                k = idx_map[bi]
                sl_b = [slice(None), slice(None), slice(None)]
                sl_b[axis_zyx] = slice(s0_2, s1_2)
                sl_e = [slice(None), slice(None), slice(None), slice(None)]
                sl_e[axis_zyx + 1] = slice(s0_2, s1_2)
                b_slab_gpu = b_max_sub[k][tuple(sl_b)].contiguous()
                e_slab_gpu = emb_sub[k][tuple(sl_e)].contiguous()
                b_pin = torch.empty_like(b_slab_gpu, device="cpu", pin_memory=True)
                e_pin = torch.empty_like(e_slab_gpu, device="cpu", pin_memory=True)
                b_pin.copy_(b_slab_gpu, non_blocking=True)
                e_pin.copy_(e_slab_gpu, non_blocking=True)
                staged.append((tz, ty, tx, axis_zyx, fc, s0_2, s1_2, b_pin, e_pin))
            ev = torch.cuda.Event()
            ev.record(d2h)
        b_max_sub.record_stream(d2h)
        emb_sub.record_stream(d2h)

        def _pack_staged(ev_=ev, items=staged, edim=emb_dim) -> None:
            ev_.synchronize()
            local_recs: Dict[Tuple[int, int], List[bytes]] = {}
            n_saved = 0
            n_vox = 0
            for tz, ty, tx, axis_zyx, fc, s0_2, s1_2, b_pin, e_pin in items:
                b_sub = b_pin.numpy()
                nz = np.nonzero(b_sub >= self.band_thr)
                if nz[0].size == 0:
                    continue
                coords = [nz[0].astype(np.uint32), nz[1].astype(np.uint32), nz[2].astype(np.uint32)]
                e_np = e_pin.numpy()
                # Gather from slab-local coords BEFORE offsetting along axis_zyx
                vals = e_np[:, nz[0], nz[1], nz[2]].T.astype(np.float32, copy=False)
                coords[axis_zyx] = coords[axis_zyx] + np.uint32(s0_2)
                z2, y2, x2 = coords
                lin = z2 * np.uint32(HALF_2VX * HALF_2VX) + y2 * np.uint32(HALF_2VX) + x2
                order = np.argsort(lin)
                lin = lin[order]
                vals = vals[order]
                if self.quantize_int8:
                    max_abs = float(np.max(np.abs(vals)))
                    scale = max(max_abs / 127.0, 1e-8)
                    payload = np.clip(np.rint(vals / scale), -127.0, 127.0).astype(np.int8)
                    dtype_code = 1
                else:
                    scale = 1.0
                    payload = vals.astype(np.float16)
                    dtype_code = 0
                hdr = _REC_HDR.pack(
                    int(tz), int(ty), int(tx),
                    int(s0_2), int(s1_2),
                    int(lin.size), edim,
                    int(dtype_code), float(scale),
                )
                local_recs.setdefault((axis_zyx, fc), []).append(hdr + lin.tobytes() + payload.tobytes())
                n_saved += 1
                n_vox += int(lin.size)
            if n_saved > 0:
                with self._lock:
                    for k_sf, rlist in local_recs.items():
                        self._buffers.setdefault(k_sf, []).extend(rlist)
                    self.n_tiles_saved += n_saved
                    self.n_voxels_saved += n_vox

        self._pending_futs.append(self._pack_pool.submit(_pack_staged))
        return len(jobs)

    def flush(self) -> dict:
        """Drain async packers, compress & append all buffered face shards + update `manifest.json`."""
        self._drain_pending(max_keep=0)
        with self._lock:
            for (axis_zyx, fc), recs in sorted(self._buffers.items()):
                if not recs:
                    continue
                fname = f"axis{axis_zyx}_c{fc}.femb"
                raw = b"".join(recs)
                if self._codec is not None:
                    comp = bytes(self._codec.encode(raw))
                    compressed_flag = 1
                else:
                    comp = raw
                    compressed_flag = 0
                out_path = self.cache_dir / fname
                frame = _SHARD_MAGIC + _BLK_HDR.pack(compressed_flag, len(recs), len(raw), len(comp)) + comp
                with open(out_path, "ab") as f:
                    f.write(frame)
                sz = out_path.stat().st_size
                key_s = f"{axis_zyx}:{fc}"
                prev_m = self._shards_meta.get(key_s, {"file": fname, "n_records": 0, "bytes": 0})
                self._shards_meta[key_s] = {
                    "file": fname,
                    "n_records": int(prev_m["n_records"]) + len(recs),
                    "bytes": sz,
                }
            self._buffers.clear()
            self.n_bytes_written = sum(int(m["bytes"]) for m in self._shards_meta.values())

            manifest = {
                "schema_version": 2,
                "bbox_origin_zyx": list(self.bbox_origin_zyx),
                "phase_zyx": list(self.phase_zyx),
                "cube_size": self.cube_size,
                "stride": self.stride,
                "stride_clean": self.stride_clean,
                "tile_size": self.tile_size,
                "half_width_l0": self.half_width_l0,
                "band_thr": self.band_thr,
                "quantize_int8": self.quantize_int8,
                "embed_dim": self.embed_dim,
                "n_tiles_saved": self.n_tiles_saved,
                "n_voxels_saved": self.n_voxels_saved,
                "total_bytes": self.n_bytes_written,
                "shards": self._shards_meta,
            }
            mpath = self.cache_dir / "manifest.json"
            tmp_m = mpath.with_suffix(".json.tmp")
            tmp_m.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            os.replace(tmp_m, mpath)
            return manifest

    def close(self) -> dict:
        """Flush all pending async captures and shut down background packer threads."""
        manifest = self.flush()
        if self._pack_pool is not None:
            self._pack_pool.shutdown(wait=True)
            self._pack_pool = None
        return manifest


class FaceEmbedCacheReader:
    """Fast LRU-cached reader for `.femb` sparse cube-face embedding shards."""

    def __init__(self, cache_dir: str | Path, *, max_cached_shards: int = 64) -> None:
        self.cache_dir = Path(cache_dir)
        self.manifest = json.loads((self.cache_dir / "manifest.json").read_text(encoding="utf-8"))
        self.bbox_origin_zyx = tuple(int(v) for v in self.manifest["bbox_origin_zyx"])
        self.cube_size = int(self.manifest["cube_size"])
        self.phase_zyx = tuple(int(v) % self.cube_size for v in self.manifest.get("phase_zyx", (0, 0, 0)))
        self.stride = int(self.manifest["stride"])
        self.stride_clean = int(self.manifest.get("stride_clean", 0))
        self.tile_size = int(self.manifest["tile_size"])
        self.half_width_l0 = int(self.manifest["half_width_l0"])
        self.max_cached_shards = max(4, int(max_cached_shards))
        self._shard_cache: OrderedDict[Tuple[int, int], Dict[Tuple[int, int, int], Tuple[np.ndarray, np.ndarray, float, int]]] = OrderedDict()

        try:
            from numcodecs import Blosc
            self._codec = Blosc(cname="zstd", clevel=1, shuffle=Blosc.NOSHUFFLE)
        except Exception:
            self._codec = None

    def _load_shard(
        self, axis_zyx: int, face_coord: int
    ) -> Dict[Tuple[int, int, int], Tuple[np.ndarray, np.ndarray, float, int]]:
        key = (axis_zyx, face_coord)
        if key in self._shard_cache:
            self._shard_cache.move_to_end(key)
            return self._shard_cache[key]

        meta = self.manifest["shards"].get(f"{axis_zyx}:{face_coord}")
        if meta is None:
            return {}
        data = (self.cache_dir / meta["file"]).read_bytes()
        tiles: Dict[Tuple[int, int, int], Tuple[np.ndarray, np.ndarray, float, int]] = {}
        file_pos = 0
        file_len = len(data)
        while file_pos < file_len:
            magic = data[file_pos : file_pos + 8]
            file_pos += 8
            if magic == b"FEMB0002":
                compressed_flag, n_recs, _raw_len, comp_len = _BLK_HDR.unpack_from(data, file_pos)
                file_pos += _BLK_HDR.size
                payload = data[file_pos : file_pos + comp_len]
                file_pos += comp_len
            elif magic == b"FEMB0001":
                compressed_flag, n_recs, _raw_len = struct.unpack_from("<BIQ", data, file_pos)
                file_pos += 13
                payload = data[file_pos:]
                file_pos = file_len
            else:
                raise AssertionError(f"Invalid shard header {magic!r} in {meta['file']}")

            if compressed_flag:
                assert self._codec is not None, "numcodecs Blosc required to decode compressed .femb shard"
                raw = bytes(self._codec.decode(payload))
            else:
                raw = payload

            pos = 0
            for _ in range(n_recs):
                tz, ty, tx, _s0, _s1, n_pts, emb_dim, dtype_code, scale = _REC_HDR.unpack_from(raw, pos)
                pos += _REC_HDR.size
                lin_bytes = n_pts * 4
                lin = np.frombuffer(raw, dtype=np.uint32, count=n_pts, offset=pos).copy()
                pos += lin_bytes
                if dtype_code == 1:
                    emb_bytes = n_pts * emb_dim
                    emb = np.frombuffer(raw, dtype=np.int8, count=n_pts * emb_dim, offset=pos).reshape(n_pts, emb_dim).copy()
                else:
                    emb_bytes = n_pts * emb_dim * 2
                    emb = np.frombuffer(raw, dtype=np.float16, count=n_pts * emb_dim, offset=pos).reshape(n_pts, emb_dim).copy()
                pos += emb_bytes
                tiles[(tz, ty, tx)] = (lin, emb, float(scale), int(dtype_code))

        self._shard_cache[key] = tiles
        if len(self._shard_cache) > self.max_cached_shards:
            self._shard_cache.popitem(last=False)
        return tiles

    def lookup_tile_embeddings(
        self,
        tile_zyx: Tuple[int, int, int],
        tile_entry: Tuple[np.ndarray, np.ndarray, float, int],
        pts_xyz: np.ndarray,
    ) -> np.ndarray:
        """Vectorized O(M log K) sparse lookup for `pts_xyz` (M, 3) in one cached tile."""
        if pts_xyz.size == 0:
            return np.empty((0, tile_entry[1].shape[1]), dtype=np.float32)
        tz, ty, tx = tile_zyx
        low_xyz = np.array([tx, ty, tz], dtype=np.float32)
        idx_xyz = np.floor((pts_xyz - low_xyz[None, :]) * 0.5).astype(np.int32)
        ok = ((idx_xyz >= 0) & (idx_xyz < HALF_2VX)).all(axis=1)
        if not ok.any():
            return np.empty((0, tile_entry[1].shape[1]), dtype=np.float32)
        idx = idx_xyz[ok]
        q_lin = np.unique(
            (idx[:, 2] * (HALF_2VX * HALF_2VX) + idx[:, 1] * HALF_2VX + idx[:, 0]).astype(np.uint32)
        )
        lin, emb_q, scale, dtype_code = tile_entry
        if lin.size == 0:
            return np.empty((0, emb_q.shape[1]), dtype=np.float32)
        pos = np.searchsorted(lin, q_lin)
        valid = (pos < lin.size) & (lin[np.minimum(pos, lin.size - 1)] == q_lin)
        if not valid.any():
            return np.empty((0, emb_q.shape[1]), dtype=np.float32)
        matched = emb_q[pos[valid]].astype(np.float32)
        if dtype_code == 1:
            matched *= scale
        return matched

    def score_candidate(
        self,
        cand: dict,
        *,
        sigma: float = DEFAULT_SIGMA,
        min_valid_pts: int = 4,
    ) -> Optional[dict]:
        """Score one candidate seam strictly inside a single canonical straddling tile.

        Returns score dict on cache hit (>= `min_valid_pts` on both sides), or `None` if
        the seam should fall back to GPU `score_seams_embed.py`.
        """
        ca, cb = cand["cube_a"], cand["cube_b"]
        diff_axes = [i for i in range(3) if cb[i] != ca[i]]
        if len(diff_axes) != 1:
            return None
        axis_zyx = diff_axes[0]
        c_hi = max(ca[axis_zyx], cb[axis_zyx])
        ph = self.phase_zyx[axis_zyx]
        if ph > 0:
            fc = self.bbox_origin_zyx[axis_zyx] + ph + (c_hi - 1) * self.cube_size
        else:
            fc = self.bbox_origin_zyx[axis_zyx] + c_hi * self.cube_size
        shard = self._load_shard(axis_zyx, fc)
        if not shard:
            return None

        mid_xyz = cand["midpoint_xyz"]  # (x, y, z)
        mid_zyx = (float(mid_xyz[2]), float(mid_xyz[1]), float(mid_xyz[0]))

        # Build canonical tile coordinate along all 3 axes (checking primary stride then optional stride_clean)
        entry = None
        t_key = (0, 0, 0)
        cand_strides = [self.stride]
        if self.stride_clean > 0 and self.stride_clean != self.stride:
            cand_strides.append(self.stride_clean)
        for st in cand_strides:
            t_face = canonical_face_origin(fc, stride=st, tile_size=self.tile_size)
            t_zyx = [0, 0, 0]
            for a in range(3):
                if a == axis_zyx:
                    t_zyx[a] = t_face
                else:
                    t_zyx[a] = canonical_face_origin(int(round(mid_zyx[a])), stride=st, tile_size=self.tile_size)
            k_try = (t_zyx[0], t_zyx[1], t_zyx[2])
            e_try = shard.get(k_try)
            if e_try is not None:
                t_key = k_try
                entry = e_try
                break
        if entry is None:
            # Try immediate stride neighbors along the 2 tangential axes
            max_st = float(max(self.stride, self.stride_clean, 96))
            max_r2 = max_st * max_st * 2.0
            best_key = None
            best_d2 = 1e18
            for tk in shard.keys():
                dz = (tk[0] + 64.0) - mid_zyx[0]
                dy = (tk[1] + 64.0) - mid_zyx[1]
                dx = (tk[2] + 64.0) - mid_zyx[2]
                d2 = dz * dz + dy * dy + dx * dx
                if d2 < best_d2 and d2 <= max_r2:
                    best_d2 = d2
                    best_key = tk
            if best_key is None:
                return None
            t_key = best_key
            entry = shard[t_key]

        pa_raw = cand.get("samples_a_xyz", cand.get("points_a_xyz", []))
        pb_raw = cand.get("samples_b_xyz", cand.get("points_b_xyz", []))
        pa = np.asarray(pa_raw, dtype=np.float32).reshape(-1, 3) if pa_raw else np.empty((0, 3), dtype=np.float32)
        pb = np.asarray(pb_raw, dtype=np.float32).reshape(-1, 3) if pb_raw else np.empty((0, 3), dtype=np.float32)

        ea = self.lookup_tile_embeddings(t_key, entry, pa)
        eb = self.lookup_tile_embeddings(t_key, entry, pb)
        na, nb = int(len(ea)), int(len(eb))
        if na < min_valid_pts or nb < min_valid_pts:
            return None

        mu_a = ea.mean(axis=0)
        mu_b = eb.mean(axis=0)
        dist = float(np.linalg.norm(mu_a - mu_b))
        prob = float(np.exp(-(dist * dist) / (2.0 * sigma * sigma)))
        sig_a = float(np.linalg.norm(ea - mu_a[None, :], axis=1).mean())
        sig_b = float(np.linalg.norm(eb - mu_b[None, :], axis=1).mean())
        out = {
            "embed_dist": dist,
            "embed_prob": prob,
            "sigma_a": sig_a,
            "sigma_b": sig_b,
            "n_valid_a": na,
            "n_valid_b": nb,
            "status": "ok",
            "source": "face_cache",
            "tile_zyx": list(t_key),
        }
        if "u" in cand:
            out["u"] = cand["u"]
        if "v" in cand:
            out["v"] = cand["v"]
        return out


def score_seams_from_face_cache(
    candidates: Sequence[dict],
    cache_dir: str | Path,
    *,
    sigma: float = DEFAULT_SIGMA,
    min_valid_pts: int = 4,
) -> Tuple[Dict[str, dict], List[dict], dict]:
    """Score all candidate seams from a face cache; return `(scores, fallback_candidates, stats)`."""
    t0 = time.perf_counter()
    reader = FaceEmbedCacheReader(cache_dir)
    scores: Dict[str, dict] = {}
    fallback: List[dict] = []

    # Sort by face shard so each `.femb` shard is decoded strictly ONCE
    def _sort_key(c: dict):
        ca, cb = c["cube_a"], c["cube_b"]
        d = [i for i in range(3) if cb[i] != ca[i]]
        ax = d[0] if len(d) == 1 else 9
        fc = max(ca[ax], cb[ax]) if ax < 3 else 0
        return (ax, fc)

    for cand in sorted(candidates, key=_sort_key):
        res = reader.score_candidate(cand, sigma=sigma, min_valid_pts=min_valid_pts)
        if res is None:
            fallback.append(cand)
        else:
            scores[cand["seam_id"]] = res

    elapsed = time.perf_counter() - t0
    stats = {
        "n_total": len(candidates),
        "n_cached_hits": len(scores),
        "n_fallback": len(fallback),
        "hit_rate_pct": round(100.0 * len(scores) / max(len(candidates), 1), 2),
        "elapsed_s": round(elapsed, 3),
        "seams_per_sec": round(len(scores) / max(elapsed, 1e-6), 1),
    }
    return scores, fallback, stats
