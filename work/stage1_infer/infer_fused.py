#!/usr/bin/env python3
"""Fused Single-Pass Stage 1 + Stage 1B Inference Engine (GH200).

Computes full-resolution `band` + sign-invariant structure-tensor `normal`
(Stage 1 Zarr v2) AND 13-direction 2-vx rotation-invariant embedding `affinity`
(Stage 1B Zarr v2) in a SINGLE pass over the CT volume and a SINGLE DINOvol ViT
backbone forward pass per `128^3` tile!

Supports BOTH:
  - `atlas-mini-h` + `embed2vx_best.pt` (`--weights-path ... --head-checkpoint ...`)
  - Joint `atlas-large` checkpoints (`--atlas-large-checkpoint ...`)

Optimizations (strictly bit-identical / <0.1% BF16+compile parity):
  1. Single CT download/read + single DINOvol ViT + 3D decoder pass per tile
     (eliminates 50% of S3 I/O and 50% of ViT FLOPs vs running Stage 1 & 1B separately).
  2. Hook-free forward + optional `torch.compile` + CUDA BF16 + pinned H2D staging.
  3. Zero-copy GPU-resident `band_gate` computation directly from finalized Stage 1
     GPU strip (eliminates Stage 1 Zarr disk readback during Stage 1B!).
  4. Concurrent background Blosc-Zstd writers for Stage 1 & Stage 1B overlapped
     with GPU inference and next-macro-tile S3 prefetch.
  5. Preserves closed-form float64 3x3 Cardano eigensolver in `tiling.py` and
     stays safely under 98 GB VRAM (`--block-yx 1280` -> ~16.3 GB combined ring buffers).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.nn import functional as F

_THIS_DIR = Path(__file__).resolve().parent
_STAGE1B_DIR = _THIS_DIR.parent / "stage1b_embed"
for _d in (str(_THIS_DIR), str(_STAGE1B_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

from constants import DEFAULT_AFFINITY_SIGMA, DEFAULT_EMBED_DIM
from fused_model import load_fused_model
from infer_embed_affinity import AffinityRollingAccumulator, AffinityZarrWriter
from infer_pherc0257 import DEFAULT_SCAN_URL, DEFAULT_VOXEL_UM, PRESETS, enumerate_macro_tiles, resolve_accum_device
from model_embed import compute_13dir_affinities
from tiling import RollingSlabAccumulator, dynamic_fetch_bounds
from zarr_io import Stage1ZarrWriter, ZarrCTReader


class _FusedRuntimeCache:
    """Reusable GPU ring-buffers + pinned D2H/H2D staging pools across macro-tiles.

    Eliminates repeated multi-GB CUDA malloc/free/empty_cache stalls across macro-tiles
    of identical `(sy, sx)` and overlaps async pinned D2H transfers with GPU inference.
    """

    def __init__(self, device: torch.device, batch_size: int, tile_size: int, ring_depth: int = 4) -> None:
        self.device = device
        self.use_cuda = device.type == "cuda"
        self.ring_depth = max(2, int(ring_depth))
        self.d2h_stream = torch.cuda.Stream(device=device) if self.use_cuda else None
        # Double-buffered pinned H2D input staging so batch k+1 slices while batch k runs on GPU
        self.h2d_hosts = [
            torch.empty((batch_size, tile_size, tile_size, tile_size), dtype=torch.uint8, pin_memory=self.use_cuda)
            for _ in range(2)
        ]
        self.h2d_bufs = [t.numpy() for t in self.h2d_hosts]
        self.s1_acc: Optional[RollingSlabAccumulator] = None
        self.aff_acc: Optional[AffinityRollingAccumulator] = None
        self.acc_shape: Optional[Tuple[int, int]] = None
        self.s1_pinned_slots: List[Dict[str, torch.Tensor]] = []
        self.aff_pinned_slots: List[torch.Tensor] = []
        self.pinned_key: Optional[Tuple[int, int, int, bool]] = None

    def get_accumulators(
        self,
        *,
        macro_bbox: Tuple[int, int, int, int, int, int],
        vol_shape: Tuple[int, int, int],
        want_aff: bool,
        tile_size: int,
        stride: int,
        border_crop: int,
        chunk_z: int,
        ct_threshold: int,
        normal_min_band: int,
        band_gate: int,
        accum_dev: torch.device,
    ) -> Tuple[RollingSlabAccumulator, Optional[AffinityRollingAccumulator]]:
        sy = macro_bbox[3] - macro_bbox[2]
        sx = macro_bbox[5] - macro_bbox[4]
        if (
            self.s1_acc is not None
            and self.acc_shape == (sy, sx)
            and self.s1_acc.accum_device == accum_dev
            and (not want_aff or self.aff_acc is not None)
        ):
            self.s1_acc.reset(macro_bbox)
            if want_aff and self.aff_acc is not None:
                self.aff_acc.reset(macro_bbox)
            return self.s1_acc, (self.aff_acc if want_aff else None)

        # Shape changed (e.g. smaller edge macro-tile): release previous buffers cleanly
        self.s1_acc = None
        self.aff_acc = None
        if self.use_cuda:
            torch.cuda.empty_cache()

        self.s1_acc = RollingSlabAccumulator(
            macro_bbox,
            vol_shape,
            tile_size=tile_size,
            stride=stride,
            border_crop=border_crop,
            chunk_z=chunk_z,
            ct_threshold=ct_threshold,
            normal_min_band=normal_min_band,
            accum_device=accum_dev,
            eigh_device=self.device if self.use_cuda else "cpu",
        )
        self.aff_acc = (
            AffinityRollingAccumulator(
                macro_bbox,
                vol_shape,
                tile_size_l0=tile_size,
                stride_l0=stride,
                border_crop_l0=border_crop,
                chunk_z_2vx=chunk_z // 2,
                ct_threshold=ct_threshold,
                band_gate=band_gate,
                accum_device=accum_dev,
            )
            if want_aff
            else None
        )
        self.acc_shape = (sy, sx)
        return self.s1_acc, self.aff_acc

    def get_pinned_rings(
        self, chunk_z: int, sy: int, sx: int, want_aff: bool
    ) -> Tuple[List[Dict[str, torch.Tensor]], List[torch.Tensor]]:
        if not self.use_cuda:
            return [], []
        key = (chunk_z, sy, sx, want_aff)
        if self.pinned_key == key:
            return self.s1_pinned_slots, self.aff_pinned_slots
        self.s1_pinned_slots = [
            {
                "band": torch.empty((chunk_z, sy, sx), dtype=torch.uint8, pin_memory=True),
                "normal": torch.empty((3, chunk_z, sy, sx), dtype=torch.int8, pin_memory=True),
                "mask": torch.empty((chunk_z, sy, sx), dtype=torch.uint8, pin_memory=True),
            }
            for _ in range(self.ring_depth)
        ]
        self.aff_pinned_slots = (
            [
                torch.empty((13, chunk_z // 2, sy // 2, sx // 2), dtype=torch.uint8, pin_memory=True)
                for _ in range(self.ring_depth)
            ]
            if want_aff
            else []
        )
        self.pinned_key = key
        return self.s1_pinned_slots, self.aff_pinned_slots

    def close(self) -> None:
        self.s1_acc = None
        self.aff_acc = None
        self.s1_pinned_slots = []
        self.aff_pinned_slots = []
        if self.use_cuda:
            torch.cuda.empty_cache()


def process_macro_tile_fused(
    *,
    macro_bbox: Tuple[int, int, int, int, int, int],
    fetch_bbox: Tuple[int, int, int, int, int, int],
    tile_axes: Tuple[List[int], List[int], List[int]],
    ct_block: np.ndarray,
    vol_shape: Tuple[int, int, int],
    model: torch.nn.Module,
    s1_writer: Stage1ZarrWriter,
    aff_writer: Optional[AffinityZarrWriter],
    device: torch.device,
    tile_size: int,
    stride: int,
    border_crop: int,
    chunk_z: int,
    batch_size: int,
    ct_threshold: int,
    normal_min_band: int,
    band_gate: int,
    sigma: float,
    min_fg_voxels: int,
    use_bf16: bool,
    accum_device_mode: str = "auto",
    runtime: Optional[_FusedRuntimeCache] = None,
    face_cache_writer: Optional[object] = None,
    pad_to_batch_size: bool = False,
    tta_modes: Tuple[str, ...] = ("id",),
    tta_z_min: int = -1,
) -> dict:
    """Run fused single-pass tiled inference + GPU-resident rolling accumulators + async dual Zarr writes."""
    mz0, mz1, my0, my1, mx0, mx1 = macro_bbox
    fz0, fz1, fy0, fy1, fx0, fx1 = fetch_bbox
    zs, ys, xs = tile_axes
    want_aff = aff_writer is not None
    total_tiles = len(zs) * len(ys) * len(xs)

    # Fast whole-macro-tile air check: if core CT has zero foreground > ct_threshold,
    # band, normal, ct_mask, and affinity are all mathematically 0 -> instant skip!
    core_ct = ct_block[mz0 - fz0 : mz1 - fz0, my0 - fy0 : my1 - fy0, mx0 - fx0 : mx1 - fx0]
    if not bool((core_ct > ct_threshold).any()):
        s1_writer.clear_macro_tile(macro_bbox)
        if aff_writer is not None:
            aff_writer.clear_macro_tile(macro_bbox)
        return {
            "total_tiles": total_tiles,
            "ran_tiles": 0,
            "skipped_tiles": total_tiles,
            "gpu_seconds": 0.0,
            "write_drain_seconds": 0.0,
            "accum_device": str(device),
        }

    accum_dev = resolve_accum_device(
        accum_device_mode, device, my1 - my0, mx1 - mx0, chunk_z + tile_size
    )
    owns_runtime = runtime is None
    if runtime is None:
        runtime = _FusedRuntimeCache(device, batch_size, tile_size, ring_depth=4)

    s1_acc, aff_acc = runtime.get_accumulators(
        macro_bbox=macro_bbox,
        vol_shape=vol_shape,
        want_aff=want_aff,
        tile_size=tile_size,
        stride=stride,
        border_crop=border_crop,
        chunk_z=chunk_z,
        ct_threshold=ct_threshold,
        normal_min_band=normal_min_band,
        band_gate=band_gate,
        accum_dev=accum_dev,
    )
    s1_pinned_slots, aff_pinned_slots = runtime.get_pinned_rings(
        chunk_z, my1 - my0, mx1 - mx0, want_aff
    )
    d2h_stream = runtime.d2h_stream
    use_async_d2h = (d2h_stream is not None) and (accum_dev.type == "cuda") and bool(s1_pinned_slots)

    def _ct_core_strip(cz0: int, cz1: int) -> np.ndarray:
        return ct_block[cz0 - fz0 : cz1 - fz0, my0 - fy0 : my1 - fy0, mx0 - fx0 : mx1 - fx0]

    # Cache GPU-computed 2-vx foreground + band_gate mask per flushed strip (zero disk roundtrip!)
    # Value `None` signals an all-empty strip so Stage 1B also skips D2H & compression!
    gpu_fg_2vx_cache: Dict[Tuple[int, int], Optional[torch.Tensor]] = {}

    def _on_s1_gpu_strip(
        cz0: int, cz1: int, band_u8_t: Optional[torch.Tensor], ct_strip_t: Optional[torch.Tensor]
    ) -> None:
        if not want_aff:
            return
        if band_u8_t is None or ct_strip_t is None:
            gpu_fg_2vx_cache[(cz0 // 2, cz1 // 2)] = None
            return
        # Exact 2x2x2 max-pool matching infer_embed_affinity._fg_provider
        ct_max = F.max_pool3d(
            ct_strip_t.unsqueeze(0).unsqueeze(0).to(torch.float32), kernel_size=2, stride=2
        )[0, 0]
        fg = ct_max > float(ct_threshold)
        if band_gate > 0:
            b_max = F.max_pool3d(
                band_u8_t.unsqueeze(0).unsqueeze(0).to(torch.float32), kernel_size=2, stride=2
            )[0, 0]
            fg = fg & (b_max >= float(band_gate))
        gpu_fg_2vx_cache[(cz0 // 2, cz1 // 2)] = fg

    def _aff_fg_provider(cz0_2: int, cz1_2: int):
        key = (cz0_2, cz1_2)
        if key in gpu_fg_2vx_cache:
            return gpu_fg_2vx_cache.pop(key)
        # Fallback if alignment ever differed (never happens with aligned chunk_z=128, border_crop=4)
        sub = _ct_core_strip(cz0_2 * 2, cz1_2 * 2)
        dz2, dy2, dx2 = sub.shape[0] // 2, sub.shape[1] // 2, sub.shape[2] // 2
        ct_max = sub.reshape(dz2, 2, dy2, 2, dx2, 2).max(axis=(1, 3, 5))
        return ct_max > ct_threshold

    # Separate background writer threads (each fans out across write_workers threads per Y-chunk!)
    s1_pool = ThreadPoolExecutor(max_workers=1)
    aff_pool = ThreadPoolExecutor(max_workers=1) if want_aff else None
    pending_s1: List[Tuple[object, Optional[int]]] = []
    pending_aff: List[Tuple[object, Optional[int]]] = []
    free_s1_slots = list(range(len(s1_pinned_slots)))
    free_aff_slots = list(range(len(aff_pinned_slots)))

    def _drain_one_s1() -> None:
        fut, slot_idx = pending_s1.pop(0)
        fut.result()
        if slot_idx is not None:
            free_s1_slots.append(slot_idx)

    def _drain_one_aff() -> None:
        fut, slot_idx = pending_aff.pop(0)
        fut.result()
        if slot_idx is not None:
            free_aff_slots.append(slot_idx)

    def _write_s1_strip_cpu(
        cz0: int,
        cz1: int,
        band_u8: Optional[np.ndarray],
        normal_i8: Optional[np.ndarray],
        mask_u8: Optional[np.ndarray],
    ) -> None:
        while len(pending_s1) >= runtime.ring_depth:
            _drain_one_s1()
        fut = s1_pool.submit(
            s1_writer.write_strip, cz0, cz1, my0, my1, mx0, mx1, band_u8, normal_i8, mask_u8
        )
        pending_s1.append((fut, None))

    def _write_s1_strip_gpu(
        cz0: int,
        cz1: int,
        band_u8_t: Optional[torch.Tensor],
        normal_i8_t: Optional[torch.Tensor],
        mask_u8_t: Optional[torch.Tensor],
    ) -> None:
        if band_u8_t is None or normal_i8_t is None or mask_u8_t is None:
            fut = s1_pool.submit(
                s1_writer.write_strip, cz0, cz1, my0, my1, mx0, mx1, None, None, None
            )
            pending_s1.append((fut, None))
            return
        while not free_s1_slots:
            _drain_one_s1()
        slot_idx = free_s1_slots.pop(0)
        slot = s1_pinned_slots[slot_idx]
        dz = cz1 - cz0
        assert d2h_stream is not None
        d2h_stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(d2h_stream):
            slot["band"][:dz].copy_(band_u8_t, non_blocking=True)
            slot["normal"][:, :dz].copy_(normal_i8_t, non_blocking=True)
            slot["mask"][:dz].copy_(mask_u8_t, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record(d2h_stream)
        band_u8_t.record_stream(d2h_stream)
        normal_i8_t.record_stream(d2h_stream)
        mask_u8_t.record_stream(d2h_stream)

        def _finish_write(ev_=ev, b_np=slot["band"][:dz].numpy(), n_np=slot["normal"][:, :dz].numpy(), m_np=slot["mask"][:dz].numpy()) -> None:
            ev_.synchronize()
            s1_writer.write_strip(cz0, cz1, my0, my1, mx0, mx1, b_np, n_np, m_np)

        pending_s1.append((s1_pool.submit(_finish_write), slot_idx))

    def _write_aff_strip_cpu(cz0_2: int, cz1_2: int, arr_u8: Optional[np.ndarray]) -> None:
        assert aff_pool is not None and aff_writer is not None
        while len(pending_aff) >= runtime.ring_depth:
            _drain_one_aff()
        fut = aff_pool.submit(
            aff_writer.write_strip_2vx,
            cz0_2, cz1_2, my0 // 2, my1 // 2, mx0 // 2, mx1 // 2, arr_u8,
        )
        pending_aff.append((fut, None))

    def _write_aff_strip_gpu(cz0_2: int, cz1_2: int, arr_u8_t: Optional[torch.Tensor]) -> None:
        assert aff_pool is not None and aff_writer is not None
        if arr_u8_t is None:
            fut = aff_pool.submit(
                aff_writer.write_strip_2vx,
                cz0_2, cz1_2, my0 // 2, my1 // 2, mx0 // 2, mx1 // 2, None,
            )
            pending_aff.append((fut, None))
            return
        while not free_aff_slots:
            _drain_one_aff()
        slot_idx = free_aff_slots.pop(0)
        slot = aff_pinned_slots[slot_idx]
        dz2 = cz1_2 - cz0_2
        assert d2h_stream is not None
        d2h_stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(d2h_stream):
            slot[:, :dz2].copy_(arr_u8_t, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record(d2h_stream)
        arr_u8_t.record_stream(d2h_stream)

        def _finish_aff(ev_=ev, a_np=slot[:, :dz2].numpy()) -> None:
            ev_.synchronize()
            aff_writer.write_strip_2vx(cz0_2, cz1_2, my0 // 2, my1 // 2, mx0 // 2, mx1 // 2, a_np)

        pending_aff.append((aff_pool.submit(_finish_aff), slot_idx))

    ran_tiles = 0
    skipped_tiles = 0
    t_gpu = 0.0
    keep_on_dev = accum_dev.type == "cuda"

    # Lazily load exact 3D dihedral TTA transforms only when TTA is enabled
    _tta_apply = None
    _tta_inv_scalar = None
    _tta_inv_normal = None
    if len(tta_modes) > 1 or (len(tta_modes) == 1 and tta_modes[0] != "id"):
        _tta_dir = str(_THIS_DIR.parent / "v2_exp_tta")
        if _tta_dir not in sys.path:
            sys.path.insert(0, _tta_dir)
        from tta_transforms import apply_tta_input, invert_tta_normal_xyz, invert_tta_scalar

        _tta_apply = apply_tta_input
        _tta_inv_scalar = invert_tta_scalar
        _tta_inv_normal = invert_tta_normal_xyz

    # Double-buffered pinned H2D staging so CPU slices batch k+1 while GPU computes batch k
    cur_h2d_slot = 0
    h2d_done_events: List[Optional[torch.cuda.Event]] = [None, None]
    gpu_timing_pairs: List[Tuple[torch.cuda.Event, torch.cuda.Event]] = []
    batch_coords: List[Tuple[int, int, int]] = []

    @torch.inference_mode()
    def _run_pending_batch() -> None:
        nonlocal ran_tiles, t_gpu, cur_h2d_slot
        b = len(batch_coords)
        if b == 0:
            return
        slot = cur_h2d_slot
        if device.type == "cuda":
            ev_start = torch.cuda.Event(enable_timing=True)
            ev_end = torch.cuda.Event(enable_timing=True)
            ev_start.record()
        else:
            t0 = time.perf_counter()

        if pad_to_batch_size and b < batch_size:
            # Pad partial Z-plane tail batches to fixed `batch_size` so `torch.compile`
            # compiles strictly ONCE and never recompiles or falls back to eager!
            # All layers (z-score, GroupNorm, LayerNorm, Conv3d, ViT) are strictly per-sample.
            runtime.h2d_hosts[slot][b:batch_size].copy_(runtime.h2d_hosts[slot][0:1].expand(batch_size - b, -1, -1, -1))
            t_in = runtime.h2d_hosts[slot].to(device, non_blocking=True)
        else:
            t_in = runtime.h2d_hosts[slot][:b].to(device, non_blocking=True)
        if device.type == "cuda":
            ev_h2d = torch.cuda.Event()
            ev_h2d.record()
            h2d_done_events[slot] = ev_h2d

        tz_cur = batch_coords[0][0]
        if len(tta_modes) > 1 and (tta_z_min < 0 or (tz_cur + tile_size // 2) >= tta_z_min):
            active_views = tta_modes
        elif len(tta_modes) == 1:
            active_views = tta_modes
        else:
            active_views = ("id",)

        for v_idx, tta_mode in enumerate(active_views):
            t_view = t_in if tta_mode == "id" else _tta_apply(t_in, tta_mode)  # type: ignore[misc]
            if use_bf16 and device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    band_logits, normal_xyz, emb = model(t_view)
            else:
                band_logits, normal_xyz, emb = model(t_view)

            if pad_to_batch_size and b < batch_size:
                band_logits = band_logits[:b]
                normal_xyz = normal_xyz[:b]
                if emb is not None:
                    emb = emb[:b]

            band_prob = band_logits[:, 0].float().sigmoid()
            normal_f32 = normal_xyz.float()
            if tta_mode != "id":
                band_prob = _tta_inv_scalar(band_prob, tta_mode)  # type: ignore[misc]
                normal_f32 = _tta_inv_normal(normal_f32, tta_mode)  # type: ignore[misc]

            # Capture face_embed_cache strictly on canonical `id` view so O(16) invariance stays 100% exact
            is_canon_face_view = (tta_mode == "id") or (v_idx == 0 and "id" not in active_views)
            if is_canon_face_view and face_cache_writer is not None and emb is not None:
                emb_fc = emb if tta_mode == "id" else _tta_inv_scalar(emb, tta_mode)  # type: ignore[misc]
                face_cache_writer.maybe_capture_batch(batch_coords, band_prob, emb_fc)

            if want_aff and emb is not None:
                emb_aff = emb if tta_mode == "id" else _tta_inv_scalar(emb, tta_mode)  # type: ignore[misc]
                aff_13 = compute_13dir_affinities(emb_aff, sigma=sigma)
            else:
                aff_13 = None

            if not keep_on_dev:
                band_prob = band_prob.cpu()
                normal_f32 = normal_f32.cpu()
                if aff_13 is not None:
                    aff_13 = aff_13.cpu()

            for idx, (ctz, cty, ctx) in enumerate(batch_coords):
                s1_acc.add_tile(ctz, cty, ctx, band_prob[idx], normal_f32[idx])
                if aff_acc is not None and aff_13 is not None:
                    aff_acc.add_tile(ctz, cty, ctx, aff_13[idx])

        if device.type == "cuda":
            ev_end.record()
            gpu_timing_pairs.append((ev_start, ev_end))
        else:
            t_gpu += time.perf_counter() - t0

        ran_tiles += b
        batch_coords.clear()
        cur_h2d_slot = 1 - cur_h2d_slot
        if device.type == "cuda" and h2d_done_events[cur_h2d_slot] is not None:
            h2d_done_events[cur_h2d_slot].synchronize()
            h2d_done_events[cur_h2d_slot] = None

    t_drain = 0.0
    try:
        for tz in zs:
            if batch_coords and batch_coords[-1][0] < tz:
                _run_pending_batch()
            s1_acc.flush_ready(
                tz,
                _ct_core_strip,
                None if use_async_d2h else _write_s1_strip_cpu,
                gpu_strip_hook=_on_s1_gpu_strip,
                skip_empty_d2h=True,
                gpu_write_callback=_write_s1_strip_gpu if use_async_d2h else None,
            )
            if aff_acc is not None:
                aff_acc.flush_ready(
                    tz,
                    _aff_fg_provider,
                    None if use_async_d2h else _write_aff_strip_cpu,
                    skip_empty_d2h=True,
                    gpu_write_callback=_write_aff_strip_gpu if use_async_d2h else None,
                )

            lz0 = tz - fz0
            lz1 = lz0 + tile_size
            for ty in ys:
                ly0 = ty - fy0
                ly1 = ly0 + tile_size
                for tx in xs:
                    lx0 = tx - fx0
                    lx1 = lx0 + tile_size
                    sub = ct_block[lz0:lz1, ly0:ly1, lx0:lx1]
                    if sub.shape != (tile_size, tile_size, tile_size):
                        pad = [(0, tile_size - s) for s in sub.shape]
                        sub = np.pad(sub, pad, mode="edge")
                    if int(np.count_nonzero(sub > ct_threshold)) < min_fg_voxels:
                        skipped_tiles += 1
                        continue
                    runtime.h2d_bufs[cur_h2d_slot][len(batch_coords)] = sub
                    batch_coords.append((tz, ty, tx))
                    if len(batch_coords) == batch_size:
                        _run_pending_batch()

        _run_pending_batch()
        s1_acc.flush_ready(
            None,
            _ct_core_strip,
            None if use_async_d2h else _write_s1_strip_cpu,
            gpu_strip_hook=_on_s1_gpu_strip,
            skip_empty_d2h=True,
            gpu_write_callback=_write_s1_strip_gpu if use_async_d2h else None,
        )
        if aff_acc is not None:
            aff_acc.flush_ready(
                None,
                _aff_fg_provider,
                None if use_async_d2h else _write_aff_strip_cpu,
                skip_empty_d2h=True,
                gpu_write_callback=_write_aff_strip_gpu if use_async_d2h else None,
            )

        if device.type == "cuda":
            torch.cuda.synchronize(device)
            for ev_s, ev_e in gpu_timing_pairs:
                t_gpu += ev_s.elapsed_time(ev_e) * 1e-3

        t_d0 = time.perf_counter()
        while pending_s1:
            _drain_one_s1()
        while pending_aff:
            _drain_one_aff()
        t_drain = time.perf_counter() - t_d0
    finally:
        s1_pool.shutdown(wait=True)
        if aff_pool is not None:
            aff_pool.shutdown(wait=True)
        if owns_runtime:
            runtime.close()

    return {
        "total_tiles": total_tiles,
        "ran_tiles": ran_tiles,
        "skipped_tiles": skipped_tiles,
        "gpu_seconds": t_gpu,
        "write_drain_seconds": t_drain,
        "accum_device": str(accum_dev),
    }


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--scan-url", default=DEFAULT_SCAN_URL, help="Input L0 uint8 CT Zarr URL or path")
    p.add_argument("--scroll", default="PHerc0211", help="Scroll identifier stored in .zattrs")
    p.add_argument("--voxel-um", type=float, default=DEFAULT_VOXEL_UM)
    p.add_argument("--output", required=True, help="Output Stage 1 Zarr v2 directory (band, normal, ct_mask)")
    p.add_argument("--embed-output", default=None, help="Output Stage 1B 2-vx affinity Zarr v2 directory (omit for Stage 1 only)")
    p.add_argument("--preset", choices=sorted(PRESETS), default=None)
    p.add_argument("--bbox", type=int, nargs=6, metavar=("Z0", "Z1", "Y0", "Y1", "X0", "X1"), default=None)

    # Unified model configuration (supports both atlas-mini-h + embed2vx AND joint atlas-large!)
    p.add_argument("--model-type", choices=("auto", "atlas_mini_h", "atlas_large"), default="auto")
    p.add_argument("--atlas-large-checkpoint", default=None, help="Joint atlas-large checkpoint (.pt)")
    p.add_argument("--head-checkpoint", default=None, help="Trained embed2vx_best.pt checkpoint for atlas-mini-h")
    p.add_argument("--atlas-repo", default="/home/ubuntu/qual-reverse-eng/repos/atlas-mini-h")
    p.add_argument("--dinovol-path", default="/home/ubuntu/qual-reverse-eng/repos/atlas-mini-h/villa/dinovol")
    p.add_argument("--weights-path", default="/home/ubuntu/qual-reverse-eng/weights/atlas-mini-h/atlas-mini-h.safetensors")
    p.add_argument("--base-checkpoint", default="/home/ubuntu/qual-reverse-eng/weights/dinovol-781k/g256_compass_qknorm_checkpoint_step_781000.pt")

    p.add_argument("--tile-size", type=int, default=128)
    p.add_argument("--stride", type=int, default=96)
    p.add_argument("--border-crop", type=int, default=4)
    p.add_argument("--chunk-size", type=int, default=128)
    p.add_argument("--slab-z", type=int, default=640)
    p.add_argument("--block-yx", type=int, default=1280)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--ct-threshold", type=int, default=5)
    p.add_argument("--normal-min-band", type=int, default=15)
    p.add_argument("--band-gate", type=int, default=10, help="Gate 2-vx affinity to 0 where 2x2x2 max(band) < band_gate")
    p.add_argument("--sigma", type=float, default=DEFAULT_AFFINITY_SIGMA)
    p.add_argument("--accum-device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--min-fg-voxels", type=int, default=64)
    p.add_argument("--workers", type=int, default=32, help="Parallel threads for S3/Zarr chunk fetching")
    p.add_argument("--write-workers", type=int, default=8, help="Parallel Blosc-Zstd chunk compression threads per Zarr writer")
    p.add_argument("--clevel", type=int, default=1, help="Blosc-Zstd compression level (1=fast lossless, 3=smaller)")
    p.add_argument("--no-l4-mask", action="store_true")
    p.add_argument("--compile", action="store_true", help="Enable torch.compile on fused model")
    p.add_argument(
        "--compile-mode",
        choices=("default", "max-autotune-no-cudagraphs", "reduce-overhead", "max-autotune"),
        default="default",
        help="torch.compile mode when --compile is set (always keeps emulate_precision_casts=True)",
    )
    p.add_argument(
        "--channels-last-3d",
        action="store_true",
        help="Convert 3D conv decoder/embed head to channels_last_3d (NDHWC) for Hopper Tensor Cores",
    )
    p.add_argument(
        "--face-embed-cache",
        default=None,
        help="Optional directory to write O(16)-invariant cube-face sparse 2-vx embedding cache (.femb)",
    )
    p.add_argument("--face-cache-cube-size", type=int, default=640)
    p.add_argument("--face-cache-half-width", type=int, default=24)
    p.add_argument("--face-cache-band-thr", type=float, default=0.25)
    p.add_argument("--face-cache-phase-zyx", type=str, default="0,0,0")
    p.add_argument("--face-cache-fp16", action="store_true", help="Store face cache embeddings in fp16 instead of int8")
    p.add_argument(
        "--tta",
        type=str,
        default="none",
        help="Optional 3D dihedral TTA preset (none|mirror_x|rot90_4|mirror_xy|mirror_xyz|mirror_rot90) or comma-separated modes",
    )
    p.add_argument(
        "--tta-z-min",
        type=int,
        default=-1,
        help="Optional minimum Z coordinate (L0) to activate --tta (-1 = all Z; e.g. 10240 for selective upper-Z TTA)",
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--stats-json", default=None, help="Optional path to write structured timing/VRAM summary JSON")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if args.bbox is not None:
        bbox = tuple(int(v) for v in args.bbox)
    elif args.preset is not None:
        bbox = PRESETS[args.preset]
    else:
        raise SystemExit("Specify either --preset or --bbox")

    want_aff = args.embed_output is not None
    if want_aff:
        assert all(v % 2 == 0 for v in bbox), f"BBox must be even-aligned for 2-vx affinity: {bbox}"

    if args.tta and args.tta != "none":
        _tta_dir = str(_THIS_DIR.parent / "v2_exp_tta")
        if _tta_dir not in sys.path:
            sys.path.insert(0, _tta_dir)
        from tta_transforms import resolve_tta_modes

        tta_modes = tuple(resolve_tta_modes(args.tta))
    else:
        tta_modes = ("id",)

    print(f"[stage1+1b:fused] Opening CT source: {args.scan_url}", flush=True)
    reader = ZarrCTReader(
        args.scan_url,
        ct_threshold=args.ct_threshold,
        use_l4_mask=not args.no_l4_mask,
    )
    vol_shape = reader.shape
    z0, z1, y0, y1, x0, x1 = (
        max(0, bbox[0]), min(vol_shape[0], bbox[1]),
        max(0, bbox[2]), min(vol_shape[1], bbox[3]),
        max(0, bbox[4]), min(vol_shape[2], bbox[5]),
    )
    bbox = (z0, z1, y0, y1, x0, x1)
    macro_tiles = enumerate_macro_tiles(bbox, args.slab_z, args.block_yx)

    planned = []
    for mt in macro_tiles:
        fetch_bbox, tile_axes = dynamic_fetch_bounds(
            mt, vol_shape, args.tile_size, args.stride, args.border_crop
        )
        has_fg = reader.region_might_have_fg(*fetch_bbox)
        planned.append((mt, fetch_bbox, tile_axes, has_fg))

    n_fg_mt = sum(1 for _, _, _, fg in planned if fg)
    total_grid_tiles = sum(
        len(ax[0]) * len(ax[1]) * len(ax[2]) for _, _, ax, fg in planned if fg
    )
    print(
        f"[stage1+1b:fused] Volume={vol_shape} | BBox={bbox} | L4={'ON' if reader.l4_mask is not None else 'OFF'} | "
        f"Macro-tiles={n_fg_mt}/{len(planned)} (slab_z={args.slab_z}, block_yx={args.block_yx}) | "
        f"Max tiles={total_grid_tiles:,} | dual_embed={'ON' if want_aff else 'OFF'}",
        flush=True,
    )
    if args.dry_run:
        return 0

    device = torch.device(args.device)
    t_load0 = time.perf_counter()
    model, model_info = load_fused_model(
        model_type=args.model_type,
        atlas_large_checkpoint=args.atlas_large_checkpoint,
        atlas_repo=args.atlas_repo,
        dinovol_path=args.dinovol_path,
        weights_path=args.weights_path,
        base_checkpoint=args.base_checkpoint,
        head_checkpoint=args.head_checkpoint,
        device=device,
        compile_model=args.compile,
        compile_mode=args.compile_mode,
        channels_last_3d=args.channels_last_3d,
    )
    load_s = time.perf_counter() - t_load0
    print(f"[stage1+1b:fused] Loaded model in {load_s:.1f}s: {model_info}", flush=True)

    if (want_aff or args.face_embed_cache) and not model_info.get("has_embed", False):
        raise ValueError(
            "--embed-output / --face-embed-cache requested, but loaded model has no embedding head "
            "(pass --head-checkpoint for atlas-mini-h or --atlas-large-checkpoint for atlas-large)"
        )

    face_cache_writer = None
    if args.face_embed_cache:
        _perf_r2_dir = str(_THIS_DIR.parent / "perf_r2")
        if _perf_r2_dir not in sys.path:
            sys.path.insert(0, _perf_r2_dir)
        from face_embed_cache import FaceEmbedCacheWriter

        fc_phase_parts = tuple(int(v.strip()) for v in args.face_cache_phase_zyx.split(","))
        if len(fc_phase_parts) != 3:
            raise ValueError(f"--face-cache-phase-zyx must have 3 ints, got {args.face_cache_phase_zyx!r}")
        face_cache_writer = FaceEmbedCacheWriter(
            args.face_embed_cache,
            bbox_origin_zyx=(bbox[0], bbox[2], bbox[4]),
            cube_size=args.face_cache_cube_size,
            stride=args.stride,
            tile_size=args.tile_size,
            half_width_l0=args.face_cache_half_width,
            band_thr=args.face_cache_band_thr,
            quantize_int8=not args.face_cache_fp16,
            embed_dim=int(model_info.get("embed_dim", DEFAULT_EMBED_DIM)),
            phase_zyx=fc_phase_parts,  # type: ignore[arg-type]
        )
        print(
            f"[stage1+1b:fused] FaceEmbedCache ON -> {args.face_embed_cache} "
            f"(cube={args.face_cache_cube_size}, ±{args.face_cache_half_width}vx, "
            f"{'fp16' if args.face_cache_fp16 else 'int8'}, phase={fc_phase_parts})",
            flush=True,
        )

    model_repo_tag = (
        f"atlas-large:{Path(model_info['checkpoint']).name}"
        if model_info["model_type"] == "atlas_large"
        else "Qualzz20/atlas-mini-h"
    )
    s1_meta = {
        "scroll": args.scroll,
        "scan_url": args.scan_url,
        "voxel_um": args.voxel_um,
        "ct_mask_threshold": args.ct_threshold,
        "normal_min_band": args.normal_min_band,
        "model_repo": model_repo_tag,
        "model_type": model_info["model_type"],
        "base_model_repo": "scrollprize/g256_compassrope_qknorm_step_781000",
        "tile_size": args.tile_size,
        "stride": args.stride,
        "border_crop": args.border_crop,
        "slab_z": args.slab_z,
        "block_yx": args.block_yx,
        "batch_size": args.batch_size,
        "precision": "fp32" if args.no_bf16 else "bf16",
        "fused_stage1_1b": want_aff,
    }
    if tta_modes != ("id",):
        s1_meta["tta"] = args.tta
        s1_meta["tta_modes"] = list(tta_modes)
        s1_meta["tta_z_min"] = int(args.tta_z_min)
        print(
            f"[stage1+1b:fused] Dihedral TTA ON: preset={args.tta} modes={list(tta_modes)} tta_z_min={args.tta_z_min}",
            flush=True,
        )
    s1_writer = Stage1ZarrWriter(
        args.output,
        bbox_zyx=bbox,
        chunk_size=args.chunk_size,
        resume=args.resume,
        clevel=args.clevel,
        write_empty_chunks=False,
        write_workers=args.write_workers,
        metadata=s1_meta,
    )

    aff_writer = None
    if want_aff:
        aff_writer = AffinityZarrWriter(
            args.embed_output,
            bbox_l0=bbox,
            chunk_2vx=args.chunk_size // 2,
            resume=args.resume,
            clevel=args.clevel,
            write_empty_chunks=False,
            write_workers=args.write_workers,
            metadata={
                "scroll": args.scroll,
                "scan_url": args.scan_url,
                "voxel_um": args.voxel_um,
                "sigma": args.sigma,
                "affinity_sigma": args.sigma,
                "embed_dim": int(model_info.get("embed_dim", DEFAULT_EMBED_DIM)),
                "model_type": model_info["model_type"],
                "embed_checkpoint": str(args.atlas_large_checkpoint or args.head_checkpoint or ""),
                "band_gate": args.band_gate,
                "tile_size": args.tile_size,
                "stride": args.stride,
                "border_crop": args.border_crop,
                "fused_stage1_1b": True,
            },
        )

    todo = []
    skipped_resume = 0
    skipped_air_mt = 0
    for mt, fetch_bbox, tile_axes, has_fg in planned:
        s1_done = s1_writer.is_completed(mt)
        aff_done = True if aff_writer is None else aff_writer.is_completed(mt)
        if s1_done and aff_done:
            skipped_resume += 1
            continue
        if not has_fg:
            s1_writer.mark_completed(mt)
            if aff_writer is not None:
                aff_writer.mark_completed(mt)
            skipped_air_mt += 1
            continue
        todo.append((mt, fetch_bbox, tile_axes))

    print(
        f"[stage1+1b:fused] Resume skipped={skipped_resume}, L4 air={skipped_air_mt}, Remaining={len(todo)}",
        flush=True,
    )
    if not todo:
        print("[stage1+1b:fused] All macro-tiles already complete!", flush=True)
        return 0

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t_wall0 = time.perf_counter()
    cum_ran = 0
    cum_skipped = 0
    cum_fetch_s = 0.0
    cum_fetch_wait_s = 0.0
    cum_gpu_s = 0.0
    cum_drain_s = 0.0

    def _fetch(fb: Tuple[int, int, int, int, int, int]) -> Tuple[np.ndarray, float]:
        ts = time.perf_counter()
        arr = reader.fetch_block(*fb, workers=args.workers)
        return arr, time.perf_counter() - ts

    runtime = _FusedRuntimeCache(device, args.batch_size, args.tile_size, ring_depth=4)
    face_cache_manifest = None
    try:
        with ThreadPoolExecutor(max_workers=1) as prefetcher:
            next_fut = prefetcher.submit(_fetch, todo[0][1])

            for idx, (mt, fetch_bbox, tile_axes) in enumerate(todo):
                t_wait0 = time.perf_counter()
                ct_block, fetch_s = next_fut.result()
                wait_s = time.perf_counter() - t_wait0
                if idx + 1 < len(todo):
                    next_fut = prefetcher.submit(_fetch, todo[idx + 1][1])

                t_mt0 = time.perf_counter()
                stats = process_macro_tile_fused(
                    macro_bbox=mt,
                    fetch_bbox=fetch_bbox,
                    tile_axes=tile_axes,
                    ct_block=ct_block,
                    vol_shape=vol_shape,
                    model=model,
                    s1_writer=s1_writer,
                    aff_writer=aff_writer,
                    device=device,
                    tile_size=args.tile_size,
                    stride=args.stride,
                    border_crop=args.border_crop,
                    chunk_z=args.chunk_size,
                    batch_size=args.batch_size,
                    ct_threshold=args.ct_threshold,
                    normal_min_band=args.normal_min_band,
                    band_gate=args.band_gate,
                    sigma=args.sigma,
                    min_fg_voxels=args.min_fg_voxels,
                    use_bf16=not args.no_bf16,
                    accum_device_mode=args.accum_device,
                    runtime=runtime,
                    face_cache_writer=face_cache_writer,
                    pad_to_batch_size=bool(args.compile),
                    tta_modes=tta_modes,
                    tta_z_min=int(args.tta_z_min),
                )
                s1_writer.mark_completed(mt)
                if aff_writer is not None:
                    aff_writer.mark_completed(mt)
                if face_cache_writer is not None:
                    face_cache_writer.flush()
                del ct_block

                mt_s = time.perf_counter() - t_mt0
                cum_ran += stats["ran_tiles"]
                cum_skipped += stats["skipped_tiles"]
                cum_fetch_s += fetch_s
                cum_fetch_wait_s += wait_s
                cum_gpu_s += stats["gpu_seconds"]
                cum_drain_s += stats["write_drain_seconds"]
                elapsed = time.perf_counter() - t_wall0
                rate = stats["ran_tiles"] / max(stats["gpu_seconds"], 1e-6)
                eta_s = (elapsed / (idx + 1)) * (len(todo) - idx - 1)
                vram_gb = (
                    torch.cuda.max_memory_allocated(device) / (1024**3)
                    if device.type == "cuda"
                    else 0.0
                )
                print(
                    f"[stage1+1b:fused] [{idx+1}/{len(todo)}] mt={mt} | fetch={fetch_s:.1f}s(wait={wait_s:.1f}s) "
                    f"proc={mt_s:.1f}s(gpu={stats['gpu_seconds']:.1f}s) | tiles={stats['ran_tiles']}/{stats['total_tiles']} "
                    f"({rate:.1f} blk/s) | vram={vram_gb:.1f}GB | elapsed={elapsed/60:.1f}m eta={eta_s/60:.1f}m",
                    flush=True,
                )
    finally:
        if face_cache_writer is not None:
            face_cache_manifest = face_cache_writer.flush()
        runtime.close()
        s1_writer.close()
        if aff_writer is not None:
            aff_writer.close()

    total_s = time.perf_counter() - t_wall0
    peak_vram_gb = (
        torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
    )
    summary = {
        "bbox_zyx": list(bbox),
        "model_info": model_info,
        "load_seconds": round(load_s, 3),
        "wall_seconds": round(total_s, 3),
        "ct_fetch_seconds_sum": round(cum_fetch_s, 3),
        "ct_fetch_exposed_wait_seconds": round(cum_fetch_wait_s, 3),
        "gpu_infer_seconds": round(cum_gpu_s, 3),
        "write_drain_seconds": round(cum_drain_s, 3),
        "ran_tiles": int(cum_ran),
        "skipped_tiles": int(cum_skipped),
        "tiles_per_sec_gpu": round(cum_ran / max(cum_gpu_s, 1e-6), 2),
        "tiles_per_sec_wall": round(cum_ran / max(total_s, 1e-6), 2),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "stage1_output": str(args.output),
        "embed_output": str(args.embed_output) if args.embed_output else None,
        "tta": {"preset": args.tta, "modes": list(tta_modes), "tta_z_min": int(args.tta_z_min)},
        "face_embed_cache": (
            {
                "dir": str(args.face_embed_cache),
                "n_tiles_saved": int(face_cache_manifest.get("n_tiles_saved", 0)),
                "n_voxels_saved": int(face_cache_manifest.get("n_voxels_saved", 0)),
                "total_bytes": int(face_cache_manifest.get("total_bytes", 0)),
                "n_shards": len(face_cache_manifest.get("shards", {})),
            }
            if face_cache_manifest is not None
            else None
        ),
    }
    stats_path = Path(args.stats_json) if args.stats_json else (Path(args.output) / "fused_timing.json")
    stats_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[stage1+1b:fused] DONE in {total_s/60:.2f} min (gpu={cum_gpu_s/60:.2f}m, fetch_wait={cum_fetch_wait_s:.1f}s, "
        f"vram_peak={peak_vram_gb:.1f}GB) | ran={cum_ran:,} tiles -> {args.output}"
        + (f" + {args.embed_output}" if args.embed_output else ""),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
