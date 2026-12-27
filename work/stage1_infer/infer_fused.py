#!/usr/bin/env python3
"""Fused Single-Pass Stage 1 + Stage 1B Inference Engine (GH200).

Computes full-resolution `band` + sign-invariant structure-tensor `normal`
(Stage 1 Zarr v2) AND 13-direction 2-vx rotation-invariant embedding `affinity`
(Stage 1B Zarr v2) in a SINGLE pass over the CT volume and a SINGLE DINOvol ViT
backbone forward pass per `128^3` tile!

Supports BOTH:
  - `atlas-mini-h` + `embed2vx_best.pt` (`--weights-path ... --head-checkpoint ...`)
  - Joint `surface-model` checkpoints (`--surface-model-checkpoint ...`)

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
import os
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
from gpu_tile_postproc import (
    box_fg_upper_bound,
    build_coarse_fg_integral,
    gpu_build_fg_integral,
    gpu_gather_tile_batch,
    triton_compute_13dir_affinities,
)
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
    tta_uncertain_thr: float = 0.0,
    tta_band_normal_only: bool = False,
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

    # Upload macro-tile CT block ONCE to GPU (~2.8 GB, ~6 ms over GH200 NVLink-C2C!) when CUDA is active:
    # eliminates ~2.5s CPU fg_integral + ~1.5s CPU tile memcpy per macro-tile!
    ct_gpu: Optional[torch.Tensor] = None
    if device.type == "cuda":
        ct_c = ct_block if ct_block.flags.c_contiguous else np.ascontiguousarray(ct_block)
        ct_gpu = torch.from_numpy(ct_c).to(device, non_blocking=True)

    # Double-buffered pinned H2D staging (used on CPU fallback; GPU uses zero-copy `ct_gpu` gather!)
    cur_h2d_slot = 0
    h2d_done_events: List[Optional[torch.cuda.Event]] = [None, None]
    gpu_timing_pairs: List[Tuple[torch.cuda.Event, torch.cuda.Event]] = []
    batch_coords: List[Tuple[int, int, int]] = []
    tta_skipped_tiles = 0
    tta_extra_views_ran = 0
    use_triton_aff = device.type == "cuda"

    # Optional secondary queue for confidence-gated selective upper-Z TTA (`--tta-uncertain-thr > 0`)
    sel_tta_coords: List[Tuple[int, int, int]] = []
    sel_tta_host = (
        torch.empty((batch_size, tile_size, tile_size, tile_size), dtype=torch.uint8, pin_memory=(device.type == "cuda"))
        if (tta_uncertain_thr > 0.0 and len(tta_modes) > 1 and ct_gpu is None)
        else None
    )
    use_sel_tta_mode = (tta_uncertain_thr > 0.0 and len(tta_modes) > 1)

    def _tta_active_for_tz(tz_val: int) -> Tuple[str, ...]:
        if len(tta_modes) > 1 and (tta_z_min < 0 or (tz_val + tile_size // 2) >= tta_z_min):
            return tta_modes
        if len(tta_modes) == 1:
            return tta_modes
        return ("id",)

    @torch.inference_mode()
    def _flush_sel_tta_batch(extra_views: Tuple[str, ...]) -> None:
        nonlocal tta_extra_views_ran, t_gpu
        b_ex = len(sel_tta_coords)
        if b_ex == 0:
            return
        if device.type == "cuda":
            ev_s = torch.cuda.Event(enable_timing=True)
            ev_e = torch.cuda.Event(enable_timing=True)
            ev_s.record()
        else:
            t0 = time.perf_counter()

        if ct_gpu is not None:
            local_ex = [(ctz - fz0, cty - fy0, ctx - fx0) for (ctz, cty, ctx) in sel_tta_coords]
            t_in_ex = gpu_gather_tile_batch(
                ct_gpu, local_ex, tile_size, pad_to_batch_size=(batch_size if pad_to_batch_size else 0)
            )
        else:
            assert sel_tta_host is not None
            if pad_to_batch_size and b_ex < batch_size:
                sel_tta_host[b_ex:batch_size].copy_(sel_tta_host[0:1].expand(batch_size - b_ex, -1, -1, -1))
                t_in_ex = sel_tta_host.to(device, non_blocking=True)
            else:
                t_in_ex = sel_tta_host[:b_ex].to(device, non_blocking=True)

        for tta_mode in extra_views:
            t_view = _tta_apply(t_in_ex, tta_mode)  # type: ignore[misc]
            if use_bf16 and device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    band_logits, normal_xyz, emb = model(t_view)
            else:
                band_logits, normal_xyz, emb = model(t_view)
            if pad_to_batch_size and b_ex < batch_size:
                band_logits = band_logits[:b_ex]
                normal_xyz = normal_xyz[:b_ex]
                if emb is not None:
                    emb = emb[:b_ex]
            band_prob = _tta_inv_scalar(band_logits[:, 0].float().sigmoid(), tta_mode)  # type: ignore[misc]
            normal_f32 = _tta_inv_normal(normal_xyz.float(), tta_mode)  # type: ignore[misc]
            if want_aff and emb is not None:
                emb_aff = _tta_inv_scalar(emb, tta_mode)  # type: ignore[misc]
                aff_13 = triton_compute_13dir_affinities(emb_aff, sigma=sigma) if use_triton_aff else compute_13dir_affinities(emb_aff, sigma=sigma)
            else:
                aff_13 = None
            if not keep_on_dev:
                band_prob = band_prob.cpu()
                normal_f32 = normal_f32.cpu()
                if aff_13 is not None:
                    aff_13 = aff_13.cpu()
            for idx, (ctz, cty, ctx) in enumerate(sel_tta_coords):
                s1_acc.add_tile(ctz, cty, ctx, band_prob[idx], normal_f32[idx])
                if aff_acc is not None and aff_13 is not None:
                    aff_acc.add_tile(ctz, cty, ctx, aff_13[idx])
            tta_extra_views_ran += b_ex

        if device.type == "cuda":
            ev_e.record()
            gpu_timing_pairs.append((ev_s, ev_e))
        else:
            t_gpu += time.perf_counter() - t0
        sel_tta_coords.clear()

    @torch.inference_mode()
    def _run_pending_batch() -> None:
        nonlocal ran_tiles, t_gpu, cur_h2d_slot, tta_skipped_tiles, tta_extra_views_ran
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

        if ct_gpu is not None:
            local_c = [(ctz - fz0, cty - fy0, ctx - fx0) for (ctz, cty, ctx) in batch_coords]
            t_in = gpu_gather_tile_batch(
                ct_gpu, local_c, tile_size, pad_to_batch_size=(batch_size if pad_to_batch_size else 0)
            )
        else:
            if pad_to_batch_size and b < batch_size:
                runtime.h2d_hosts[slot][b:batch_size].copy_(runtime.h2d_hosts[slot][0:1].expand(batch_size - b, -1, -1, -1))
                t_in = runtime.h2d_hosts[slot].to(device, non_blocking=True)
            else:
                t_in = runtime.h2d_hosts[slot][:b].to(device, non_blocking=True)
            if device.type == "cuda":
                ev_h2d = torch.cuda.Event()
                ev_h2d.record()
                h2d_done_events[slot] = ev_h2d

        active_views = _tta_active_for_tz(batch_coords[0][0])
        use_selective_tta = use_sel_tta_mode and (len(active_views) > 1) and (active_views[0] == "id")
        views_now = ("id",) if use_selective_tta else active_views

        views_band: List[torch.Tensor] = []
        views_nrm: List[torch.Tensor] = []
        views_aff: List[Optional[torch.Tensor]] = []
        uncertain_flags: Optional[List[bool]] = None

        can_skip_embed = bool(tta_band_normal_only and hasattr(model, "fast_decoder"))
        for v_idx, tta_mode in enumerate(views_now):
            t_view = t_in if tta_mode == "id" else _tta_apply(t_in, tta_mode)  # type: ignore[misc]
            skip_emb_now = bool(can_skip_embed and tta_mode != "id")
            if use_bf16 and device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    band_logits, normal_xyz, emb = model(t_view, skip_embed=True) if skip_emb_now else model(t_view)
            else:
                band_logits, normal_xyz, emb = model(t_view, skip_embed=True) if skip_emb_now else model(t_view)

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
            is_canon_face_view = (tta_mode == "id") or (v_idx == 0 and "id" not in views_now)
            if is_canon_face_view and face_cache_writer is not None and emb is not None:
                emb_fc = emb if tta_mode == "id" else _tta_inv_scalar(emb, tta_mode)  # type: ignore[misc]
                face_cache_writer.maybe_capture_batch(batch_coords, band_prob, emb_fc, stride=stride)

            if want_aff and emb is not None:
                emb_aff = emb if tta_mode == "id" else _tta_inv_scalar(emb, tta_mode)  # type: ignore[misc]
                aff_13 = triton_compute_13dir_affinities(emb_aff, sigma=sigma) if use_triton_aff else compute_13dir_affinities(emb_aff, sigma=sigma)
            else:
                aff_13 = None

            # Confidence-gated selective upper-Z TTA: screen uncertain tiles on GPU!
            if use_selective_tta and tta_mode == "id":
                pos = band_prob >= 0.15
                weak = pos & (band_prob < 0.55)
                pos_cnt = pos.sum(dim=(1, 2, 3))
                weak_cnt = weak.sum(dim=(1, 2, 3))
                unc_t = (pos_cnt >= 256) & (weak_cnt.float() >= (tta_uncertain_thr * pos_cnt.float()))
                uncertain_flags = unc_t.tolist()

            if not keep_on_dev:
                band_prob = band_prob.cpu()
                normal_f32 = normal_f32.cpu()
                if aff_13 is not None:
                    aff_13 = aff_13.cpu()

            views_band.append(band_prob)
            views_nrm.append(normal_f32)
            views_aff.append(aff_13)

            if tta_mode != "id":
                tta_extra_views_ran += b

        # Accumulate tile-by-tile (outer) across TTA views (inner) so `ctz` stays strictly monotonic
        # even when `batch_coords` spans two Z planes, preserving bit-exact 3x3 structure-tensor blending!
        n_extra_views = len(active_views) - 1
        for idx, (ctz, cty, ctx) in enumerate(batch_coords):
            for v_idx in range(len(views_band)):
                s1_acc.add_tile(ctz, cty, ctx, views_band[v_idx][idx], views_nrm[v_idx][idx])
                if aff_acc is not None and views_aff[v_idx] is not None:
                    aff_acc.add_tile(ctz, cty, ctx, views_aff[v_idx][idx])  # type: ignore[index]
            if uncertain_flags is not None:
                if uncertain_flags[idx]:
                    if sel_tta_host is not None:
                        sel_tta_host[len(sel_tta_coords)].copy_(runtime.h2d_hosts[slot][idx])
                    sel_tta_coords.append((ctz, cty, ctx))
                    if len(sel_tta_coords) == batch_size:
                        _flush_sel_tta_batch(active_views[1:])
                else:
                    # Match uniform `len(active_views)` blend weight across confident & uncertain tiles
                    for _ in range(n_extra_views):
                        s1_acc.add_tile(ctz, cty, ctx, views_band[0][idx], views_nrm[0][idx])
                        if aff_acc is not None and views_aff[0] is not None:
                            aff_acc.add_tile(ctz, cty, ctx, views_aff[0][idx])  # type: ignore[index]
                    tta_skipped_tiles += 1

        if device.type == "cuda":
            ev_end.record()
            gpu_timing_pairs.append((ev_start, ev_end))
        else:
            t_gpu += time.perf_counter() - t0

        ran_tiles += b
        batch_coords.clear()
        if ct_gpu is None:
            cur_h2d_slot = 1 - cur_h2d_slot
            if device.type == "cuda" and h2d_done_events[cur_h2d_slot] is not None:
                h2d_done_events[cur_h2d_slot].synchronize()
                h2d_done_events[cur_h2d_slot] = None

    # Build O(1) 8-vx block foreground integral table ONCE per macro-tile (~2 ms on GPU vs 2.5s on CPU!)
    fg_cell = 8
    fg_ps = gpu_build_fg_integral(ct_gpu, ct_threshold, cell=fg_cell) if ct_gpu is not None else build_coarse_fg_integral(ct_block, ct_threshold, cell=fg_cell)

    t_drain = 0.0
    try:
        for tz in zs:
            # Flush pending batch before changing TTA regime, advancing Z in selective-TTA mode,
            # or whenever an accumulator Z-chunk is ready to flush
            need_flush_for_tta = bool(batch_coords) and (_tta_active_for_tz(batch_coords[0][0]) != _tta_active_for_tz(tz))
            need_flush_for_sel_z = use_sel_tta_mode and (
                (bool(batch_coords) and batch_coords[-1][0] < tz)
                or (bool(sel_tta_coords) and sel_tta_coords[-1][0] < tz)
            )
            next_b_z = min(mz1, mz0 + (((s1_acc.next_flush_z - mz0) // chunk_z) + 1) * chunk_z)
            eff_next_lo = 0 if tz == 0 else (tz + border_crop)
            need_flush_for_ring = (s1_acc.next_flush_z < mz1) and (eff_next_lo >= next_b_z)
            if (batch_coords or sel_tta_coords) and (need_flush_for_tta or need_flush_for_sel_z or need_flush_for_ring):
                if batch_coords:
                    _run_pending_batch()
                if sel_tta_coords:
                    _flush_sel_tta_batch(_tta_active_for_tz(sel_tta_coords[0][0])[1:])

            if need_flush_for_ring:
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
            wz_lo = 0 if tz == 0 else border_crop
            wz_hi = tile_size if (tz + tile_size >= vol_shape[0]) else (tile_size - border_crop)
            cz_lo = max(tz + wz_lo, mz0) - fz0
            cz_hi = min(tz + wz_hi, mz1) - fz0
            if cz_lo >= cz_hi:
                skipped_tiles += len(ys) * len(xs)
                continue

            for ty in ys:
                ly0 = ty - fy0
                ly1 = ly0 + tile_size
                wy_lo = 0 if ty == 0 else border_crop
                wy_hi = tile_size if (ty + tile_size >= vol_shape[1]) else (tile_size - border_crop)
                cy_lo = max(ty + wy_lo, my0) - fy0
                cy_hi = min(ty + wy_hi, my1) - fy0
                if cy_lo >= cy_hi:
                    skipped_tiles += len(xs)
                    continue

                for tx in xs:
                    lx0 = tx - fx0
                    lx1 = lx0 + tile_size
                    wx_lo = 0 if tx == 0 else border_crop
                    wx_hi = tile_size if (tx + tile_size >= vol_shape[2]) else (tile_size - border_crop)
                    cx_lo = max(tx + wx_lo, mx0) - fx0
                    cx_hi = min(tx + wx_hi, mx1) - fx0
                    if cx_lo >= cx_hi:
                        skipped_tiles += 1
                        continue

                    # Fast O(1) GPU-computed integral pre-screen (exact on 8-vx-aligned stride=96/104/112!)
                    fg_est = box_fg_upper_bound(fg_ps, lz0, lz1, ly0, ly1, lx0, lx1, cell=fg_cell)
                    if fg_est < min_fg_voxels:
                        skipped_tiles += 1
                        continue
                    if box_fg_upper_bound(fg_ps, cz_lo, cz_hi, cy_lo, cy_hi, cx_lo, cx_hi, cell=fg_cell) == 0:
                        skipped_tiles += 1
                        continue

                    if ct_gpu is None:
                        sub = ct_block[lz0:lz1, ly0:ly1, lx0:lx1]
                        if sub.shape != (tile_size, tile_size, tile_size):
                            pad = [(0, tile_size - s) for s in sub.shape]
                            sub = np.pad(sub, pad, mode="edge")
                        if int(np.count_nonzero(sub > ct_threshold)) < min_fg_voxels:
                            skipped_tiles += 1
                            continue
                        runtime.h2d_bufs[cur_h2d_slot][len(batch_coords)] = sub
                    elif (lz0 % fg_cell != 0) or (ly0 % fg_cell != 0) or (lx0 % fg_cell != 0):
                        # Only check exact count on rare unaligned edge tiles
                        sub = ct_block[lz0:lz1, ly0:ly1, lx0:lx1]
                        if int(np.count_nonzero(sub > ct_threshold)) < min_fg_voxels:
                            skipped_tiles += 1
                            continue

                    batch_coords.append((tz, ty, tx))
                    if len(batch_coords) == batch_size:
                        _run_pending_batch()

        _run_pending_batch()
        if sel_tta_coords:
            _flush_sel_tta_batch(_tta_active_for_tz(sel_tta_coords[0][0])[1:])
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
        ct_gpu = None
        s1_pool.shutdown(wait=True)
        if aff_pool is not None:
            aff_pool.shutdown(wait=True)
        if owns_runtime:
            runtime.close()

    return {
        "total_tiles": total_tiles,
        "ran_tiles": ran_tiles,
        "skipped_tiles": skipped_tiles,
        "tta_skipped_tiles": tta_skipped_tiles,
        "tta_extra_views_ran": tta_extra_views_ran,
        "gpu_seconds": t_gpu,
        "write_drain_seconds": t_drain,
        "accum_device": str(accum_dev),
    }


def resolve_macro_tile_stride(
    macro_bbox: Tuple[int, int, int, int, int, int],
    *,
    stride: int,
    stride_clean: int = 0,
    tta_z_min: int = -1,
) -> int:
    """Select adaptive scroll-agnostic stride for a macro-tile.

    When `stride_clean > 0` and `tta_z_min > 0`, macro-tiles strictly below `tta_z_min`
    (`macro_bbox[1] <= tta_z_min`, clean mid-scroll wraps) use `stride_clean` (e.g. 112,
    1.66x fewer tiles, verified <=1% parity on Locked Slab A), while macro-tiles intersecting
    `z >= tta_z_min` (tight-wrap upper-Z) keep full `stride` (e.g. 96).
    """
    if stride_clean > 0 and tta_z_min > 0 and int(macro_bbox[1]) <= int(tta_z_min):
        return int(stride_clean)
    return int(stride)


def compute_cost_balanced_z_shard(
    bbox: Tuple[int, int, int, int, int, int],
    *,
    shard_id: int,
    num_shards: int,
    cube_size: int = 640,
    tta_z_min: int = -1,
    tta_n_views: int = 1,
    stride: int = 96,
    stride_clean: int = 0,
    l4_mask: Optional[np.ndarray] = None,
    l4_scale: Tuple[float, float, float] = (16.0, 16.0, 16.0),
) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    """Split `bbox` along exact `cube_size`-aligned Z boundaries balanced by L4 fg × stride × TTA cost.

    Returns:
      `(core_z_range, infer_z_range)` where `core_z_range = (cz_lo, cz_hi)` is the shard's exact
      disjoint Stage 2 cube Z range and `infer_z_range` adds a 128-vx chunk-aligned Z-halo at
      internal shard boundaries so Stage 2's `±32 vx` cube halo is 100.000% seam-free!
    """
    z0, z1, y0, y1, x0, x1 = bbox
    if num_shards <= 1:
        return (z0, z1), (z0, z1)
    if not (0 <= shard_id < num_shards):
        raise ValueError(f"Invalid shard_id={shard_id} for num_shards={num_shards}")

    # Build exact 640-aligned Z-cube slices covering [z0, z1)
    slices: List[Tuple[int, int]] = []
    cur = z0
    while cur < z1:
        nxt = min(z1, cur + cube_size)
        slices.append((cur, nxt))
        cur = nxt

    clean_density = (float(stride) / float(stride_clean)) ** 3 if (stride_clean > 0 and tta_z_min > 0) else 1.0
    weights: List[float] = []
    for sz0, sz1 in slices:
        if l4_mask is not None:
            lz0 = max(0, int(np.floor(sz0 / l4_scale[0])))
            lz1 = min(l4_mask.shape[0], int(np.ceil(sz1 / l4_scale[0])))
            ly0 = max(0, int(np.floor(y0 / l4_scale[1])))
            ly1 = min(l4_mask.shape[1], int(np.ceil(y1 / l4_scale[1])))
            lx0 = max(0, int(np.floor(x0 / l4_scale[2])))
            lx1 = min(l4_mask.shape[2], int(np.ceil(x1 / l4_scale[2])))
            fg_w = float(l4_mask[lz0:lz1, ly0:ly1, lx0:lx1].sum())
        else:
            fg_w = float(sz1 - sz0)
        is_upper = (tta_z_min < 0) or ((sz0 + sz1) // 2 >= tta_z_min)
        mult = float(tta_n_views) if (tta_n_views > 1 and is_upper) else 1.0
        dens = 1.0 if (tta_z_min < 0 or sz1 > tta_z_min) else clean_density
        weights.append(max(fg_w, 1.0) * mult * dens)

    total_w = sum(weights)
    # Partition slices into `num_shards` contiguous groups with balanced cumulative weight
    cuts = [0]
    cum = 0.0
    for s_idx in range(1, num_shards):
        target = total_w * (s_idx / float(num_shards))
        best_i = cuts[-1] + 1
        best_err = 1e30
        running = cum
        for i in range(cuts[-1], len(slices) - (num_shards - s_idx) + 1):
            if i > cuts[-1]:
                running += weights[i - 1]
                err = abs(running - target)
                if err < best_err:
                    best_err = err
                    best_i = i
        cuts.append(best_i)
        cum = sum(weights[:best_i])
    cuts.append(len(slices))

    i0, i1 = cuts[shard_id], cuts[shard_id + 1]
    core_lo = slices[i0][0]
    core_hi = slices[i1 - 1][1]
    # Add 128-vx chunk-aligned Z-halo at internal shard seams (covers Stage 2 ±32 vx halo cleanly!)
    halo_z = 128
    inf_lo = max(z0, core_lo - halo_z) if core_lo > z0 else z0
    inf_hi = min(z1, core_hi + halo_z) if core_hi < z1 else z1
    return (core_lo, core_hi), (inf_lo, inf_hi)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--scan-url", default=DEFAULT_SCAN_URL, help="Input L0 uint8 CT Zarr URL or path")
    p.add_argument("--scroll", default="PHerc0211", help="Scroll identifier stored in .zattrs")
    p.add_argument("--voxel-um", type=float, default=DEFAULT_VOXEL_UM)
    p.add_argument("--output", default=None, help="Output Stage 1 Zarr v2 directory (optional if --stream-extract-out is set without --keep-stage1-zarr)")
    p.add_argument("--embed-output", default=None, help="Output Stage 1B 2-vx affinity Zarr v2 directory (omit for Stage 1 only)")
    p.add_argument("--preset", choices=sorted(PRESETS), default=None)
    p.add_argument("--bbox", type=int, nargs=6, metavar=("Z0", "Z1", "Y0", "Y1", "X0", "X1"), default=None)
    p.add_argument("--z-start", type=int, default=None, help="Optional explicit Z-start override for Dual-GH200 Z-sharding")
    p.add_argument("--z-end", type=int, default=None, help="Optional explicit Z-end override for Dual-GH200 Z-sharding")
    p.add_argument("--z-shard-id", type=int, default=0, help="Cost-balanced Z-shard index in [0, --z-num-shards)")
    p.add_argument("--z-num-shards", type=int, default=1, help="Number of Dual-GH200 Z-shards (1 = full volume)")

    # Unified model configuration (supports both atlas-mini-h + embed2vx AND joint surface-model!)
    p.add_argument("--model-type", choices=("auto", "atlas_mini_h", "surface_model"), default="auto")
    p.add_argument("--surface-model-checkpoint", default=None, help="Joint surface-model checkpoint (.pt)")
    p.add_argument("--head-checkpoint", default=None, help="Trained embed2vx_best.pt checkpoint for atlas-mini-h")
    p.add_argument("--atlas-repo", default="/home/ubuntu/qual-reverse-eng/repos/atlas-mini-h")
    p.add_argument("--dinovol-path", default="/home/ubuntu/qual-reverse-eng/repos/atlas-mini-h/villa/dinovol")
    p.add_argument("--weights-path", default="/home/ubuntu/qual-reverse-eng/weights/atlas-mini-h/atlas-mini-h.safetensors")
    p.add_argument("--base-checkpoint", default="/home/ubuntu/qual-reverse-eng/weights/dinovol-781k/g256_compass_qknorm_checkpoint_step_781000.pt")

    p.add_argument("--tile-size", type=int, default=128)
    p.add_argument("--stride", type=int, default=96)
    p.add_argument(
        "--stride-clean",
        type=int,
        default=0,
        help="Optional larger stride (e.g. 112, 1.66x fewer tiles) used strictly below --tta-z-min while preserving --stride on upper-Z tight wraps (0 = disabled)",
    )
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
        "--hopper-fast",
        dest="hopper_fast",
        action="store_true",
        default=True,
        help="Enable HopperFastSurfaceModel (Triton NDHWC GroupNorm + 64-ch Hopper Conv3d + fused band/normal head; default ON for surface_model on CUDA)",
    )
    p.add_argument(
        "--no-hopper-fast",
        dest="hopper_fast",
        action="store_false",
        help="Disable HopperFastSurfaceModel and fall back to standard PyTorch SurfaceModel",
    )
    p.add_argument("--fp8-decoder", action="store_true", help="Enable cuDNN-frontend FP8 E4M3 3D Conv on 128^3/64^3 decoder ResBlocks")
    p.add_argument("--fp8-vit", action="store_true", help="Enable native Hopper torch._scaled_mm FP8 ViT Linears")
    p.add_argument(
        "--face-embed-cache",
        default=None,
        help="Optional directory to write O(16)-invariant cube-face sparse 2-vx embedding cache (.femb)",
    )
    p.add_argument("--face-cache-cube-size", type=int, default=640)
    p.add_argument("--face-cache-half-width", type=int, default=32)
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
    p.add_argument(
        "--tta-uncertain-thr",
        type=float,
        default=0.0,
        help="Optional confidence-gated selective TTA threshold (0.0 = run TTA on 100%% of eligible tiles; e.g. 0.45 = run extra TTA views only on uncertain tiles with weak-band frac >= thr)",
    )
    p.add_argument(
        "--tta-band-normal-only",
        action="store_true",
        help="Skip redundant 2-vx embedding head on non-id TTA views (keeps id embedding/affinity + full TTA band & normal)",
    )
    # Zero-disk /dev/shm RAM streaming directly into Stage 2 extract_fragments!
    p.add_argument(
        "--stream-extract-out",
        default=None,
        help="Stream completed Z-slabs directly into Stage 2 extract_fragments cubes at this output dir (eliminates 530 GB NVMe stage1.zarr write/read when --keep-stage1-zarr is unset!)",
    )
    p.add_argument("--keep-stage1-zarr", action="store_true", help="Persist stage1.zarr + embed_aff.zarr to --output/--embed-output even when --stream-extract-out is enabled")
    p.add_argument("--ram-zarr-dir", default="/dev/shm", help="Base tmpfs/RAM directory for ephemeral streaming Zarr (default: /dev/shm)")
    p.add_argument("--extract-jobs", type=int, default=8, help="CPU worker processes for overlapped --stream-extract-out (default: 8 -> optimal 8x8 on 64-core Grace)")
    p.add_argument("--extract-max-cpu-threads", type=int, default=min(64, max(1, os.cpu_count() or 32)), help="Hard CPU thread cap for overlapped --stream-extract-out")
    p.add_argument("--extract-micro-crack-bridge", action="store_true", help="Enable H3 intra-cube micro-crack bridging inside --stream-extract-out")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--stats-json", default=None, help="Optional path to write structured timing/VRAM summary JSON")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def _wait_for_ram_stream_headroom(
    ram_root: Path,
    *,
    streamer_thread: Optional[threading.Thread],
    streamer_result: Optional[Dict[str, object]] = None,
    streamer: Any = None,
    min_free_gib: float = 36.0,
    max_used_frac: float = 0.80,
    poll_sec: float = 2.0,
    idle_timeout_s: float = 20.0,
    disk_usage_fn=shutil.disk_usage,
    sleep_fn=time.sleep,
    time_fn=time.perf_counter,
) -> float:
    """Pause before the next macro-tile if `/dev/shm` (or `ram_root`) lacks headroom.

    Waits in `poll_sec` intervals while `SlabExtractStreamer` evicts consumed Z-slab
    chunks, exiting immediately if `streamer_thread` stops/errors or if `streamer`
    remains completely idle (`in_flight == 0` with no new evictions/completions)
    for `idle_timeout_s` so the GPU cannot deadlock waiting on a slab that needs
    the next macro-tile to unlock.
    """
    if streamer_thread is None:
        return 0.0
    if streamer_result and "error" in streamer_result:
        return 0.0
    if not streamer_thread.is_alive():
        return 0.0

    def _read_usage() -> Tuple[float, float, int]:
        du = disk_usage_fn(ram_root)
        free_gib = du.free / (1024.0 ** 3)
        used_frac = (du.used / du.total) if du.total > 0 else 0.0
        return free_gib, used_frac, int(du.free)

    try:
        free_gib, used_frac, free_bytes = _read_usage()
    except OSError:
        return 0.0

    if free_gib >= min_free_gib and used_frac <= max_used_frac:
        return 0.0

    t0 = time_fn()
    print(
        f"[stage1+1b:fused] Backpressure: waiting for SlabExtractStreamer to evict chunks "
        f"({ram_root}: free={free_gib:.1f} GiB, used={used_frac * 100.0:.1f}%, "
        f"thresholds: free>={min_free_gib:.0f} GiB & used<={max_used_frac * 100.0:.0f}%)",
        flush=True,
    )

    def _streamer_snapshot() -> Optional[Tuple[int, int, int]]:
        if streamer is None:
            return None
        in_flight = len(getattr(streamer, "in_flight", ()))
        completed = len(getattr(streamer, "completed_records", ()))
        unlinked = int(getattr(streamer, "n_chunks_unlinked", 0))
        return in_flight, completed, unlinked

    last_progress_t = t0
    prev_snap = _streamer_snapshot()
    prev_free_bytes = free_bytes

    while True:
        sleep_fn(poll_sec)
        now = time_fn()
        if streamer_result and "error" in streamer_result:
            print(
                f"[stage1+1b:fused] Backpressure aborted after {now - t0:.1f}s: "
                f"SlabExtractStreamer reported error: {streamer_result['error']}",
                flush=True,
            )
            return now - t0
        if not streamer_thread.is_alive():
            print(
                f"[stage1+1b:fused] Backpressure ended after {now - t0:.1f}s: "
                f"SlabExtractStreamer thread exited.",
                flush=True,
            )
            return now - t0

        try:
            free_gib, used_frac, free_bytes = _read_usage()
        except OSError:
            return now - t0

        if free_gib >= min_free_gib and used_frac <= max_used_frac:
            waited = now - t0
            print(
                f"[stage1+1b:fused] Backpressure cleared after {waited:.1f}s "
                f"({ram_root}: free={free_gib:.1f} GiB, used={used_frac * 100.0:.1f}%)",
                flush=True,
            )
            return waited

        snap = _streamer_snapshot()
        if snap is not None:
            in_flight, completed, unlinked = snap
            prev_completed = prev_snap[1] if prev_snap is not None else -1
            prev_unlinked = prev_snap[2] if prev_snap is not None else -1
            if (
                in_flight > 0
                or completed > prev_completed
                or unlinked > prev_unlinked
                or free_bytes > prev_free_bytes
            ):
                last_progress_t = now
            prev_snap = snap
            prev_free_bytes = free_bytes
            if in_flight == 0 and idle_timeout_s > 0.0 and (now - last_progress_t) >= idle_timeout_s:
                waited = now - t0
                print(
                    f"[stage1+1b:fused] WARN: SlabExtractStreamer idle for {now - last_progress_t:.1f}s "
                    f"with no evictions ({ram_root}: free={free_gib:.1f} GiB, used={used_frac * 100.0:.1f}%); "
                    f"proceeding with next macro-tile to avoid deadlock.",
                    flush=True,
                )
                return waited


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if args.bbox is not None:
        bbox = tuple(int(v) for v in args.bbox)
    elif args.preset is not None:
        bbox = PRESETS[args.preset]
    else:
        raise SystemExit("Specify either --preset or --bbox")

    use_ram_stream = bool(args.stream_extract_out) and (not args.keep_stage1_zarr)
    ram_root: Optional[Path] = None
    if use_ram_stream:
        # Runtime RAM capability guard (GH200 525 GiB / H100 large RAM vs smaller hosts):
        # require >= 16 GiB free on `ram_zarr_dir`, otherwise fall back cleanly to disk Zarr!
        ram_dir_p = Path(args.ram_zarr_dir)
        free_gb = 0.0
        if ram_dir_p.exists():
            try:
                free_gb = shutil.disk_usage(ram_dir_p).free / (1024.0 ** 3)
            except OSError:
                free_gb = 0.0
        if free_gb < 16.0:
            fallback_root = Path(args.stream_extract_out).parent / f".stage1_tmp_{os.getpid()}"
            print(
                f"[stage1+1b:fused] WARN: {ram_dir_p} has only {free_gb:.1f} GiB free (<16 GiB); "
                f"falling back to portable ephemeral disk Zarr at {fallback_root}",
                flush=True,
            )
            ram_root = fallback_root
        else:
            ram_root = ram_dir_p / f"stage1_stream_{os.getpid()}"
        ram_root.mkdir(parents=True, exist_ok=True)
        s1_out_path = str(ram_root / "stage1.zarr")
        # In RAM-stream mode, always enable 1B affinity if model has embed head (unless explicitly disabled)
        aff_out_path = str(ram_root / "embed_aff.zarr") if (args.embed_output or args.surface_model_checkpoint or args.head_checkpoint) else None
    else:
        if not args.output:
            raise SystemExit("Specify --output (or pass --stream-extract-out for ephemeral /dev/shm streaming)")
        s1_out_path = args.output
        aff_out_path = args.embed_output

    want_aff = aff_out_path is not None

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
    full_bbox = (z0, z1, y0, y1, x0, x1)
    core_z_range: Optional[Tuple[int, int]] = None

    # Dual-GH200 Z-shard slicing (explicit --z-start/--z-end OR automatic cost-balanced --z-shard-id/--z-num-shards)
    if args.z_start is not None or args.z_end is not None:
        sz0 = max(z0, int(args.z_start)) if args.z_start is not None else z0
        sz1 = min(z1, int(args.z_end)) if args.z_end is not None else z1
        core_z_range = (sz0, sz1)
        halo_z = 128
        inf_lo = max(z0, sz0 - halo_z) if sz0 > z0 else z0
        inf_hi = min(z1, sz1 + halo_z) if sz1 < z1 else z1
        bbox = (inf_lo, inf_hi, y0, y1, x0, x1)
        print(
            f"[stage1+1b:fused] Explicit Z-shard: core_z={core_z_range} | infer_z=({inf_lo}, {inf_hi})",
            flush=True,
        )
    elif int(args.z_num_shards) > 1:
        core_z_range, (inf_lo, inf_hi) = compute_cost_balanced_z_shard(
            full_bbox,
            shard_id=int(args.z_shard_id),
            num_shards=int(args.z_num_shards),
            cube_size=args.face_cache_cube_size,
            tta_z_min=int(args.tta_z_min),
            tta_n_views=len(tta_modes),
            stride=int(args.stride),
            stride_clean=int(args.stride_clean),
            l4_mask=reader.l4_mask,
            l4_scale=reader.l4_scale,
        )
        bbox = (inf_lo, inf_hi, y0, y1, x0, x1)
        print(
            f"[stage1+1b:fused] Cost-balanced Z-shard {args.z_shard_id}/{args.z_num_shards}: "
            f"core_z={core_z_range} | infer_z=({inf_lo}, {inf_hi})",
            flush=True,
        )
    else:
        bbox = full_bbox

    if want_aff:
        assert all(v % 2 == 0 for v in bbox), f"BBox must be even-aligned for 2-vx affinity: {bbox}"

    macro_tiles = enumerate_macro_tiles(bbox, args.slab_z, args.block_yx)

    planned = []
    for mt in macro_tiles:
        mt_stride = resolve_macro_tile_stride(
            mt, stride=args.stride, stride_clean=args.stride_clean, tta_z_min=int(args.tta_z_min)
        )
        fetch_bbox, tile_axes = dynamic_fetch_bounds(
            mt, vol_shape, args.tile_size, mt_stride, args.border_crop
        )
        has_fg = reader.region_might_have_fg(*fetch_bbox)
        planned.append((mt, fetch_bbox, tile_axes, mt_stride, has_fg))

    n_fg_mt = sum(1 for _, _, _, _, fg in planned if fg)
    total_grid_tiles = sum(
        len(ax[0]) * len(ax[1]) * len(ax[2]) for _, _, ax, _, fg in planned if fg
    )
    stride_desc = (
        f"stride={args.stride} (clean<{args.tta_z_min}={args.stride_clean})"
        if (args.stride_clean > 0 and args.tta_z_min > 0)
        else f"stride={args.stride}"
    )
    print(
        f"[stage1+1b:fused] Volume={vol_shape} | BBox={bbox} | L4={'ON' if reader.l4_mask is not None else 'OFF'} | "
        f"Macro-tiles={n_fg_mt}/{len(planned)} (slab_z={args.slab_z}, block_yx={args.block_yx}, {stride_desc}) | "
        f"Max tiles={total_grid_tiles:,} | dual_embed={'ON' if want_aff else 'OFF'} | ram_stream={'ON' if use_ram_stream else 'OFF'}",
        flush=True,
    )
    if args.dry_run:
        if ram_root is not None:
            shutil.rmtree(ram_root, ignore_errors=True)
        return 0

    device = torch.device(args.device)
    eff_fp8_decoder = bool(args.fp8_decoder)
    eff_fp8_vit = bool(args.fp8_vit)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
        cc_maj, cc_min = torch.cuda.get_device_capability(device)
        if (eff_fp8_decoder or eff_fp8_vit) and cc_maj < 9:
            print(
                f"[stage1+1b:fused] WARN: GPU SM {cc_maj}.{cc_min} < 9.0 (Hopper); "
                "falling back from FP8 to portable BF16 HopperFast path",
                flush=True,
            )
            eff_fp8_decoder = False
            eff_fp8_vit = False
    else:
        eff_fp8_decoder = False
        eff_fp8_vit = False

    t_load0 = time.perf_counter()
    model, model_info = load_fused_model(
        model_type=args.model_type,
        surface_model_checkpoint=args.surface_model_checkpoint,
        atlas_repo=args.atlas_repo,
        dinovol_path=args.dinovol_path,
        weights_path=args.weights_path,
        base_checkpoint=args.base_checkpoint,
        head_checkpoint=args.head_checkpoint,
        device=device,
        compile_model=args.compile,
        compile_mode=args.compile_mode,
        channels_last_3d=args.channels_last_3d,
        hopper_fast=bool(args.hopper_fast),
        fp8_decoder=eff_fp8_decoder,
        fp8_vit=eff_fp8_vit,
    )
    load_s = time.perf_counter() - t_load0
    print(f"[stage1+1b:fused] Loaded model in {load_s:.1f}s: {model_info}", flush=True)

    if (want_aff or args.face_embed_cache) and not model_info.get("has_embed", False):
        raise ValueError(
            "--embed-output / --face-embed-cache requested, but loaded model has no embedding head "
            "(pass --head-checkpoint for atlas-mini-h or --surface-model-checkpoint for surface-model)"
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
        # Always anchor face_embed_cache to full_bbox origin so Z-shards have identical 640-face coordinates!
        # If all active macro-tiles resolved to a single stride (e.g. clean-only bbox with --stride-clean 112),
        # store that stride as the primary manifest stride so C++17 seam_accel gets ~98% CPU hits directly!
        active_strides = sorted({int(st) for _, _, _, st, fg in planned if fg})
        fc_primary_stride = active_strides[0] if len(active_strides) == 1 else int(args.stride)
        fc_clean_stride = (
            int(args.stride_clean)
            if (len(active_strides) > 1 and args.stride_clean > 0 and args.tta_z_min > 0)
            else 0
        )
        face_cache_writer = FaceEmbedCacheWriter(
            args.face_embed_cache,
            bbox_origin_zyx=(full_bbox[0], full_bbox[2], full_bbox[4]),
            cube_size=args.face_cache_cube_size,
            stride=fc_primary_stride,
            stride_clean=fc_clean_stride,
            tile_size=args.tile_size,
            half_width_l0=args.face_cache_half_width,
            band_thr=args.face_cache_band_thr,
            quantize_int8=not args.face_cache_fp16,
            embed_dim=int(model_info.get("embed_dim", DEFAULT_EMBED_DIM)),
            phase_zyx=fc_phase_parts,  # type: ignore[arg-type]
            async_capture=True,
        )
        print(
            f"[stage1+1b:fused] FaceEmbedCache ON -> {args.face_embed_cache} "
            f"(cube={args.face_cache_cube_size}, ±{args.face_cache_half_width}vx, "
            f"{'fp16' if args.face_cache_fp16 else 'int8'}, phase={fc_phase_parts}, async=ON)",
            flush=True,
        )

    model_repo_tag = (
        f"surface-model:{Path(model_info['checkpoint']).name}"
        if model_info["model_type"] == "surface_model"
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
        "stride_clean": int(args.stride_clean),
        "border_crop": args.border_crop,
        "slab_z": args.slab_z,
        "block_yx": args.block_yx,
        "batch_size": args.batch_size,
        "precision": "fp32" if args.no_bf16 else "bf16",
        "fused_stage1_1b": want_aff,
        "hopper_fast": bool(model_info.get("hopper_fast", False)),
        "fp8_decoder": bool(model_info.get("fp8_decoder", False)),
    }
    if tta_modes != ("id",):
        s1_meta["tta"] = args.tta
        s1_meta["tta_modes"] = list(tta_modes)
        s1_meta["tta_z_min"] = int(args.tta_z_min)
        s1_meta["tta_uncertain_thr"] = float(args.tta_uncertain_thr)
        print(
            f"[stage1+1b:fused] Dihedral TTA ON: preset={args.tta} modes={list(tta_modes)} "
            f"tta_z_min={args.tta_z_min} uncertain_thr={args.tta_uncertain_thr}",
            flush=True,
        )
    s1_writer = Stage1ZarrWriter(
        s1_out_path,
        bbox_zyx=bbox,
        chunk_size=args.chunk_size,
        resume=args.resume if not use_ram_stream else False,
        clevel=args.clevel,
        write_empty_chunks=False,
        write_workers=args.write_workers,
        metadata=s1_meta,
    )

    aff_writer = None
    if want_aff:
        assert aff_out_path is not None
        aff_writer = AffinityZarrWriter(
            aff_out_path,
            bbox_l0=bbox,
            chunk_2vx=args.chunk_size // 2,
            resume=args.resume if not use_ram_stream else False,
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
                "embed_checkpoint": str(args.surface_model_checkpoint or args.head_checkpoint or ""),
                "band_gate": args.band_gate,
                "tile_size": args.tile_size,
                "stride": args.stride,
                "border_crop": args.border_crop,
                "fused_stage1_1b": True,
            },
        )

    # Optionally launch overlapped Stage 2 SlabExtractStreamer (with /dev/shm Z-slab GC when use_ram_stream=True!)
    streamer: Any = None
    streamer_thread: Optional[threading.Thread] = None
    streamer_stop_event = threading.Event()
    streamer_result: Dict[str, object] = {}
    if args.stream_extract_out:
        _perf_r2_dir = str(_THIS_DIR.parent / "perf_r2")
        if _perf_r2_dir not in sys.path:
            sys.path.insert(0, _perf_r2_dir)
        from slab_streamer import SlabExtractStreamer

        # Compute cube phase so cubes align cleanly to full_bbox even when bbox has a ±128 Z-shard halo!
        phase_z = (full_bbox[0] - bbox[0]) % args.face_cache_cube_size
        streamer = SlabExtractStreamer(
            pred_path=Path(s1_out_path),
            out_dir=Path(args.stream_extract_out),
            embed_affinity_path=Path(aff_out_path) if aff_out_path else None,
            slab_z=args.slab_z,
            block_yx=args.block_yx,
            cube_size=args.face_cache_cube_size,
            halo=32,
            phase_zyx=(phase_z, 0, 0),
            workers=int(args.extract_jobs),
            max_cpu_threads=int(args.extract_max_cpu_threads),
            poll_sec=1.5,
            resume=bool(args.resume),
            unlink_consumed_macro_tiles=use_ram_stream,
            global_origin_zyx=(full_bbox[0], full_bbox[2], full_bbox[4]),
            core_z_range=core_z_range,
            extract_params={
                "aff_boost": 2.0,  # Hard-locked: NEVER relax!
                "micro_crack_bridge": bool(args.extract_micro_crack_bridge),
            },
        )

        def _run_streamer() -> None:
            try:
                streamer_result["manifest"] = streamer.run(
                    once=False, verbose=True, stop_event=streamer_stop_event
                )
                streamer_result["chunks_unlinked"] = streamer.n_chunks_unlinked
            except Exception as exc:
                streamer_result["error"] = exc

        streamer_thread = threading.Thread(target=_run_streamer, name="slab-extract-streamer", daemon=True)
        streamer_thread.start()
        print(
            f"[stage1+1b:fused] Overlapped SlabExtractStreamer STARTED -> {args.stream_extract_out} "
            f"(ram_gc={'ON' if use_ram_stream else 'OFF'}, jobs={args.extract_jobs}, cap={args.extract_max_cpu_threads})",
            flush=True,
        )

    # In zero-disk /dev/shm streaming + --resume mode, any macro-tile whose
    # dependent cubes were ALL already extracted into `stream_extract_out`
    # (already marked in `streamer._unlinked_mt_keys` by `_scan_existing_cubes`)
    # MUST be skipped here: otherwise rewriting it into the fresh /dev/shm Zarr
    # would never be GC'd (since `_unlinked_mt_keys` already contains it) and
    # would fill /dev/shm while redundantly recomputing already-extracted cubes!
    already_extracted_mts = (
        set(getattr(streamer, "_unlinked_mt_keys", ()))
        if (streamer is not None and use_ram_stream and args.resume)
        else set()
    )

    todo = []
    skipped_resume = 0
    skipped_air_mt = 0
    for mt, fetch_bbox, tile_axes, mt_stride, has_fg in planned:
        mk = "_".join(str(int(v)) for v in mt)
        if mk in already_extracted_mts:
            s1_writer.mark_completed(mt)
            if aff_writer is not None:
                aff_writer.mark_completed(mt)
            skipped_resume += 1
            continue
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
        todo.append((mt, fetch_bbox, tile_axes, mt_stride))

    print(
        f"[stage1+1b:fused] Resume skipped={skipped_resume}, L4 air={skipped_air_mt}, Remaining={len(todo)}",
        flush=True,
    )
    if not todo:
        print("[stage1+1b:fused] All macro-tiles already complete!", flush=True)
        if streamer_thread is not None:
            streamer_thread.join()
        if ram_root is not None:
            shutil.rmtree(ram_root, ignore_errors=True)
        return 0

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t_wall0 = time.perf_counter()
    cum_ran = 0
    cum_skipped = 0
    cum_tta_skipped = 0
    cum_tta_extra = 0
    cum_fetch_s = 0.0
    cum_fetch_wait_s = 0.0
    cum_gpu_s = 0.0
    cum_drain_s = 0.0
    cum_shm_wait_s = 0.0

    def _fetch(fb: Tuple[int, int, int, int, int, int]) -> Tuple[np.ndarray, float]:
        ts = time.perf_counter()
        arr = reader.fetch_block(*fb, workers=args.workers)
        return arr, time.perf_counter() - ts

    runtime = _FusedRuntimeCache(device, args.batch_size, args.tile_size, ring_depth=4)
    face_cache_manifest = None
    main_loop_ok = False
    try:
        with ThreadPoolExecutor(max_workers=1) as prefetcher:
            next_fut = prefetcher.submit(_fetch, todo[0][1])

            for idx, (mt, fetch_bbox, tile_axes, mt_stride) in enumerate(todo):
                if use_ram_stream and ram_root is not None and streamer_thread is not None:
                    cum_shm_wait_s += _wait_for_ram_stream_headroom(
                        ram_root,
                        streamer_thread=streamer_thread,
                        streamer_result=streamer_result,
                        streamer=streamer,
                    )
                    if "error" in streamer_result:
                        raise RuntimeError(f"Overlapped SlabExtractStreamer failed: {streamer_result['error']}")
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
                    stride=mt_stride,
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
                    pad_to_batch_size=bool(args.compile or model_info.get("hopper_fast", False)),
                    tta_modes=tta_modes,
                    tta_z_min=int(args.tta_z_min),
                    tta_uncertain_thr=float(args.tta_uncertain_thr),
                    tta_band_normal_only=bool(args.tta_band_normal_only),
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
                cum_tta_skipped += stats.get("tta_skipped_tiles", 0)
                cum_tta_extra += stats.get("tta_extra_views_ran", 0)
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
        main_loop_ok = True
    finally:
        if face_cache_writer is not None:
            face_cache_manifest = face_cache_writer.close()
        runtime.close()
        s1_writer.close()
        if aff_writer is not None:
            aff_writer.close()
        if streamer_thread is not None:
            if not main_loop_ok:
                streamer_stop_event.set()
                streamer_thread.join(timeout=15.0)
            else:
                t_tail0 = time.perf_counter()
                streamer_thread.join()
                streamer_result["tail_wait_s"] = round(time.perf_counter() - t_tail0, 2)
                if "error" in streamer_result:
                    raise RuntimeError(f"Overlapped SlabExtractStreamer failed: {streamer_result['error']}")
        if ram_root is not None:
            shutil.rmtree(ram_root, ignore_errors=True)

    total_s = time.perf_counter() - t_wall0
    peak_vram_gb = (
        torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
    )
    summary = {
        "bbox_zyx": list(bbox),
        "full_bbox_zyx": list(full_bbox),
        "core_z_range": list(core_z_range) if core_z_range is not None else None,
        "model_info": model_info,
        "load_seconds": round(load_s, 3),
        "wall_seconds": round(total_s, 3),
        "ct_fetch_seconds_sum": round(cum_fetch_s, 3),
        "ct_fetch_exposed_wait_seconds": round(cum_fetch_wait_s, 3),
        "gpu_infer_seconds": round(cum_gpu_s, 3),
        "write_drain_seconds": round(cum_drain_s, 3),
        "ran_tiles": int(cum_ran),
        "skipped_tiles": int(cum_skipped),
        "tta_skipped_tiles": int(cum_tta_skipped),
        "tta_extra_views_ran": int(cum_tta_extra),
        "tiles_per_sec_gpu": round(cum_ran / max(cum_gpu_s, 1e-6), 2),
        "tiles_per_sec_wall": round(cum_ran / max(total_s, 1e-6), 2),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "stage1_output": None if use_ram_stream else str(s1_out_path),
        "embed_output": None if use_ram_stream else (str(aff_out_path) if aff_out_path else None),
        "ram_stream_extract": (
            {
                "extract_out": str(args.stream_extract_out),
                "backpressure_wait_seconds": round(cum_shm_wait_s, 2),
                "tail_wait_seconds": streamer_result.get("tail_wait_s", 0.0),
                "chunks_unlinked": streamer_result.get("chunks_unlinked", 0),
                "n_cubes_completed": streamer_result.get("manifest", {}).get("summary", {}).get("n_cubes_completed", 0)
                if isinstance(streamer_result.get("manifest"), dict)
                else 0,
            }
            if args.stream_extract_out
            else None
        ),
        "tta": {
            "preset": args.tta,
            "modes": list(tta_modes),
            "tta_z_min": int(args.tta_z_min),
            "tta_uncertain_thr": float(args.tta_uncertain_thr),
            "stride": int(args.stride),
            "stride_clean": int(args.stride_clean),
        },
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
    if args.stats_json:
        stats_path = Path(args.stats_json)
    elif not use_ram_stream:
        stats_path = Path(s1_out_path) / "fused_timing.json"
    else:
        stats_path = Path(args.stream_extract_out) / "fused_timing.json"
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[stage1+1b:fused] DONE in {total_s/60:.2f} min (gpu={cum_gpu_s/60:.2f}m, fetch_wait={cum_fetch_wait_s:.1f}s, "
        f"vram_peak={peak_vram_gb:.1f}GB) | ran={cum_ran:,} tiles ({summary['tiles_per_sec_gpu']:.1f} gpu blk/s, "
        f"{summary['tiles_per_sec_wall']:.1f} wall blk/s)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
