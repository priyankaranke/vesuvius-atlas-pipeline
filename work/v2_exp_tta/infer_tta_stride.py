#!/usr/bin/env python3
"""Standalone GPU Inference Runner for H4 (Mirror / 90°-rot TTA) & H5 (Finer Stride 64 vs 96).

Strictly standalone under `work/v2_exp_tta/` (never modifies `work/stage1_infer/`).
Uses `SurfaceModel` (`fused_model.load_fused_model`) + `RollingSlabAccumulator` +
`AffinityRollingAccumulator`.

For each TTA view `m` in `resolve_tta_modes(args.tta)`:
  1. Transform CT batch `(B, 128, 128, 128)` via `apply_tta_input(t_in, m)`.
  2. Run `SurfaceModel` forward pass -> `(band_logits, normal_xyz, emb)`.
  3. Invert `band_prob`, `normal_xyz` (both spatial AND vector-component rotation/sign!),
     and `emb` back into original tile coordinates.
  4. Compute rotation-invariant 13-direction 2-vx affinities `compute_13dir_affinities(emb_inv)`
     in original coordinates (100% O(16)-invariant, zero channel-shift bugs!).
  5. Feed `(band_inv, normal_inv)` into `s1_acc.add_tile(...)` and `aff_inv` into
     `aff_acc.add_tile(...)` — `RollingSlabAccumulator` automatically accumulates the
     exact sign-invariant normal structure tensor `sum_m w * n_m n_m^T` and Hann-weighted
     average `band_prob` & `aff_13` with ZERO extra VRAM!
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
from torch.nn import functional as F

_THIS_DIR = Path(__file__).resolve().parent
for _cand in (
    _THIS_DIR,
    _THIS_DIR.parent / "stage1_infer",
    _THIS_DIR.parent / "stage1b_embed",
    Path("/home/ubuntu/qual-reverse-eng/stage1_infer"),
    Path("/home/ubuntu/qual-reverse-eng/stage1b_embed"),
):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from constants import DEFAULT_AFFINITY_SIGMA, DEFAULT_EMBED_DIM
from fused_model import load_fused_model
from infer_embed_affinity import AffinityRollingAccumulator, AffinityZarrWriter
from infer_pherc0257 import DEFAULT_SCAN_URL, DEFAULT_VOXEL_UM
from model_embed import compute_13dir_affinities
from tiling import RollingSlabAccumulator, dynamic_fetch_bounds
from zarr_io import Stage1ZarrWriter, ZarrCTReader
from tta_transforms import (
    apply_tta_input,
    invert_tta_normal_xyz,
    invert_tta_scalar,
    resolve_tta_modes,
)


def _tile_starts(lo: int, hi: int, tile_size: int, stride: int, vol_max: int) -> List[int]:
    """Axis tile starts covering [lo, hi) with stride and boundary clamping."""
    starts: List[int] = []
    cur = max(0, lo - (tile_size - stride) // 2)
    cur = (cur // stride) * stride
    while True:
        if cur + tile_size > vol_max:
            cur = max(0, vol_max - tile_size)
        if not starts or starts[-1] != cur:
            starts.append(cur)
        if cur + tile_size >= hi or cur + tile_size >= vol_max:
            break
        cur += stride
    return starts


def run_roi_tta_stride(
    *,
    scan_url: str,
    bbox: Tuple[int, int, int, int, int, int],
    output_s1: Path,
    output_aff: Path,
    checkpoint: str,
    tta_modes: List[str],
    stride: int = 96,
    tile_size: int = 128,
    border_crop: int = 4,
    batch_size: int = 24,
    channels_last_3d: bool = True,
    use_compile: bool = True,
    compile_mode: str = "default",
    workers: int = 32,
    write_workers: int = 8,
    clevel: int = 1,
    voxel_um: float = DEFAULT_VOXEL_UM,
    scroll: str = "PHerc0211",
    ct_threshold: int = 5,
    normal_min_band: int = 15,
    band_gate: int = 10,
    sigma: float = DEFAULT_AFFINITY_SIGMA,
) -> dict:
    t0_all = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    z0, z1, y0, y1, x0, x1 = bbox

    reader = ZarrCTReader(scan_url, ct_threshold=ct_threshold, use_l4_mask=False)
    vol_shape = reader.shape

    # Load fused SurfaceModel model
    t_load = time.perf_counter()
    model, model_meta = load_fused_model(
        model_type="surface_model",
        surface_model_checkpoint=checkpoint,
        device=device,
        compile_model=use_compile,
        compile_mode=compile_mode,
        channels_last_3d=channels_last_3d,
    )
    model.eval()
    load_sec = time.perf_counter() - t_load
    print(f"[tta-infer] loaded model in {load_sec:.2f}s | modes={tta_modes} stride={stride} bs={batch_size}", flush=True)

    # Compute exact tile axes & fetch bounds
    fetch_bbox, tile_axes = dynamic_fetch_bounds(
        bbox, vol_shape, tile_size=tile_size, stride=stride, border_crop=border_crop
    )
    fz0, fz1, fy0, fy1, fx0, fx1 = fetch_bbox
    zs, ys, xs = tile_axes
    total_tiles = len(zs) * len(ys) * len(xs)

    t_ct = time.perf_counter()
    ct_block = reader.fetch_block(fz0, fz1, fy0, fy1, fx0, fx1, workers=workers)
    ct_sec = time.perf_counter() - t_ct
    print(f"[tta-infer] fetched CT {ct_block.shape} in {ct_sec:.2f}s | tiles={total_tiles} x {len(tta_modes)} views", flush=True)

    s1_attrs = {
        "scroll": scroll,
        "scan_url": scan_url,
        "ct_url": scan_url,
        "voxel_um": float(voxel_um),
        "bbox_zyx": list(bbox),
        "z0": z0, "z1": z1, "y0": y0, "y1": y1, "x0": x0, "x1": x1,
        "shape_zyx": [z1 - z0, y1 - y0, x1 - x0],
        "normal_axis_order": "xyz",
        "normal_encoding": "int8_round_127",
        "band_encoding": "uint8_round_255",
        "tile_size": tile_size,
        "stride": stride,
        "border_crop": border_crop,
        "tta_modes": tta_modes,
        "model_type": "surface_model",
        "checkpoint": str(checkpoint),
    }
    s1_writer = Stage1ZarrWriter(
        str(output_s1),
        bbox_zyx=bbox,
        chunk_size=128,
        resume=False,
        clevel=clevel,
        write_empty_chunks=False,
        write_workers=write_workers,
        metadata=s1_attrs,
    )
    aff_attrs = {
        "scroll": scroll,
        "scan_url": scan_url,
        "bbox_zyx": list(bbox),
        "z0": z0, "y0": y0, "x0": x0,
        "scale": 2,
        "scale_factor": 2,
        "affinity_sigma": float(sigma),
        "sigma": float(sigma),
        "embed_dim": DEFAULT_EMBED_DIM,
        "stride": stride,
        "tta_modes": tta_modes,
    }
    aff_writer = AffinityZarrWriter(
        str(output_aff),
        bbox_l0=bbox,
        chunk_2vx=64,
        resume=False,
        clevel=clevel,
        write_empty_chunks=False,
        write_workers=write_workers,
        metadata=aff_attrs,
    )

    s1_acc = RollingSlabAccumulator(
        bbox, vol_shape, tile_size=tile_size, stride=stride, border_crop=border_crop,
        chunk_z=128, ct_threshold=ct_threshold, normal_min_band=normal_min_band,
        accum_device=device, eigh_device=device,
    )
    aff_acc = AffinityRollingAccumulator(
        bbox, vol_shape, tile_size_l0=tile_size, stride_l0=stride, border_crop_l0=border_crop,
        chunk_z_2vx=64, ct_threshold=ct_threshold, band_gate=band_gate,
        accum_device=device,
    )

    def _ct_core_strip(cz0: int, cz1: int) -> np.ndarray:
        return ct_block[cz0 - fz0 : cz1 - fz0, y0 - fy0 : y1 - fy0, x0 - fx0 : x1 - fx0]

    gpu_fg_2vx_cache = {}

    def _on_s1_gpu_strip(cz0: int, cz1: int, band_u8_t, ct_strip_t):
        if band_u8_t is None or ct_strip_t is None:
            gpu_fg_2vx_cache[(cz0 // 2, cz1 // 2)] = None
            return
        ct_max = F.max_pool3d(ct_strip_t.unsqueeze(0).unsqueeze(0).float(), 2, 2)[0, 0]
        fg = ct_max > float(ct_threshold)
        if band_gate > 0:
            b_max = F.max_pool3d(band_u8_t.unsqueeze(0).unsqueeze(0).float(), 2, 2)[0, 0]
            fg = fg & (b_max >= float(band_gate))
        gpu_fg_2vx_cache[(cz0 // 2, cz1 // 2)] = fg

    def _aff_fg_provider(cz0_2: int, cz1_2: int):
        return gpu_fg_2vx_cache.pop((cz0_2, cz1_2), None)

    def _write_s1(cz0, cz1, b_np, n_np, m_np):
        s1_writer.write_strip(cz0, cz1, y0, y1, x0, x1, b_np, n_np, m_np)

    def _write_aff(cz0_2, cz1_2, a_np):
        aff_writer.write_strip_2vx(cz0_2, cz1_2, y0 // 2, y1 // 2, x0 // 2, x1 // 2, a_np)

    h2d_host = torch.empty((batch_size, tile_size, tile_size, tile_size), dtype=torch.uint8, pin_memory=(device.type == "cuda"))
    h2d_buf = h2d_host.numpy()
    batch_coords: List[Tuple[int, int, int]] = []
    ran_tiles = 0
    skipped_tiles = 0
    t_gpu_start = time.perf_counter()

    @torch.inference_mode()
    def _run_batch():
        nonlocal ran_tiles
        b = len(batch_coords)
        if b == 0:
            return
        # Always pass fixed `batch_size` to avoid torch.compile tail recompilation!
        if b < batch_size:
            h2d_buf[b:] = h2d_buf[b - 1 : b]
        t_base = h2d_host.to(device, non_blocking=True)
        for m in tta_modes:
            t_in = apply_tta_input(t_base, m)
            if device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    band_logits, normal_xyz, emb = model(t_in)
            else:
                band_logits, normal_xyz, emb = model(t_in)
            band_prob = invert_tta_scalar(band_logits[:b, 0].float().sigmoid(), m)
            normal_f32 = invert_tta_normal_xyz(normal_xyz[:b].float(), m)
            emb_inv = invert_tta_scalar(emb[:b].float(), m)
            aff_13 = compute_13dir_affinities(emb_inv, sigma=sigma)

            for idx, (ctz, cty, ctx) in enumerate(batch_coords):
                s1_acc.add_tile(ctz, cty, ctx, band_prob[idx], normal_f32[idx])
                aff_acc.add_tile(ctz, cty, ctx, aff_13[idx])
        ran_tiles += b
        batch_coords.clear()

    for tz in zs:
        if batch_coords and batch_coords[-1][0] < tz:
            _run_batch()
        s1_acc.flush_ready(tz, _ct_core_strip, _write_s1, gpu_strip_hook=_on_s1_gpu_strip, skip_empty_d2h=True)
        aff_acc.flush_ready(tz, _aff_fg_provider, _write_aff, skip_empty_d2h=True)

        lz0 = tz - fz0
        for ty in ys:
            ly0 = ty - fy0
            for tx in xs:
                lx0 = tx - fx0
                sub = ct_block[lz0 : lz0 + tile_size, ly0 : ly0 + tile_size, lx0 : lx0 + tile_size]
                if sub.shape != (tile_size, tile_size, tile_size):
                    pad = [(0, tile_size - s) for s in sub.shape]
                    sub = np.pad(sub, pad, mode="edge")
                if int(np.count_nonzero(sub > ct_threshold)) < 64:
                    skipped_tiles += 1
                    continue
                h2d_buf[len(batch_coords)] = sub
                batch_coords.append((tz, ty, tx))
                if len(batch_coords) == batch_size:
                    _run_batch()

    _run_batch()
    s1_acc.flush_ready(None, _ct_core_strip, _write_s1, gpu_strip_hook=_on_s1_gpu_strip, skip_empty_d2h=True)
    aff_acc.flush_ready(None, _aff_fg_provider, _write_aff, skip_empty_d2h=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    gpu_sec = time.perf_counter() - t_gpu_start
    total_sec = time.perf_counter() - t0_all

    stats = {
        "bbox": list(bbox),
        "stride": stride,
        "tta_modes": tta_modes,
        "n_views": len(tta_modes),
        "batch_size": batch_size,
        "total_tiles": total_tiles,
        "ran_tiles": ran_tiles,
        "skipped_tiles": skipped_tiles,
        "effective_tile_passes": ran_tiles * len(tta_modes),
        "load_sec": round(load_sec, 2),
        "ct_fetch_sec": round(ct_sec, 2),
        "gpu_infer_sec": round(gpu_sec, 2),
        "total_sec": round(total_sec, 2),
        "eff_blk_per_sec": round((ran_tiles * len(tta_modes)) / max(gpu_sec, 1e-6), 2),
        "peak_vram_mib": int(torch.cuda.max_memory_allocated(device) // (1024 * 1024)) if device.type == "cuda" else 0,
    }
    print(json.dumps(stats, indent=2), flush=True)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Standalone H4 TTA & H5 Stride GPU Experiment Runner.")
    ap.add_argument("--scan-url", default="https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr/0")
    ap.add_argument("--checkpoint", default="/home/ubuntu/qual-reverse-eng/runs/surface_model_r1/surface_model_r1_ema.pt")
    ap.add_argument("--bbox", type=int, nargs=6, required=True, metavar=("Z0", "Z1", "Y0", "Y1", "X0", "X1"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--stride", type=int, default=96)
    ap.add_argument("--tta", default="none", help="Preset (none|mirror_x|mirror_xy|rot90_4|mirror_rot90) or comma list")
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--channels-last-3d", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--compile-mode", default="default")
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    out_p = Path(args.out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    modes = resolve_tta_modes(args.tta)
    stats = run_roi_tta_stride(
        scan_url=args.scan_url,
        bbox=tuple(args.bbox),
        output_s1=out_p / "stage1.zarr",
        output_aff=out_p / "embed_aff.zarr",
        checkpoint=args.checkpoint,
        tta_modes=modes,
        stride=args.stride,
        batch_size=args.batch_size,
        channels_last_3d=args.channels_last_3d,
        use_compile=args.compile,
        compile_mode=args.compile_mode,
        workers=args.workers,
    )
    (out_p / "tta_timing.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
