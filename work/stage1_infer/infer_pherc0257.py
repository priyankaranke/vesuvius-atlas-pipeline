#!/usr/bin/env python3
"""Production Batched Tiled `atlas-mini-h` Inference Engine for PHerc0257 (GH200).

Features:
- Exact Qualzz/atlas-mini-h parity (per-128^3 z-score `(ct - mean)/max(std, 1.0)`,
  backbone in `.eval()`, CUDA BF16 autocast, full-res band sigmoid + XYZ unit normal).
- Exact partition-of-unity raised-cosine tile blending (`border_crop=4`, `stride=96` default).
- Exact sign-invariant 6-channel symmetric structure-tensor normal blending (`sum w * n n^T`
  -> leading eigenvector via GPU `torch.linalg.eigh`).
- Dynamic global-tile CT halo so adjacent macro-tiles are mathematically seam-free.
- Bounded-RAM rolling 256-Z accumulator + background 32-thread S3 prefetch overlapped
  with batched GPU inference + L4 empty-air chunk skipping + resumable macro-tile checkpoints.

Examples:
  # 1. Calibration block (~45 s on GH200):
  python infer_pherc0257.py --preset calibration --output /home/ubuntu/qual-reverse-eng/runs/cal_block.zarr

  # 2. Full 9x640 demo slab (~63 min on GH200):
  python infer_pherc0257.py --preset demo_slab --block-yx 2560 --output /home/ubuntu/qual-reverse-eng/runs/demo_slab.zarr --resume
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch

from tiling import RollingSlabAccumulator, dynamic_fetch_bounds
from zarr_io import Stage1ZarrWriter, ZarrCTReader

DEFAULT_SCAN_URL = (
    "https://vesuvius-challenge-open-data.s3.amazonaws.com/"
    "PHerc0257/volumes/20250821151750-9.362um-1.2m-113keV-masked.zarr/0"
)
DEFAULT_VOXEL_UM = 9.362

PRESETS = {
    # 2x2x1 Qual cubes (1280x1280x640) right inside the dense demo slab (~1,183 tiles, ~45s on GH200)
    "calibration": (12160, 12800, 3200, 4480, 3200, 4480),
    # Full 9x640 demo slab matching Timeline_1.mp4 frame_068.png / frame_066.png (~100k tiles, ~63m)
    "demo_slab": (9600, 15360, 1280, 7680, 1664, 7040),
    # Full scroll non-empty material extent (Z=768..18816 aligned to 128)
    "full_scroll": (768, 18816, 0, 8192, 0, 8384),
}


def load_atlas_mini_h(
    *,
    atlas_repo: Optional[str],
    dinovol_path: Optional[str],
    weights_path: Optional[str],
    base_checkpoint: Optional[str],
    device: torch.device,
    compile_model: bool = False,
):
    """Load `AtlasMiniH` with exact `Qualzz/atlas-mini-h` weights and pinned `dinovol`."""
    if dinovol_path:
        p = str(Path(dinovol_path).resolve())
        if p not in sys.path:
            sys.path.insert(0, p)
    if atlas_repo:
        p = str(Path(atlas_repo).resolve())
        if p not in sys.path:
            sys.path.insert(0, p)

    import model as atlas_model_mod

    # Allow offline/staged base backbone checkpoint without re-downloading from HF Hub
    if base_checkpoint:
        ckpt_path = str(Path(base_checkpoint).resolve())
        from dinovol_2.training.checkpoint import backbone_state

        def _local_base_weights():
            weights, _ = backbone_state(torch.load(ckpt_path, map_location="cpu", weights_only=False))
            return weights

        atlas_model_mod.base_backbone_weights = _local_base_weights

    net = atlas_model_mod.AtlasMiniH.from_pretrained(path=weights_path).to(device).eval()
    net.backbone.eval()
    if compile_model:
        net = torch.compile(net, mode="default")
    return net


def enumerate_macro_tiles(
    bbox: Tuple[int, int, int, int, int, int],
    slab_z: int,
    block_yx: int,
) -> List[Tuple[int, int, int, int, int, int]]:
    """Partition `bbox` into `(slab_z, block_yx, block_yx)` macro-tiles."""
    z0, z1, y0, y1, x0, x1 = bbox
    tiles = []
    for mz0 in range(z0, z1, slab_z):
        mz1 = min(z1, mz0 + slab_z)
        for my0 in range(y0, y1, block_yx):
            my1 = min(y1, my0 + block_yx)
            for mx0 in range(x0, x1, block_yx):
                mx1 = min(x1, mx0 + block_yx)
                tiles.append((mz0, mz1, my0, my1, mx0, mx1))
    return tiles


@torch.inference_mode()
def infer_batch(
    model: torch.nn.Module,
    batch_ct_np: np.ndarray,
    device: torch.device,
    use_bf16: bool = True,
    keep_on_device: bool = True,
) -> Tuple[torch.Tensor | np.ndarray, torch.Tensor | np.ndarray]:
    """Run one batched forward pass matching `AtlasMiniH.predict()` exactly.

    Args:
        batch_ct_np: uint8 array `(B, 128, 128, 128)` in `(Z, Y, X)` order.
        keep_on_device: keep float32 outputs on GPU for zero-copy GPU ring-buffer accumulation.
    Returns:
        band_prob: float32 `(B, 128, 128, 128)` in `[0, 1]`
        normal_xyz: float32 `(B, 3, 128, 128, 128)` unit `(nx, ny, nz)` in XYZ order
    """
    t = torch.from_numpy(np.ascontiguousarray(batch_ct_np)).to(device, non_blocking=True)
    if use_bf16 and device.type == "cuda":
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            band_logits, normal = model(t)
    else:
        band_logits, normal = model(t)
    band_prob = band_logits[:, 0].float().sigmoid()
    normal_xyz = normal.float()
    if keep_on_device:
        return band_prob, normal_xyz
    return band_prob.cpu().numpy(), normal_xyz.cpu().numpy()


def resolve_accum_device(
    requested: str,
    device: torch.device,
    sy: int,
    sx: int,
    z_buf: int,
    max_gpu_accum_gb: float = 36.0,
) -> torch.device:
    """Choose GPU vs CPU ring-buffer device safely based on VRAM budget."""
    if requested == "cpu" or device.type != "cuda":
        return torch.device("cpu")
    need_gb = (z_buf * sy * sx * 8 * 4) / (1024**3)
    if requested == "cuda":
        return device
    # auto: use GPU ring buffer whenever it fits comfortably alongside model activations
    return device if need_gb <= max_gpu_accum_gb else torch.device("cpu")


def process_macro_tile(
    *,
    macro_bbox: Tuple[int, int, int, int, int, int],
    fetch_bbox: Tuple[int, int, int, int, int, int],
    tile_axes: Tuple[List[int], List[int], List[int]],
    ct_block: np.ndarray,
    vol_shape: Tuple[int, int, int],
    model: torch.nn.Module,
    writer: Stage1ZarrWriter,
    device: torch.device,
    tile_size: int,
    stride: int,
    border_crop: int,
    chunk_z: int,
    batch_size: int,
    ct_threshold: int,
    normal_min_band: int,
    min_fg_voxels: int,
    use_bf16: bool,
    accum_device_mode: str = "auto",
) -> dict:
    """Run batched tiled inference + GPU-resident rolling normal blending + async Zarr writes."""
    mz0, mz1, my0, my1, mx0, mx1 = macro_bbox
    fz0, fz1, fy0, fy1, fx0, fx1 = fetch_bbox
    zs, ys, xs = tile_axes

    accum_dev = resolve_accum_device(
        accum_device_mode, device, my1 - my0, mx1 - mx0, chunk_z + tile_size
    )
    acc = RollingSlabAccumulator(
        macro_bbox,
        vol_shape,
        tile_size=tile_size,
        stride=stride,
        border_crop=border_crop,
        chunk_z=chunk_z,
        ct_threshold=ct_threshold,
        normal_min_band=normal_min_band,
        accum_device=accum_dev,
        eigh_device=device if device.type == "cuda" else "cpu",
    )

    def _ct_core_strip(cz0: int, cz1: int) -> np.ndarray:
        return ct_block[cz0 - fz0 : cz1 - fz0, my0 - fy0 : my1 - fy0, mx0 - fx0 : mx1 - fx0]

    # Single background thread overlaps Blosc-Zstd Zarr writes with next Z-strip GPU inference
    # (max_workers=1 guarantees thread safety; backpressure caps host buffer to <= 2 pending strips)
    zarr_pool = ThreadPoolExecutor(max_workers=1)
    pending_writes = []

    def _write_strip(
        cz0: int, cz1: int, band_u8: np.ndarray, normal_i8: np.ndarray, mask_u8: np.ndarray
    ) -> None:
        while len(pending_writes) >= 2:
            pending_writes.pop(0).result()
        pending_writes.append(
            zarr_pool.submit(
                writer.write_strip, cz0, cz1, my0, my1, mx0, mx1, band_u8, normal_i8, mask_u8
            )
        )

    total_tiles = len(zs) * len(ys) * len(xs)
    ran_tiles = 0
    skipped_tiles = 0
    t_gpu = 0.0
    keep_on_dev = accum_dev.type == "cuda"

    batch_coords: List[Tuple[int, int, int]] = []
    batch_buf = np.empty((batch_size, tile_size, tile_size, tile_size), dtype=np.uint8)

    def _run_pending_batch():
        nonlocal ran_tiles, t_gpu
        b = len(batch_coords)
        if b == 0:
            return
        t0 = time.perf_counter()
        probs, norms = infer_batch(
            model, batch_buf[:b], device, use_bf16=use_bf16, keep_on_device=keep_on_dev
        )
        for idx, (ctz, cty, ctx) in enumerate(batch_coords):
            acc.add_tile(ctz, cty, ctx, probs[idx], norms[idx])
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_gpu += time.perf_counter() - t0
        ran_tiles += b
        batch_coords.clear()

    try:
        for tz in zs:
            # Flush completed Z-strips BEFORE advancing to `tz`
            if batch_coords and batch_coords[-1][0] < tz:
                _run_pending_batch()
            acc.flush_ready(tz, _ct_core_strip, _write_strip)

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
                    batch_buf[len(batch_coords)] = sub
                    batch_coords.append((tz, ty, tx))
                    if len(batch_coords) == batch_size:
                        _run_pending_batch()

        _run_pending_batch()
        acc.flush_ready(None, _ct_core_strip, _write_strip)
        # Drain ALL async Zarr writes before returning (ensures durability before checkpointing!)
        for fut in pending_writes:
            fut.result()
    finally:
        zarr_pool.shutdown(wait=True)
        del acc
        if accum_dev.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "total_tiles": total_tiles,
        "ran_tiles": ran_tiles,
        "skipped_tiles": skipped_tiles,
        "gpu_seconds": t_gpu,
        "accum_device": str(accum_dev),
    }


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--scan-url", default=DEFAULT_SCAN_URL, help="Input L0 uint8 CT Zarr URL or path")
    p.add_argument("--scroll", default="PHerc0257", help="Scroll identifier stored in .zattrs")
    p.add_argument("--voxel-um", type=float, default=DEFAULT_VOXEL_UM)
    p.add_argument("--output", required=True, help="Output Stage 1 Zarr v2 directory")
    p.add_argument("--preset", choices=sorted(PRESETS), default=None, help="Predefined PHerc0257 bbox")
    p.add_argument(
        "--bbox",
        type=int,
        nargs=6,
        metavar=("Z0", "Z1", "Y0", "Y1", "X0", "X1"),
        default=None,
        help="Explicit global L0 bbox [z0 z1 y0 y1 x0 x1] (overrides --preset)",
    )
    p.add_argument("--atlas-repo", default="/home/ubuntu/qual-reverse-eng/repos/atlas-mini-h")
    p.add_argument(
        "--dinovol-path", default="/home/ubuntu/qual-reverse-eng/repos/atlas-mini-h/villa/dinovol"
    )
    p.add_argument(
        "--weights-path",
        default="/home/ubuntu/qual-reverse-eng/weights/atlas-mini-h/atlas-mini-h.safetensors",
        help="Local atlas-mini-h.safetensors (set empty string to fetch from HF Hub)",
    )
    p.add_argument(
        "--base-checkpoint",
        default="/home/ubuntu/qual-reverse-eng/weights/dinovol-781k/g256_compass_qknorm_checkpoint_step_781000.pt",
        help="Local DINOvol base checkpoint (set empty string to fetch from HF Hub)",
    )
    p.add_argument("--tile-size", type=int, default=128)
    p.add_argument("--stride", type=int, default=96)
    p.add_argument("--border-crop", type=int, default=4)
    p.add_argument("--chunk-size", type=int, default=128)
    p.add_argument("--slab-z", type=int, default=640, help="Macro-tile Z height (aligned to 128)")
    p.add_argument("--block-yx", type=int, default=1280, help="Macro-tile Y/X size (1280 or 1920 for GPU accum)")
    p.add_argument("--batch-size", type=int, default=16, help="GPU batch size (16 optimal on GH200)")
    p.add_argument("--ct-threshold", type=int, default=5, help="Foreground CT mask threshold (> thr)")
    p.add_argument(
        "--normal-min-band",
        type=int,
        default=15,
        help="Zero stored normal where band_u8 < this value (0 stores all fg; 15 cuts disk ~3x safely for NMS)",
    )
    p.add_argument(
        "--accum-device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Device for rolling ring-buffer accumulator (auto uses GPU when <= 36 GB)",
    )
    p.add_argument("--min-fg-voxels", type=int, default=64, help="Skip 128^3 tiles with fewer fg voxels")
    p.add_argument("--workers", type=int, default=32, help="Parallel threads for S3 chunk fetching")
    p.add_argument("--no-l4-mask", action="store_true", help="Disable L4 empty-air chunk skipping")
    p.add_argument("--compile", action="store_true", help="Enable torch.compile on AtlasMiniH")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no-bf16", action="store_true", help="Disable BF16 autocast")
    p.add_argument("--resume", action="store_true", help="Resume into existing output Zarr")
    p.add_argument("--dry-run", action="store_true", help="Plan macro-tiles & print estimates only")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if args.bbox is not None:
        bbox = tuple(int(v) for v in args.bbox)
    elif args.preset is not None:
        bbox = PRESETS[args.preset]
    else:
        raise SystemExit("Specify either --preset {calibration,demo_slab,full_scroll} or --bbox ...")

    print(f"[stage1] Opening CT source: {args.scan_url}", flush=True)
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

    # Filter out macro-tiles guaranteed to be 100% air via L4 mask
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
        f"[stage1] Volume={vol_shape} | BBox={bbox} | L4 mask={'ON' if reader.l4_mask is not None else 'OFF'} | "
        f"Macro-tiles={n_fg_mt}/{len(planned)} active (slab_z={args.slab_z}, block_yx={args.block_yx}) | "
        f"Max 128^3 tiles={total_grid_tiles:,}",
        flush=True,
    )
    if args.dry_run:
        return 0

    writer = Stage1ZarrWriter(
        args.output,
        bbox_zyx=bbox,
        chunk_size=args.chunk_size,
        resume=args.resume,
        metadata={
            "scroll": args.scroll,
            "scan_url": args.scan_url,
            "voxel_um": args.voxel_um,
            "ct_mask_threshold": args.ct_threshold,
            "normal_min_band": args.normal_min_band,
            "model_repo": "Qualzz20/atlas-mini-h",
            "base_model_repo": "scrollprize/g256_compassrope_qknorm_step_781000",
            "tile_size": args.tile_size,
            "stride": args.stride,
            "border_crop": args.border_crop,
            "slab_z": args.slab_z,
            "block_yx": args.block_yx,
            "batch_size": args.batch_size,
            "precision": "fp32" if args.no_bf16 else "bf16",
        },
    )

    # Filter already-completed macro-tiles on resume
    todo = []
    skipped_resume = 0
    skipped_air_mt = 0
    for mt, fetch_bbox, tile_axes, has_fg in planned:
        if writer.is_completed(mt):
            skipped_resume += 1
            continue
        if not has_fg:
            # Leave Zarr chunks absent (fill_value=0) and record completed
            writer.mark_completed(mt)
            skipped_air_mt += 1
            continue
        todo.append((mt, fetch_bbox, tile_axes))

    print(
        f"[stage1] Resume skipped={skipped_resume}, L4 empty macro-tiles={skipped_air_mt}, "
        f"Remaining macro-tiles={len(todo)}",
        flush=True,
    )
    if not todo:
        print("[stage1] All macro-tiles already complete!", flush=True)
        return 0

    device = torch.device(args.device)
    weights_path = args.weights_path if (args.weights_path and Path(args.weights_path).exists()) else None
    base_ckpt = args.base_checkpoint if (args.base_checkpoint and Path(args.base_checkpoint).exists()) else None
    t_load = time.perf_counter()
    model = load_atlas_mini_h(
        atlas_repo=args.atlas_repo if Path(args.atlas_repo).exists() else None,
        dinovol_path=args.dinovol_path if Path(args.dinovol_path).exists() else None,
        weights_path=weights_path,
        base_checkpoint=base_ckpt,
        device=device,
        compile_model=args.compile,
    )
    print(f"[stage1] Loaded AtlasMiniH on {device} in {time.perf_counter() - t_load:.1f}s", flush=True)

    # Background prefetch of next macro-tile CT overlapped with current macro-tile GPU inference
    t_wall0 = time.perf_counter()
    cum_ran = 0
    cum_skipped = 0

    def _fetch(fb: Tuple[int, int, int, int, int, int]) -> Tuple[np.ndarray, float]:
        ts = time.perf_counter()
        arr = reader.fetch_block(*fb, workers=args.workers)
        return arr, time.perf_counter() - ts

    with ThreadPoolExecutor(max_workers=1) as prefetcher:
        next_fut = prefetcher.submit(_fetch, todo[0][1])

        for idx, (mt, fetch_bbox, tile_axes) in enumerate(todo):
            ct_block, fetch_s = next_fut.result()
            if idx + 1 < len(todo):
                next_fut = prefetcher.submit(_fetch, todo[idx + 1][1])

            t_mt0 = time.perf_counter()
            stats = process_macro_tile(
                macro_bbox=mt,
                fetch_bbox=fetch_bbox,
                tile_axes=tile_axes,
                ct_block=ct_block,
                vol_shape=vol_shape,
                model=model,
                writer=writer,
                device=device,
                tile_size=args.tile_size,
                stride=args.stride,
                border_crop=args.border_crop,
                chunk_z=args.chunk_size,
                batch_size=args.batch_size,
                ct_threshold=args.ct_threshold,
                normal_min_band=args.normal_min_band,
                min_fg_voxels=args.min_fg_voxels,
                use_bf16=not args.no_bf16,
                accum_device_mode=args.accum_device,
            )
            writer.mark_completed(mt)
            del ct_block

            mt_s = time.perf_counter() - t_mt0
            cum_ran += stats["ran_tiles"]
            cum_skipped += stats["skipped_tiles"]
            elapsed = time.perf_counter() - t_wall0
            rate = stats["ran_tiles"] / max(stats["gpu_seconds"], 1e-6)
            eta_s = (elapsed / (idx + 1)) * (len(todo) - idx - 1)
            vram_gb = (
                torch.cuda.max_memory_allocated(device) / (1024**3)
                if device.type == "cuda"
                else 0.0
            )
            print(
                f"[stage1] [{idx+1}/{len(todo)}] mt={mt} | fetch={fetch_s:.1f}s proc={mt_s:.1f}s "
                f"| tiles={stats['ran_tiles']}/{stats['total_tiles']} ({rate:.1f} blk/s) "
                f"| vram_peak={vram_gb:.1f}GB | elapsed={elapsed/60:.1f}m eta={eta_s/60:.1f}m",
                flush=True,
            )

    total_s = time.perf_counter() - t_wall0
    print(
        f"[stage1] DONE in {total_s/60:.2f} min | ran_tiles={cum_ran:,} skipped_air={cum_skipped:,} "
        f"| output={args.output}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
