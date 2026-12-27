#!/usr/bin/env python3
"""Fast Face-Only Sparse Embedding Cache Builder (populates all 640-faces of a slab in ~3-4 min).

Runs `SurfaceModel` / `AtlasMiniH` strictly on the ~30-35% of `128^3` stride-96 tiles that
canonically straddle a 640-stride cube face inside `--bbox`, writing O(16)-invariant `.femb`
shards via `FaceEmbedCacheWriter` so `score_seams_embed --face-embed-cache` scores 95%+ of
all cross-cube seams on CPU in <15s!
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Set, Tuple

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
_WORK_ROOT = _THIS_DIR.parent
for _p in (str(_THIS_DIR), str(_WORK_ROOT / "stage1_infer"), str(_WORK_ROOT / "stage1b_embed")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from face_embed_cache import FaceEmbedCacheWriter, canonical_face_origin
from fused_model import load_fused_model
from tiling import intersecting_tile_origins
from zarr_io import ZarrCTReader


def enumerate_straddling_tiles(
    bbox: Tuple[int, int, int, int, int, int],
    vol_shape: Tuple[int, int, int],
    *,
    cube_size: int = 640,
    tile_size: int = 128,
    stride: int = 96,
    border_crop: int = 4,
) -> List[Tuple[int, int, int]]:
    """Return sorted unique `(tz, ty, tx)` tiles that canonically straddle any internal 640-face of `bbox`."""
    z0, z1, y0, y1, x0, x1 = bbox
    zs = intersecting_tile_origins(z0, z1, vol_shape[0], tile_size, stride, border_crop)
    ys = intersecting_tile_origins(y0, y1, vol_shape[1], tile_size, stride, border_crop)
    xs = intersecting_tile_origins(x0, x1, vol_shape[2], tile_size, stride, border_crop)

    z_faces = {canonical_face_origin(fc, stride=stride, tile_size=tile_size) for fc in range(z0 + cube_size, z1, cube_size)}
    y_faces = {canonical_face_origin(fc, stride=stride, tile_size=tile_size) for fc in range(y0 + cube_size, y1, cube_size)}
    x_faces = {canonical_face_origin(fc, stride=stride, tile_size=tile_size) for fc in range(x0 + cube_size, x1, cube_size)}

    tiles: Set[Tuple[int, int, int]] = set()
    for tz in zs:
        if tz in z_faces:
            for ty in ys:
                for tx in xs:
                    tiles.add((tz, ty, tx))
        else:
            for ty in ys:
                if ty in y_faces:
                    for tx in xs:
                        tiles.add((tz, ty, tx))
                else:
                    for tx in xs:
                        if tx in x_faces:
                            tiles.add((tz, ty, tx))
    return sorted(tiles)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scan-url", required=True)
    ap.add_argument("--bbox", type=int, nargs=6, required=True)
    ap.add_argument("--out", required=True, help="Output FaceEmbedCache directory")
    ap.add_argument("--surface-model-checkpoint", default=None)
    ap.add_argument("--head-checkpoint", default=None)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--cube-size", type=int, default=640)
    ap.add_argument("--half-width", type=int, default=24)
    ap.add_argument("--band-thr", type=float, default=0.25)
    ap.add_argument("--ct-threshold", type=int, default=5)
    ap.add_argument("--min-fg-voxels", type=int, default=64)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--compile-mode", default="default")
    ap.add_argument("--channels-last-3d", action="store_true")
    args = ap.parse_args()

    bbox = tuple(int(v) for v in args.bbox)
    reader = ZarrCTReader(args.scan_url, ct_threshold=args.ct_threshold, use_l4_mask=True)
    vol_shape = reader.shape
    tiles = enumerate_straddling_tiles(bbox, vol_shape, cube_size=args.cube_size)  # type: ignore[arg-type]
    # L4 coarse filter before reading L0 chunks
    fg_tiles = [
        (tz, ty, tx)
        for (tz, ty, tx) in tiles
        if reader.region_might_have_fg(tz, min(vol_shape[0], tz + 128), ty, min(vol_shape[1], ty + 128), tx, min(vol_shape[2], tx + 128))
    ]
    print(f"[face-cache-fast] bbox={bbox} | straddling={len(tiles):,} -> L4 fg={len(fg_tiles):,}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, info = load_fused_model(
        surface_model_checkpoint=args.surface_model_checkpoint,
        head_checkpoint=args.head_checkpoint,
        device=device,
        compile_model=args.compile,
        compile_mode=args.compile_mode,
        channels_last_3d=args.channels_last_3d,
    )
    print(f"[face-cache-fast] Loaded model: {info}", flush=True)

    writer = FaceEmbedCacheWriter(
        args.out,
        bbox_origin_zyx=(bbox[0], bbox[2], bbox[4]),
        cube_size=args.cube_size,
        stride=96,
        tile_size=128,
        half_width_l0=args.half_width,
        band_thr=args.band_thr,
        quantize_int8=True,
        embed_dim=int(info.get("embed_dim", 16)),
    )

    bs = int(args.batch_size)
    t0 = time.perf_counter()
    ran = 0
    skipped = 0
    # Group by Z-plane so each Z-plane reads cleanly from local NVMe CT cache
    by_tz = {}
    for tz, ty, tx in fg_tiles:
        by_tz.setdefault(tz, []).append((ty, tx))

    h2d = torch.empty((bs, 128, 128, 128), dtype=torch.uint8, pin_memory=(device.type == "cuda"))
    h2d_np = h2d.numpy()

    def _fetch_plane(tz_val: int, yx_list: List[Tuple[int, int]]):
        y_lo = min(y for y, _ in yx_list)
        y_hi = min(vol_shape[1], max(y for y, _ in yx_list) + 128)
        x_lo = min(x for _, x in yx_list)
        x_hi = min(vol_shape[2], max(x for _, x in yx_list) + 128)
        z_hi = min(vol_shape[0], tz_val + 128)
        blk = reader.fetch_block(tz_val, z_hi, y_lo, y_hi, x_lo, x_hi, workers=args.workers)
        return blk, (tz_val, y_lo, x_lo)

    tz_list = sorted(by_tz.keys())
    coords_buf: List[Tuple[int, int, int]] = []

    @torch.inference_mode()
    def _flush_batch():
        nonlocal ran
        b = len(coords_buf)
        if b == 0:
            return
        if args.compile and b < bs:
            h2d[b:bs].copy_(h2d[0:1].expand(bs - b, -1, -1, -1))
            t_in = h2d.to(device, non_blocking=True)
        else:
            t_in = h2d[:b].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            band_logits, _nrm, emb = model(t_in)
        if args.compile and b < bs:
            band_logits = band_logits[:b]
            emb = emb[:b]
        band_prob = band_logits[:, 0].float().sigmoid()
        writer.maybe_capture_batch(coords_buf, band_prob, emb)
        ran += b
        coords_buf.clear()

    with ThreadPoolExecutor(max_workers=1) as pf:
        next_fut = pf.submit(_fetch_plane, tz_list[0], by_tz[tz_list[0]]) if tz_list else None
        for idx, tz_val in enumerate(tz_list):
            assert next_fut is not None
            blk, (bz0, by0, bx0) = next_fut.result()
            if idx + 1 < len(tz_list):
                next_fut = pf.submit(_fetch_plane, tz_list[idx + 1], by_tz[tz_list[idx + 1]])
            for ty, tx in by_tz[tz_val]:
                sub = blk[0:128, ty - by0 : ty - by0 + 128, tx - bx0 : tx - bx0 + 128]
                if sub.shape != (128, 128, 128):
                    sub = np.pad(sub, [(0, 128 - s) for s in sub.shape], mode="edge")
                if int(np.count_nonzero(sub > args.ct_threshold)) < args.min_fg_voxels:
                    skipped += 1
                    continue
                h2d_np[len(coords_buf)] = sub
                coords_buf.append((tz_val, ty, tx))
                if len(coords_buf) == bs:
                    _flush_batch()
            _flush_batch()
            writer.flush()
            dt = time.perf_counter() - t0
            print(
                f"[face-cache-fast] tz={tz_val} [{idx+1}/{len(tz_list)}] ran={ran:,} skip={skipped:,} "
                f"({ran/max(dt,1e-6):.1f} blk/s) saved={writer.n_tiles_saved:,} bytes={writer.n_bytes_written/1e6:.1f}MB",
                flush=True,
            )

    manifest = writer.flush()
    dt = time.perf_counter() - t0
    print(
        f"[face-cache-fast] DONE in {dt:.1f}s | ran={ran:,} ({ran/max(dt,1e-6):.1f} blk/s) | "
        f"saved={manifest['n_tiles_saved']:,} tiles, {manifest['total_bytes']/1e6:.1f} MB -> {args.out}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
