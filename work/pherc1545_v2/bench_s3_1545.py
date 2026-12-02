#!/usr/bin/env python3
"""CPU-only S3 CT read benchmark & L4 macro-tile check for PHerc1545 on GH200 (zero GPU)."""
import json
import os
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

for p in (
    "/home/ubuntu/qual-reverse-eng/stage1_infer",
    "/home/ubuntu/qual-reverse-eng",
):
    if p not in sys.path:
        sys.path.insert(0, p)

from infer_pherc0257 import enumerate_macro_tiles
from tiling import dynamic_fetch_bounds
from zarr_io import ZarrCTReader

CT_1545 = "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc1545/volumes/20250821151648-9.362um-1.2m-113keV-masked.zarr/0"
BBOX = (0, 20960, 0, 7506, 0, 7506)


def main():
    t0 = time.perf_counter()
    reader = ZarrCTReader(CT_1545, ct_threshold=5, use_l4_mask=True)
    dt_open = time.perf_counter() - t0
    print(f"[bench_s3_1545] Opened in {dt_open:.2f}s | shape={reader.shape} chunks={reader.chunks} l4={'ON' if reader.l4_mask is not None else 'OFF'}", flush=True)

    # Check if top slice Z=20960 (dropped for 2-vx even alignment) has any L4 foreground
    top_slice_fg = reader.region_might_have_fg(20958, 20961, 0, 7506, 0, 7506)
    print(f"[bench_s3_1545] Z=[20958, 20961) L4 foreground: {top_slice_fg}", flush=True)

    mts = enumerate_macro_tiles(BBOX, slab_z=1280, block_yx=1280)
    active_mts = []
    per_slab = {}
    for mt in mts:
        fb, axes = dynamic_fetch_bounds(mt, reader.shape, tile_size=128, stride=96, border_crop=4)
        fg = reader.region_might_have_fg(*fb)
        z_key = f"{mt[0]}-{mt[1]}"
        per_slab.setdefault(z_key, {"total": 0, "active": 0})
        per_slab[z_key]["total"] += 1
        if fg:
            per_slab[z_key]["active"] += 1
            active_mts.append((mt, fb, len(axes[0]) * len(axes[1]) * len(axes[2])))

    print(f"[bench_s3_1545] Active macro-tiles: {len(active_mts)}/{len(mts)}", flush=True)
    for k, v in per_slab.items():
        print(f"  Z={k:>11s}: {v['active']:2d}/{v['total']:2d} active", flush=True)

    # Pick 3 representative active macro-tiles (low-mid, mid smoke slab Z=8960..10240, upper-mid)
    sample_indices = []
    for frac in (0.25, 0.50, 0.75):
        idx = min(len(active_mts) - 1, max(0, int(len(active_mts) * frac)))
        if idx not in sample_indices:
            sample_indices.append(idx)

    results = []
    for idx in sample_indices:
        mt, fb, max_tiles = active_mts[idx]
        t_f0 = time.perf_counter()
        arr = reader.fetch_block(*fb, workers=32)
        dt_f = time.perf_counter() - t_f0
        fg_frac = float((arr > 5).mean())
        gb = arr.nbytes / (1024 ** 3)
        bw_mb_s = (arr.nbytes / (1024 ** 2)) / max(dt_f, 1e-6)
        rec = {
            "mt": list(mt),
            "fetch_bbox": list(fb),
            "shape": list(arr.shape),
            "raw_gb": round(gb, 3),
            "fg_frac": round(fg_frac, 4),
            "fetch_sec": round(dt_f, 3),
            "eff_mb_s": round(bw_mb_s, 1),
            "max_tiles": max_tiles,
        }
        results.append(rec)
        print(
            f"[bench_s3_1545] mt={mt} | fetch={dt_f:.2f}s ({bw_mb_s:.0f} MB/s raw equiv) | "
            f"fg={fg_frac*100:.1f}% | max_tiles={max_tiles}",
            flush=True,
        )
        del arr

    out = {
        "vol_shape_zyx": list(reader.shape),
        "bbox_zyx": list(BBOX),
        "top_slice_fg": top_slice_fg,
        "n_macro_tiles_total": len(mts),
        "n_macro_tiles_active": len(active_mts),
        "per_slab": per_slab,
        "samples": results,
    }
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
