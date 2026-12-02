#!/usr/bin/env python3
"""Wrapper around perf_r2.slab_streamer.SlabExtractStreamer for PHerc1545 Baseline v2.

Enforces:
  - aff_boost = 2.0 (STRICTLY disables --aff-boost)
  - Single-threaded BLAS/OpenMP inside multiprocessing workers
  - H3 --micro-crack-bridge opt-in flag
  - 100% cube completion check before exit 0
"""
import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

for p in (
    "/home/ubuntu/qual-reverse-eng/perf_r2",
    "/home/ubuntu/qual-reverse-eng/stage2_stitch",
    "/home/ubuntu/qual-reverse-eng",
):
    if p not in sys.path:
        sys.path.insert(0, p)

from slab_streamer import SlabExtractStreamer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--embed-affinity", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=28)
    ap.add_argument("--max-cpu-threads", type=int, default=28)
    ap.add_argument("--poll-sec", type=float, default=5.0)
    ap.add_argument("--wait-zattrs-sec", type=int, default=600)
    ap.add_argument("--micro-crack-bridge", action="store_true")
    ap.add_argument("--band-thr", type=float, default=0.50)
    ap.add_argument("--band-thr-low", type=float, default=0.35)
    ap.add_argument("--min-voxels", type=int, default=600)
    ap.add_argument("--aff-min-cc", type=float, default=0.55)
    ap.add_argument("--aff-min-sp", type=float, default=0.65)
    args = ap.parse_args()

    s1_za = Path(args.pred) / ".zattrs"
    aff_za = Path(args.embed_affinity) / ".zattrs"
    t0 = time.time()
    while not (s1_za.exists() and aff_za.exists()):
        if time.time() - t0 > args.wait_zattrs_sec:
            raise TimeoutError(f"Timed out waiting for {s1_za} and {aff_za}")
        time.sleep(2.0)

    extract_params = {
        "band_thr": args.band_thr,
        "band_thr_low": args.band_thr_low,
        "micro_size": 96,
        "min_face_contacts": 3,
        "min_voxels": args.min_voxels,
        "cannot_link_t_max": 42.0,
        "cannot_link_min_hits": 12,
        "cannot_link_min_frac": 0.03,
        "aff_min_cc": args.aff_min_cc,
        "aff_min_sp": args.aff_min_sp,
        "aff_boost": 2.0,  # Strictly disable aff_boost!
        "micro_crack_bridge": bool(args.micro_crack_bridge),
        "h3_max_gap_vx": 5.5,
        "h3_min_normal_dot": 0.96,
        "h3_max_coplanar_vx": 0.85,
        "h3_max_embed_dist": 0.70,
        "h3_min_step_aff": 0.85,
        "h3_min_bridge_pairs": 6,
    }
    streamer = SlabExtractStreamer(
        pred_path=args.pred,
        out_dir=args.out,
        embed_affinity_path=args.embed_affinity,
        workers=args.jobs,
        max_cpu_threads=args.max_cpu_threads,
        poll_sec=args.poll_sec,
        resume=True,
        extract_params=extract_params,
    )
    manifest = streamer.run(once=False, verbose=True)
    n_tot = int(manifest["summary"]["n_cubes_total"])
    n_done = int(manifest["summary"]["n_cubes_completed"])
    print(
        f"[stream_extract_1545] COMPLETE: {n_done}/{n_tot} cubes extracted "
        f"(aff_boost=2.0, h3={args.micro_crack_bridge})",
        flush=True,
    )
    if n_done != n_tot:
        sys.exit(2)


if __name__ == "__main__":
    main()
