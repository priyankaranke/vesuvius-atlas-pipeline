#!/usr/bin/env python3
"""Parallel 3-Shard GPU-Resident Fast Studio Ink Runner for PHerc1545 Baseline v2.

Runs N concurrent GPU workers (modulo-N interleaved by rank so every shard gets
equal big+small sheet area) writing disjoint asset files into `export/studio/` and
disjoint `studio_index_shard{k}.json` files (zero lock/write races!), then
atomically merges into canonical `export/studio/studio_index.json`, updates
`stage_timings.json`, and invokes `run_pherc1545_v2.py --skip-completed` to emit
canonical `pherc1545_v2_summary.json`.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

for _p in (
    "/home/ubuntu/qual-reverse-eng/fast_refit",
    "/home/ubuntu/qual-reverse-eng/studio_infer",
    "/home/ubuntu/qual-reverse-eng",
):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _save_shard_index_atomic(idx_path: Path, index_data: Dict[str, Any]) -> None:
    index_data["updated_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    index_data["n_scored"] = len(index_data["feuilles"])
    tmp_path = idx_path.with_suffix(".tmp.json")
    tmp_path.write_text(json.dumps(index_data, indent=2), encoding="utf-8")
    os.replace(tmp_path, idx_path)


def _assets_exist(studio_dir: Path, fid: str) -> bool:
    for suffix in ("_ct.png", "_studio.png", "_vertex_studio.bin", "_vertex_ct.bin"):
        p = studio_dir / f"{fid}{suffix}"
        if not p.exists() or p.stat().st_size == 0:
            return False
    return True


def run_worker(args: argparse.Namespace) -> int:
    import numpy as np
    import torch
    from fast_studio import (
        FastStudioPredictor,
        _import_studio_helpers,
        sample_ct17_gpu_resident,
    )

    Image, rsf = _import_studio_helpers()
    CachedCTVolume = rsf.CachedCTVolume
    _GPUChunkCache = rsf._GPUChunkCache
    _collect_touched_chunk_keys_fast = rsf._collect_touched_chunk_keys_fast
    _contrast_stretch_u8 = rsf._contrast_stretch_u8
    _resize_u8_preserving_strokes = rsf._resize_u8_preserving_strokes
    _sample_vertex_arrays_from_2d = rsf._sample_vertex_arrays_from_2d
    compute_grid_normals = rsf.compute_grid_normals
    load_tifxyz_grid = rsf.load_tifxyz_grid
    upsample_grid_to_1vx = rsf.upsample_grid_to_1vx

    t_all = time.perf_counter()
    exp_p = Path(args.export_dir)
    studio_dir = exp_p / "studio"
    studio_dir.mkdir(parents=True, exist_ok=True)

    exp_manifest = json.loads((exp_p / "export_manifest.json").read_text(encoding="utf-8"))
    voxel_um = float(exp_manifest.get("voxel_um", 9.362))
    feuilles = list(exp_manifest["feuilles"])

    # Read-only snapshot of already-completed canonical index + this shard's own index
    completed_ids = set()
    canon_idx_path = studio_dir / "studio_index.json"
    if canon_idx_path.exists():
        try:
            c_data = json.loads(canon_idx_path.read_text(encoding="utf-8"))
            for fid in c_data.get("feuilles", {}).keys():
                if _assets_exist(studio_dir, fid):
                    completed_ids.add(fid)
        except Exception as e:
            print(f"[shard {args.shard_idx}] Warning reading canonical studio_index.json: {e}", flush=True)

    shard_idx_path = studio_dir / f"studio_index_shard{args.shard_idx}.json"
    if shard_idx_path.exists():
        shard_data = json.loads(shard_idx_path.read_text(encoding="utf-8"))
        shard_data.setdefault("feuilles", {})
        for fid in list(shard_data["feuilles"].keys()):
            if _assets_exist(studio_dir, fid):
                completed_ids.add(fid)
            else:
                shard_data["feuilles"].pop(fid, None)
    else:
        shard_data = {
            "schema_version": 1,
            "model_name": "studio",
            "runner": "fast_studio_gpu_resident",
            "batch_size": int(args.batch_size),
            "checkpoint": str(args.checkpoint),
            "pixel_spacing_vx": 1.0,
            "sign_mode": args.sign_mode,
            "combine_mode": "max",
            "voxel_um": voxel_um,
            "updated_utc": "",
            "n_scored": 0,
            "feuilles": {},
        }

    # Modulo-N interleaved assignment so every shard gets balanced big + small sheets
    todo_items: List[Tuple[int, Dict[str, Any]]] = []
    n_skipped = 0
    for rank_i, fd in enumerate(feuilles, start=1):
        if (rank_i - 1) % args.num_shards != args.shard_idx:
            continue
        fid = fd["name"]
        if fid in completed_ids:
            n_skipped += 1
            continue
        todo_items.append((rank_i, fd))

    ct_vol = CachedCTVolume(
        args.ct_url,
        max_cache_gb=args.max_cache_gb,
        fetch_workers=args.fetch_workers,
    )
    t_load0 = time.perf_counter()
    predictor = FastStudioPredictor(
        args.checkpoint,
        fli_repo=args.fli_repo,
        batch_size=args.batch_size,
        inductor_cache_dir=args.inductor_cache_dir,
    )
    t_load_s = time.perf_counter() - t_load0

    gpu_cache = _GPUChunkCache(ct_vol.chunks, device="cuda", max_chunks=args.gpu_cache_chunks)
    px_area_mm2 = ((voxel_um * 1.0) * 1e-3) ** 2

    print(
        f"[shard {args.shard_idx}/{args.num_shards}] {len(todo_items)} todo ({n_skipped} already done) | "
        f"bs={args.batch_size} sign={args.sign_mode} gpu_cache_chunks={args.gpu_cache_chunks} "
        f"fetch_workers={args.fetch_workers} load={t_load_s:.1f}s",
        flush=True,
    )

    def _prepare_and_prefetch(item: Tuple[int, Dict[str, Any]]):
        rank_i, fd = item
        fid = fd["name"]
        seg_dir = Path(fd["tifxyz_dir"])
        if not seg_dir.exists():
            seg_dir = exp_p / "tifxyz" / f"{fid}.tifxyz"
        xyz, valid_grid, meta = load_tifxyz_grid(seg_dir)
        scale_xy = tuple(float(v) for v in meta["scale"])
        nrm_grid = compute_grid_normals(xyz, valid_grid)
        pts_up, nrm_up, valid_up, up_h, up_w = upsample_grid_to_1vx(
            xyz, nrm_grid, valid_grid, scale_xy, pixel_spacing_vx=1.0
        )
        if np.any(valid_up):
            rr, cc = np.nonzero(valid_up)
            chunk_keys, _, _ = _collect_touched_chunk_keys_fast(pts_up[rr, cc], nrm_up[rr, cc], ct_vol)
            ct_vol.prefetch_chunks(chunk_keys)
        return rank_i, fd, valid_grid, pts_up, nrm_up, valid_up, up_h, up_w

    index_lock = threading.Lock()
    done_counter = [0]
    total_todo = len(todo_items)

    def _postprocess(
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
        t0_f: float,
    ) -> None:
        ct_png_name = f"{fid}_ct.png"
        st_png_name = f"{fid}_studio.png"
        v_st_name = f"{fid}_vertex_studio.bin"
        v_ct_name = f"{fid}_vertex_ct.bin"

        oH, oW = valid_up.shape
        tH, tW = oH, oW

        ct_mid_stretch = _contrast_stretch_u8(ct_mid_u8, valid_up)
        v_studio_u8, v_ct_u8 = _sample_vertex_arrays_from_2d(
            prob_up, ct_mid_stretch, valid_grid, up_h, up_w
        )
        n_valid_verts = int(v_studio_u8.size)
        (studio_dir / v_st_name).write_bytes(v_studio_u8.tobytes())
        (studio_dir / v_ct_name).write_bytes(v_ct_u8.tobytes())

        if max(oH, oW) > 2048:
            ratio = 2048.0 / float(max(oH, oW))
            tH = max(2, int(round(oH * ratio)))
            tW = max(2, int(round(oW * ratio)))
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

        elapsed = time.perf_counter() - t0_f
        rec = {
            "name": fid,
            "n_valid_verts": n_valid_verts,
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
            shard_data["feuilles"][fid] = rec
            done_counter[0] += 1
            dc = done_counter[0]
            if dc % 5 == 0 or dc == total_todo or rank_i <= 30:
                _save_shard_index_atomic(shard_idx_path, shard_data)
            if dc <= 10 or dc % 10 == 0 or dc == total_todo:
                dt_run = time.perf_counter() - t_all
                rate = dc / max(dt_run, 1e-6)
                eta_m = (total_todo - dc) / max(rate, 1e-6) / 60.0
                print(
                    f"[shard {args.shard_idx}] [{dc}/{total_todo}] rank={rank_i} {fid}: up={oH}x{oW} "
                    f"p99={p99_p:.3f} ink>0.5={ink_gt05:.2f}mm^2 (samp={t_samp:.2f}s inf={t_inf:.2f}s) | "
                    f"elapsed={dt_run/60:.1f}m eta={eta_m:.1f}m",
                    flush=True,
                )

    try:
        if todo_items:
            with ThreadPoolExecutor(max_workers=2) as prefetcher, ThreadPoolExecutor(max_workers=3) as post_pool:
                next_fut = prefetcher.submit(_prepare_and_prefetch, todo_items[0])
                pending_posts = []
                for idx_t, _item in enumerate(todo_items):
                    t0 = time.perf_counter()
                    rank_i, fd, valid_grid, pts_up, nrm_up, valid_up, up_h, up_w = next_fut.result()
                    if idx_t + 1 < len(todo_items):
                        next_fut = prefetcher.submit(_prepare_and_prefetch, todo_items[idx_t + 1])

                    fid = fd["name"]
                    if not np.any(valid_up):
                        continue

                    t_samp0 = time.perf_counter()
                    ct17_gpu = sample_ct17_gpu_resident(
                        pts_up, nrm_up, valid_up, ct_vol, device="cuda", gpu_cache=gpu_cache
                    )
                    torch.cuda.synchronize()
                    t_samp = time.perf_counter() - t_samp0

                    t_inf0 = time.perf_counter()
                    valid_up_gpu = torch.from_numpy(np.ascontiguousarray(valid_up)).to("cuda", non_blocking=True)
                    prob_up, best_sign, pos_p99, neg_p99 = predictor.predict_ct17_gpu(
                        ct17_gpu,
                        valid_up_gpu,
                        sign_mode=args.sign_mode,
                        combine_mode="max",
                        pts_up=pts_up,
                        nrm_up=nrm_up,
                        valid_up_np=valid_up,
                    )
                    t_inf = time.perf_counter() - t_inf0

                    ct_mid_u8 = ct17_gpu[8].cpu().numpy()
                    del ct17_gpu, valid_up_gpu

                    while len(pending_posts) >= 4:
                        pending_posts.pop(0).result()
                    pending_posts.append(
                        post_pool.submit(
                            _postprocess,
                            rank_i, fid, valid_grid, valid_up, up_h, up_w,
                            ct_mid_u8, prob_up, best_sign, pos_p99, neg_p99,
                            t_samp, t_inf, t0,
                        )
                    )

                for fut in pending_posts:
                    fut.result()
        _save_shard_index_atomic(shard_idx_path, shard_data)
    finally:
        ct_vol.close()
        del gpu_cache

    wall_s = time.perf_counter() - t_all
    print(
        f"[shard {args.shard_idx}/{args.num_shards}] DONE: scored={done_counter[0]} skipped={n_skipped} wall={wall_s/60:.2f}m",
        flush=True,
    )
    return 0


def merge_and_finalize(args: argparse.Namespace, wall_s: float, peak_vram_mib: int) -> None:
    run_dir = Path(args.run_dir)
    exp_p = Path(args.export_dir)
    studio_dir = exp_p / "studio"
    exp_manifest = json.loads((exp_p / "export_manifest.json").read_text(encoding="utf-8"))
    feuilles = list(exp_manifest["feuilles"])
    voxel_um = float(exp_manifest.get("voxel_um", 9.362))

    merged_feuilles: Dict[str, Any] = {}
    canon_idx_path = studio_dir / "studio_index.json"
    if canon_idx_path.exists():
        c_data = json.loads(canon_idx_path.read_text(encoding="utf-8"))
        merged_feuilles.update(c_data.get("feuilles", {}))

    shard_paths = []
    for k in range(args.num_shards):
        sp = studio_dir / f"studio_index_shard{k}.json"
        if sp.exists():
            sd = json.loads(sp.read_text(encoding="utf-8"))
            merged_feuilles.update(sd.get("feuilles", {}))
            shard_paths.append(sp)

    # Order strictly by export_manifest rank and verify 100% disk asset presence
    ordered: Dict[str, Any] = {}
    missing_idx = []
    missing_assets = []
    for fd in feuilles:
        fid = fd["name"]
        if fid not in merged_feuilles:
            missing_idx.append(fid)
            continue
        if not _assets_exist(studio_dir, fid):
            missing_assets.append(fid)
            continue
        ordered[fid] = merged_feuilles[fid]

    if missing_idx or missing_assets:
        raise RuntimeError(
            f"Incomplete studio merge! missing_idx={len(missing_idx)} ({missing_idx[:5]}), "
            f"missing_assets={len(missing_assets)} ({missing_assets[:5]})"
        )

    final_index = {
        "schema_version": 1,
        "model_name": "studio",
        "runner": "fast_studio_gpu_resident_sharded",
        "num_shards": int(args.num_shards),
        "batch_size": int(args.batch_size),
        "checkpoint": str(args.checkpoint),
        "pixel_spacing_vx": 1.0,
        "sign_mode": args.sign_mode,
        "combine_mode": "max",
        "voxel_um": voxel_um,
        "updated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "n_scored": len(ordered),
        "feuilles": ordered,
    }
    tmp_p = studio_dir / "studio_index.tmp.json"
    tmp_p.write_text(json.dumps(final_index, indent=2), encoding="utf-8")
    os.replace(tmp_p, canon_idx_path)

    for sp in shard_paths:
        sp.unlink(missing_ok=True)

    ink05 = sum(float(v["ink_area_mm2_gt05"]) for v in ordered.values())
    print(
        f"[studio-sharded] MERGED {len(ordered)}/{len(feuilles)} sheets (100% assets verified!) | "
        f"total ink>0.5 = {ink05:.2f} mm^2 ({ink05/100:.2f} cm^2) -> {canon_idx_path}",
        flush=True,
    )

    # Record studio_infer timing and finalize canonical pherc1545_v2_summary.json
    timings_path = run_dir / "stage_timings.json"
    timings = json.loads(timings_path.read_text(encoding="utf-8")) if timings_path.exists() else {}
    timings["studio_infer"] = {
        "wall_sec": round(wall_s, 3),
        "wall_min": round(wall_s / 60.0, 3),
        "returncode": 0,
        "peak_vram_mib": peak_vram_mib,
        "num_shards": int(args.num_shards),
        "log": str(run_dir / "studio_sharded_master.log"),
    }
    timings_path.write_text(json.dumps(timings, indent=2), encoding="utf-8")

    if args.finalize_summary:
        cmd = [str(run_dir / "run_pherc1545_v2.sh")]
        print(f"[studio-sharded] Running summary finalizer: {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)


def run_orchestrator(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    py = sys.executable
    script = str(Path(__file__).resolve())

    vram_peak = [0]
    stop_evt = threading.Event()

    def _vram_mon():
        while not stop_evt.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    text=True,
                    timeout=5,
                ).strip()
                val = int(out.splitlines()[0].strip())
                if val > vram_peak[0]:
                    vram_peak[0] = val
            except Exception:
                pass
            stop_evt.wait(2.0)

    t_mon = threading.Thread(target=_vram_mon, daemon=True)
    t_mon.start()

    t0 = time.perf_counter()
    procs = []
    log_files = []
    try:
        for k in range(args.num_shards):
            cmd = [
                py, script,
                "--mode", "worker",
                "--shard-idx", str(k),
                "--num-shards", str(args.num_shards),
                "--run-dir", str(args.run_dir),
                "--export-dir", str(args.export_dir),
                "--ct-url", args.ct_url,
                "--checkpoint", args.checkpoint,
                "--fli-repo", args.fli_repo,
                "--batch-size", str(args.batch_size),
                "--sign-mode", args.sign_mode,
                "--fetch-workers", str(args.fetch_workers),
                "--max-cache-gb", str(args.max_cache_gb),
                "--gpu-cache-chunks", str(args.gpu_cache_chunks),
                "--inductor-cache-dir", args.inductor_cache_dir,
            ]
            lf = open(run_dir / f"studio_shard{k}.log", "w", encoding="utf-8")
            log_files.append(lf)
            env = os.environ.copy()
            env.update({
                "PYTHONUNBUFFERED": "1",
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "NUMEXPR_NUM_THREADS": "1",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                "TORCHINDUCTOR_CACHE_DIR": args.inductor_cache_dir,
            })
            print(f"[studio-sharded] Launching shard {k}/{args.num_shards} -> studio_shard{k}.log", flush=True)
            p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
            procs.append((k, p))
            if k + 1 < args.num_shards:
                time.sleep(args.stagger_sec)

        rcs = []
        for k, p in procs:
            rc = p.wait()
            rcs.append((k, rc))
            print(f"[studio-sharded] Shard {k} exited rc={rc}", flush=True)
    finally:
        for lf in log_files:
            lf.close()
        stop_evt.set()
        t_mon.join(timeout=3)

    wall_s = time.perf_counter() - t0
    bad = [(k, rc) for k, rc in rcs if rc != 0]
    if bad:
        print(f"[studio-sharded] ERROR: shards failed: {bad}", flush=True)
        return 1

    print(
        f"[studio-sharded] All {args.num_shards} shards finished cleanly in {wall_s/60:.2f}m "
        f"(peak_vram={vram_peak[0]} MiB)",
        flush=True,
    )
    merge_and_finalize(args, wall_s, vram_peak[0])
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("orchestrate", "worker", "merge"), default="orchestrate")
    ap.add_argument("--num-shards", type=int, default=3)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--run-dir", default="/home/ubuntu/qual-reverse-eng/runs/pherc1545_v2")
    ap.add_argument("--export-dir", default="/home/ubuntu/qual-reverse-eng/runs/pherc1545_v2/export")
    ap.add_argument(
        "--ct-url",
        default="https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc1545/volumes/20250821151648-9.362um-1.2m-113keV-masked.zarr/0",
    )
    ap.add_argument(
        "--checkpoint",
        default="/home/ubuntu/studio-scratch-export-check-20261028/published/model.safetensors",
    )
    ap.add_argument("--fli-repo", default="/home/ubuntu/first-letters-inference-optimized")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--sign-mode", default="both", choices=("both", "auto", "pos", "neg"))
    ap.add_argument("--fetch-workers", type=int, default=16)
    ap.add_argument("--max-cache-gb", type=float, default=16.0)
    ap.add_argument("--gpu-cache-chunks", type=int, default=1280)
    ap.add_argument("--stagger-sec", type=float, default=4.0)
    ap.add_argument("--inductor-cache-dir", default="/home/ubuntu/qual-reverse-eng/runs/.inductor_cache")
    ap.add_argument("--finalize-summary", action="store_true")
    args = ap.parse_args()

    if args.mode == "worker":
        return run_worker(args)
    if args.mode == "merge":
        merge_and_finalize(args, 0.0, 0)
        return 0
    return run_orchestrator(args)


if __name__ == "__main__":
    raise SystemExit(main())
