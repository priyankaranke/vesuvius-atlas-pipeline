#!/usr/bin/env python3
"""Generalized Multi-Shard GPU-Resident Fast Studio Ink Runner (Workstream B).

Runs N concurrent GPU workers (modulo-N interleaved by export rank so every shard
gets balanced large + small sheets) writing disjoint asset files into
`<export_dir>/studio/` and disjoint `studio_index_shard{k}.json` files (zero
lock/write races!).

Key features:
  1. **Zero-race modulo-N sharding**: exact lossless parity (`bs=32`, `--sign-mode both`,
     stride=64) while overlapping S3 CT chunk fetching & CPU postprocessing across N
     workers so GH200 GPU stays pegged at 100% (~30/98 GiB VRAM for 3 shards!).
  2. **Live atomic merging (`--live-merge-sec 30`)**: background thread in the
     orchestrator periodically merges canonical + `studio_index_shard{0..N-1}.json`
     into `<export_dir>/studio/studio_index.json` atomically (WITHOUT deleting shard
     JSONs until final verified merge!) so `:8910` and `:8911` stream live progress.
  3. **Crash-safe & resume-safe**: reads both canonical `studio_index.json` AND each
     shard's `studio_index_shard{k}.json` (verifying all 4 disk assets exist before
     skipping), so stopping/restarting loses zero completed sheets.
  4. **Generalized finalization (`--finalize-cmd`)**: after all shards finish and
     100% of sheets + assets are merged and verified, records `studio_infer` in
     `<run_dir>/stage_timings.json` and optionally runs `--finalize-cmd` (e.g.,
     `run_pherc0211_v2.sh` with `--skip-completed` to generate the run summary JSON).
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

_THIS_DIR = Path(__file__).resolve().parent
_WORK_ROOT = _THIS_DIR.parent
for _p in (
    str(_THIS_DIR),
    str(_WORK_ROOT / "studio_infer"),
    str(_WORK_ROOT),
    "/home/ubuntu/qual-reverse-eng/fast_refit",
    "/home/ubuntu/qual-reverse-eng/studio_infer",
    "/home/ubuntu/qual-reverse-eng",
):
    if _p not in sys.path and Path(_p).exists():
        sys.path.insert(0, _p)


DEFAULT_CHECKPOINT = "/home/ubuntu/studio-scratch-export-check-20261028/published/model.safetensors"
DEFAULT_FLI_REPO = "/home/ubuntu/first-letters-inference-optimized"
DEFAULT_INDUCTOR_CACHE = "/home/ubuntu/qual-reverse-eng/runs/.inductor_cache"


def _save_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    tmp_path = path.with_name(f"{path.stem}.tmp.{os.getpid()}.{threading.get_ident()}.json")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


def _save_shard_index_atomic(idx_path: Path, index_data: Dict[str, Any]) -> None:
    index_data["updated_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    index_data["n_scored"] = len(index_data["feuilles"])
    _save_json_atomic(idx_path, index_data)


def _assets_exist(studio_dir: Path, fid: str) -> bool:
    for suffix in ("_ct.png", "_studio.png", "_vertex_studio.bin", "_vertex_ct.bin"):
        p = studio_dir / f"{fid}{suffix}"
        if not p.exists() or p.stat().st_size == 0:
            return False
    return True


def merge_studio_indices(
    *,
    export_dir: Path,
    studio_dir_override: Optional[Path] = None,
    num_shards: int,
    batch_size: int = 32,
    stride: int = 64,
    quadtree_thr: float = 0.0,
    checkpoint: str = DEFAULT_CHECKPOINT,
    sign_mode: str = "both",
    combine_mode: str = "max",
    pixel_spacing_vx: float = 1.0,
    seed_feuilles: Optional[Dict[str, Any]] = None,
    sheet_filter: Optional[set] = None,
    require_complete: bool = False,
    cleanup_shards: bool = False,
) -> Dict[str, Any]:
    """Atomically merge canonical + `studio_index_shard{0..N-1}.json` into `studio_index.json`.

    When `require_complete=False` (used by `--live-merge-sec`), merges all currently
    completed verified sheets without deleting shard JSONs.
    When `require_complete=True` (final merge), enforces 100% coverage & asset integrity
    and optionally removes shard JSONs when `cleanup_shards=True`.
    """
    exp_p = Path(export_dir)
    studio_dir = Path(studio_dir_override) if studio_dir_override else (exp_p / "studio")
    studio_dir.mkdir(parents=True, exist_ok=True)
    exp_manifest = json.loads((exp_p / "export_manifest.json").read_text(encoding="utf-8"))
    feuilles = list(exp_manifest["feuilles"])
    if sheet_filter:
        feuilles = [fd for fd in feuilles if fd["name"] in sheet_filter]
    voxel_um = float(exp_manifest.get("voxel_um", 9.362))

    merged_feuilles: Dict[str, Any] = {}
    if seed_feuilles:
        merged_feuilles.update(seed_feuilles)

    canon_idx_path = studio_dir / "studio_index.json"
    if canon_idx_path.exists():
        try:
            c_data = json.loads(canon_idx_path.read_text(encoding="utf-8"))
            merged_feuilles.update(c_data.get("feuilles", {}))
        except Exception:
            pass

    shard_paths: List[Path] = []
    for k in range(int(num_shards)):
        sp = studio_dir / f"studio_index_shard{k}.json"
        if not sp.exists():
            continue
        try:
            sd = json.loads(sp.read_text(encoding="utf-8"))
            merged_feuilles.update(sd.get("feuilles", {}))
            shard_paths.append(sp)
        except Exception:
            # Tolerate transient read issue during live merge; fail hard on final merge
            if require_complete:
                raise

    ordered: Dict[str, Any] = {}
    missing_idx: List[str] = []
    missing_assets: List[str] = []
    for fd in feuilles:
        fid = fd["name"]
        if fid not in merged_feuilles:
            missing_idx.append(fid)
            continue
        if not _assets_exist(studio_dir, fid):
            missing_assets.append(fid)
            continue
        ordered[fid] = merged_feuilles[fid]

    if require_complete and (missing_idx or missing_assets):
        raise RuntimeError(
            f"Incomplete studio merge! missing_idx={len(missing_idx)} ({missing_idx[:5]}), "
            f"missing_assets={len(missing_assets)} ({missing_assets[:5]})"
        )

    final_index = {
        "schema_version": 1,
        "model_name": "studio",
        "runner": "fast_studio_gpu_resident_sharded",
        "num_shards": int(num_shards),
        "batch_size": int(batch_size),
        "stride": int(stride),
        "quadtree_wake_thr": float(quadtree_thr),
        "checkpoint": str(checkpoint),
        "pixel_spacing_vx": float(pixel_spacing_vx),
        "sign_mode": str(sign_mode),
        "combine_mode": str(combine_mode),
        "voxel_um": voxel_um,
        "updated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "n_scored": len(ordered),
        "feuilles": ordered,
    }
    _save_json_atomic(canon_idx_path, final_index)

    if cleanup_shards:
        for sp in shard_paths:
            sp.unlink(missing_ok=True)

    return {
        "n_scored": len(ordered),
        "n_total": len(feuilles),
        "ink_area_mm2_gt05": round(sum(float(v.get("ink_area_mm2_gt05", 0.0)) for v in ordered.values()), 3),
        "index_path": str(canon_idx_path),
    }


def run_worker(args: argparse.Namespace) -> int:
    import numpy as np
    import torch
    import inline_thumbs as it_mod
    import text_clarity as tc_mod
    import triton_ct17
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
    studio_dir = Path(args.studio_dir) if args.studio_dir else (exp_p / "studio")
    studio_dir.mkdir(parents=True, exist_ok=True)
    thumbs_dir = studio_dir / "thumbs"
    use_inline_thumbs = not bool(args.no_inline_thumbs)
    use_inline_clarity = not bool(args.no_inline_clarity)
    use_triton_ct17 = not bool(args.no_triton_ct17)
    if use_inline_thumbs:
        it_mod.ensure_thumb_version_marker(thumbs_dir)

    exp_manifest = json.loads((exp_p / "export_manifest.json").read_text(encoding="utf-8"))
    voxel_um = float(exp_manifest.get("voxel_um", 9.362))
    feuilles = list(exp_manifest["feuilles"])
    if args.sheet_filter:
        fset = {s.strip() for s in args.sheet_filter.split(",") if s.strip()}
        feuilles = [fd for fd in feuilles if fd["name"] in fset]
    if args.max_feuilles is not None:
        feuilles = feuilles[: int(args.max_feuilles)]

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
            "runner": "fast_studio_gpu_resident_sharded",
            "batch_size": int(args.batch_size),
            "stride": int(args.stride),
            "quadtree_wake_thr": float(args.quadtree_thr),
            "checkpoint": str(args.checkpoint),
            "pixel_spacing_vx": float(args.pixel_spacing),
            "sign_mode": args.sign_mode,
            "combine_mode": args.combine_mode,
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

    if not todo_items:
        _save_shard_index_atomic(shard_idx_path, shard_data)
        print(
            f"[shard {args.shard_idx}/{args.num_shards}] 0 todo ({n_skipped} already done) — exiting cleanly.",
            flush=True,
        )
        return 0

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
        stride=args.stride,
        quadtree_wake_thr=args.quadtree_thr,
        use_cudagraph=args.use_cudagraph,
        inductor_cache_dir=args.inductor_cache_dir,
    )
    t_load_s = time.perf_counter() - t_load0

    gpu_cache = _GPUChunkCache(ct_vol.chunks, device="cuda", max_chunks=args.gpu_cache_chunks)
    px_area_mm2 = ((voxel_um * float(args.pixel_spacing)) * 1e-3) ** 2

    print(
        f"[shard {args.shard_idx}/{args.num_shards}] {len(todo_items)} todo ({n_skipped} already done) | "
        f"bs={args.batch_size} stride={args.stride} qt={args.quadtree_thr} cg={args.use_cudagraph} "
        f"triton_ct17={use_triton_ct17} sign={args.sign_mode} gpu_cache_chunks={args.gpu_cache_chunks} "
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
        if use_triton_ct17:
            vq = valid_grid[:-1, :-1] & valid_grid[1:, :-1] & valid_grid[:-1, 1:] & valid_grid[1:, 1:]
            if np.any(vq):
                ck, _, _ = triton_ct17.collect_touched_chunk_keys_coarse(
                    xyz, vq, 0, vq.shape[0] - 1, ct_vol, nrm_grid=nrm_grid
                )
                ct_vol.prefetch_chunks(ck)
            return rank_i, fd, xyz, nrm_grid, valid_grid, scale_xy, None, None, None, 0, 0
        pts_up, nrm_up, valid_up, up_h, up_w = upsample_grid_to_1vx(
            xyz, nrm_grid, valid_grid, scale_xy, pixel_spacing_vx=float(args.pixel_spacing)
        )
        if np.any(valid_up):
            rr, cc = np.nonzero(valid_up)
            chunk_keys, _, _ = _collect_touched_chunk_keys_fast(pts_up[rr, cc], nrm_up[rr, cc], ct_vol)
            ct_vol.prefetch_chunks(chunk_keys)
        return rank_i, fd, xyz, nrm_grid, valid_grid, scale_xy, pts_up, nrm_up, valid_up, up_h, up_w

    index_lock = threading.Lock()
    done_counter = [0]
    last_flush_t = [time.perf_counter()]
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

        max_dim = int(args.max_png_dim)
        if max(oH, oW) > max_dim:
            ratio = float(max_dim) / float(max(oH, oW))
            tH = max(2, int(round(oH * ratio)))
            tW = max(2, int(round(oW * ratio)))
        ct_png_arr = _resize_u8_preserving_strokes(ct_mid_stretch, (tH, tW), max_pool_mode=False)
        st_u8_full = np.where(valid_up, np.clip(np.rint(prob_up * 255.0), 0, 255), 0).astype(np.uint8)
        st_png_arr = _resize_u8_preserving_strokes(st_u8_full, (tH, tW), max_pool_mode=True)
        Image.fromarray(ct_png_arr, mode="L").save(studio_dir / ct_png_name)
        Image.fromarray(st_png_arr, mode="L").save(studio_dir / st_png_name)

        if use_inline_thumbs:
            it_mod.emit_subturbo_v2_thumbs_inline(ct_png_arr, st_png_arr, thumbs_dir, fid)

        vp = prob_up[valid_up]
        max_p = float(vp.max()) if vp.size else 0.0
        if vp.size:
            step_q = max(1, vp.size // 250_000)
            p95_p, p99_p = [float(v) for v in np.percentile(vp[::step_q], [95, 99])]
        else:
            p95_p, p99_p = 0.0, 0.0
        mean_p = float(vp.mean()) if vp.size else 0.0
        ink_gt05 = float((vp >= 0.5).sum()) * px_area_mm2
        ink_gt03 = float((vp >= 0.3).sum()) * px_area_mm2

        clarity_fields: Dict[str, Any] = {}
        if use_inline_clarity:
            mm_px = float(voxel_um * float(args.pixel_spacing)) * 1e-3 * 0.5 * (float(oH) / float(tH) + float(oW) / float(tW))
            clarity_fields = tc_mod.compute_text_clarity(st_png_arr, valid=None, mm_per_px=mm_px, ct_u8=ct_png_arr)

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
        rec.update(clarity_fields)
        with index_lock:
            shard_data["feuilles"][fid] = rec
            done_counter[0] += 1
            dc = done_counter[0]
            now = time.perf_counter()
            if dc <= 15 or dc % 5 == 0 or dc == total_todo or (now - last_flush_t[0]) >= 20.0:
                _save_shard_index_atomic(shard_idx_path, shard_data)
                last_flush_t[0] = now
            if dc <= 10 or dc % 10 == 0 or dc == total_todo:
                dt_run = now - t_all
                rate = dc / max(dt_run, 1e-6)
                eta_m = (total_todo - dc) / max(rate, 1e-6) / 60.0
                cl_s = f" cl={rec['text_clarity_score']:.1f}" if "text_clarity_score" in rec else ""
                print(
                    f"[shard {args.shard_idx}] [{dc}/{total_todo}] rank={rank_i} {fid}: up={oH}x{oW} "
                    f"p99={p99_p:.3f} ink>0.5={ink_gt05:.2f}mm^2{cl_s} (samp={t_samp:.2f}s inf={t_inf:.2f}s) | "
                    f"elapsed={dt_run/60:.1f}m eta={eta_m:.1f}m",
                    flush=True,
                )

    try:
        from collections import deque

        prefetch_depth = 3 if use_triton_ct17 else 2
        post_workers = max(3, min(8, (os.cpu_count() or 8) // max(2 * args.num_shards, 2)))
        with ThreadPoolExecutor(max_workers=prefetch_depth) as prefetcher, ThreadPoolExecutor(max_workers=post_workers) as post_pool:
            pref_q = deque()
            next_sub = 0
            while next_sub < min(prefetch_depth, len(todo_items)):
                pref_q.append(prefetcher.submit(_prepare_and_prefetch, todo_items[next_sub]))
                next_sub += 1
            pending_posts = []
            for idx_t, _item in enumerate(todo_items):
                t0 = time.perf_counter()
                rank_i, fd, xyz, nrm_grid, valid_grid, scale_xy, pts_up, nrm_up, valid_up, up_h, up_w = pref_q.popleft().result()
                if next_sub < len(todo_items):
                    pref_q.append(prefetcher.submit(_prepare_and_prefetch, todo_items[next_sub]))
                    next_sub += 1

                fid = fd["name"]
                t_samp0 = time.perf_counter()
                if use_triton_ct17:
                    ct17_gpu, valid_up_gpu, up_h, up_w = triton_ct17.upsample_and_sample_ct17_triton(
                        xyz,
                        nrm_grid,
                        valid_grid,
                        scale_xy,
                        ct_vol,
                        pixel_spacing_vx=float(args.pixel_spacing),
                        device="cuda",
                        gpu_cache=gpu_cache,
                    )
                    valid_up = valid_up_gpu.cpu().numpy()
                    if not np.any(valid_up):
                        del ct17_gpu, valid_up_gpu
                        continue
                else:
                    if not np.any(valid_up):
                        continue
                    ct17_gpu = sample_ct17_gpu_resident(
                        pts_up, nrm_up, valid_up, ct_vol, device="cuda", gpu_cache=gpu_cache
                    )
                    valid_up_gpu = torch.from_numpy(np.ascontiguousarray(valid_up)).to("cuda", non_blocking=True)
                torch.cuda.synchronize()
                t_samp = time.perf_counter() - t_samp0

                t_inf0 = time.perf_counter()
                prob_up, best_sign, pos_p99, neg_p99 = predictor.predict_ct17_gpu(
                    ct17_gpu,
                    valid_up_gpu,
                    sign_mode=args.sign_mode,
                    combine_mode=args.combine_mode,
                    pts_up=pts_up if pts_up is not None else xyz,
                    nrm_up=nrm_up if nrm_up is not None else nrm_grid,
                    valid_up_np=valid_up if pts_up is not None else valid_grid,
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


def merge_and_finalize(
    args: argparse.Namespace,
    wall_s: float,
    peak_vram_mib: int,
    seed_feuilles: Optional[Dict[str, Any]] = None,
) -> None:
    run_dir = Path(args.run_dir)
    exp_p = Path(args.export_dir)
    studio_override = Path(args.studio_dir) if args.studio_dir else None
    fset = {s.strip() for s in args.sheet_filter.split(",") if s.strip()} if args.sheet_filter else None

    res = merge_studio_indices(
        export_dir=exp_p,
        studio_dir_override=studio_override,
        num_shards=args.num_shards,
        batch_size=args.batch_size,
        stride=args.stride,
        quadtree_thr=args.quadtree_thr,
        checkpoint=args.checkpoint,
        sign_mode=args.sign_mode,
        combine_mode=args.combine_mode,
        pixel_spacing_vx=args.pixel_spacing,
        seed_feuilles=seed_feuilles,
        sheet_filter=fset,
        require_complete=True,
        cleanup_shards=True,
    )
    print(
        f"[studio-sharded] MERGED {res['n_scored']}/{res['n_total']} sheets (100% assets verified!) | "
        f"total ink>0.5 = {res['ink_area_mm2_gt05']:.2f} mm^2 ({res['ink_area_mm2_gt05']/100:.2f} cm^2) "
        f"-> {res['index_path']}",
        flush=True,
    )

    if studio_override is None and not fset:
        timings_path = run_dir / "stage_timings.json"
        timings = json.loads(timings_path.read_text(encoding="utf-8")) if timings_path.exists() else {}
        timings["studio_infer"] = {
            "wall_sec": round(wall_s, 3),
            "wall_min": round(wall_s / 60.0, 3),
            "returncode": 0,
            "peak_vram_mib": int(peak_vram_mib),
            "num_shards": int(args.num_shards),
            "stride": int(args.stride),
            "quadtree_wake_thr": float(args.quadtree_thr),
            "log": str(run_dir / "studio_sharded_master.log"),
        }
        _save_json_atomic(timings_path, timings)

    if args.finalize_cmd:
        print(f"[studio-sharded] Running finalize command: {args.finalize_cmd}", flush=True)
        subprocess.run(args.finalize_cmd, shell=True, check=True)


def run_orchestrator(args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    exp_p = Path(args.export_dir)
    studio_override = Path(args.studio_dir) if args.studio_dir else None
    studio_dir = studio_override if studio_override else (exp_p / "studio")
    studio_dir.mkdir(parents=True, exist_ok=True)
    fset = {s.strip() for s in args.sheet_filter.split(",") if s.strip()} if args.sheet_filter else None
    py = sys.executable
    script = str(Path(__file__).resolve())

    if args.local_shards:
        local_shard_ids = [int(x.strip()) for x in args.local_shards.split(",") if x.strip()]
    else:
        local_shard_ids = list(range(int(args.num_shards)))
    is_partial_host = len(local_shard_ids) < int(args.num_shards)

    if args.auto_hw:
        import hw_profile

        prof = hw_profile.detect_studio_hw_profile(num_local_shards=len(local_shard_ids))
        print(f"[studio-sharded] Auto-HW profile ({len(local_shard_ids)} local shards): {prof.to_dict()}", flush=True)
        args.batch_size = prof.batch_size
        args.gpu_cache_chunks = prof.gpu_cache_chunks
        args.max_cache_gb = prof.max_cache_gb
        args.fetch_workers = prof.fetch_workers
        args.use_cudagraph = prof.use_cudagraph
        if not prof.use_triton_ct17:
            args.no_triton_ct17 = True

    # Capture initial canonical studio_index.json entries so live-merge never drops pre-existing sheets
    seed_feuilles: Dict[str, Any] = {}
    canon_idx_path = studio_dir / "studio_index.json"
    if canon_idx_path.exists():
        try:
            c_data = json.loads(canon_idx_path.read_text(encoding="utf-8"))
            seed_feuilles.update(c_data.get("feuilles", {}))
            print(f"[studio-sharded] Loaded {len(seed_feuilles)} pre-existing sheets from {canon_idx_path}", flush=True)
        except Exception as e:
            print(f"[studio-sharded] Warning reading initial studio_index.json: {e}", flush=True)

    vram_peak = [0]
    stop_evt = threading.Event()
    procs: List[Tuple[int, subprocess.Popen]] = []

    def _handle_sig(signum, _frame):
        print(f"[studio-sharded] Received signal {signum}, terminating {len(procs)} shard workers...", flush=True)
        stop_evt.set()
        for _k, p in procs:
            if p.poll() is None:
                try:
                    p.terminate()
                except Exception:
                    pass

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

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

    def _live_merger():
        interval = float(args.live_merge_sec)
        last_n = len(seed_feuilles)
        while not stop_evt.wait(interval):
            try:
                res = merge_studio_indices(
                    export_dir=exp_p,
                    studio_dir_override=studio_override,
                    num_shards=args.num_shards,
                    batch_size=args.batch_size,
                    stride=args.stride,
                    quadtree_thr=args.quadtree_thr,
                    checkpoint=args.checkpoint,
                    sign_mode=args.sign_mode,
                    combine_mode=args.combine_mode,
                    pixel_spacing_vx=args.pixel_spacing,
                    seed_feuilles=seed_feuilles,
                    sheet_filter=fset,
                    require_complete=False,
                    cleanup_shards=False,
                )
                if res["n_scored"] != last_n:
                    last_n = res["n_scored"]
                    print(
                        f"[studio-sharded] [live-merge] studio_index.json updated: "
                        f"{res['n_scored']}/{res['n_total']} sheets | "
                        f"ink>0.5={res['ink_area_mm2_gt05']/100:.2f} cm^2 | peak_vram={vram_peak[0]} MiB",
                        flush=True,
                    )
            except Exception as e:
                print(f"[studio-sharded] [live-merge] warning (will retry): {e}", flush=True)

    t_mon = threading.Thread(target=_vram_mon, daemon=True)
    t_mon.start()

    t_merge: Optional[threading.Thread] = None
    if float(args.live_merge_sec) > 0.0 and not args.no_final_merge and not is_partial_host:
        t_merge = threading.Thread(target=_live_merger, daemon=True)
        t_merge.start()
        print(f"[studio-sharded] Live atomic merger active every {args.live_merge_sec:.1f}s (shards preserved until final merge)", flush=True)

    t0 = time.perf_counter()
    log_files = []
    try:
        for idx_l, k in enumerate(local_shard_ids):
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
                "--stride", str(args.stride),
                "--quadtree-thr", str(args.quadtree_thr),
                "--sign-mode", args.sign_mode,
                "--combine-mode", args.combine_mode,
                "--pixel-spacing", str(args.pixel_spacing),
                "--max-png-dim", str(args.max_png_dim),
                "--fetch-workers", str(args.fetch_workers),
                "--max-cache-gb", str(args.max_cache_gb),
                "--gpu-cache-chunks", str(args.gpu_cache_chunks),
                "--inductor-cache-dir", args.inductor_cache_dir,
            ]
            if args.studio_dir:
                cmd += ["--studio-dir", str(args.studio_dir)]
            if args.sheet_filter:
                cmd += ["--sheet-filter", str(args.sheet_filter)]
            if args.max_feuilles is not None:
                cmd += ["--max-feuilles", str(args.max_feuilles)]
            if args.use_cudagraph:
                cmd.append("--use-cudagraph")
            if args.no_triton_ct17:
                cmd.append("--no-triton-ct17")
            if args.no_inline_thumbs:
                cmd.append("--no-inline-thumbs")
            if args.no_inline_clarity:
                cmd.append("--no-inline-clarity")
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
            if idx_l + 1 < len(local_shard_ids):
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
        if t_merge is not None:
            t_merge.join(timeout=5)

    wall_s = time.perf_counter() - t0
    bad = [(k, rc) for k, rc in rcs if rc != 0]
    if bad:
        if not is_partial_host:
            try:
                merge_studio_indices(
                    export_dir=exp_p,
                    studio_dir_override=studio_override,
                    num_shards=args.num_shards,
                    batch_size=args.batch_size,
                    stride=args.stride,
                    quadtree_thr=args.quadtree_thr,
                    checkpoint=args.checkpoint,
                    sign_mode=args.sign_mode,
                    combine_mode=args.combine_mode,
                    pixel_spacing_vx=args.pixel_spacing,
                    seed_feuilles=seed_feuilles,
                    sheet_filter=fset,
                    require_complete=False,
                    cleanup_shards=False,
                )
            except Exception:
                pass
        print(f"[studio-sharded] ERROR: shards failed: {bad}", flush=True)
        return 1

    print(
        f"[studio-sharded] Local shards {local_shard_ids} (of {args.num_shards}) finished cleanly in {wall_s/60:.2f}m "
        f"(peak_vram={vram_peak[0]} MiB)",
        flush=True,
    )
    if not args.no_final_merge and not is_partial_host:
        merge_and_finalize(args, wall_s, vram_peak[0], seed_feuilles=seed_feuilles)
    else:
        print(
            f"[studio-sharded] Partial/no-final-merge mode: shard JSONs preserved in {studio_dir} "
            f"(sync shards across hosts and run `--mode merge --num-shards {args.num_shards}`)",
            flush=True,
        )
    return 0


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("orchestrate", "worker", "merge"), default="orchestrate")
    ap.add_argument("--num-shards", type=int, default=3, help="Total global shards across 1x or 2x GH200 (e.g. 6 for dual-GH200)")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--local-shards", default="", help="Comma-separated shard IDs to run on this host (e.g. '0,1,2' on Host A, '3,4,5' on Host B)")
    ap.add_argument("--no-final-merge", action="store_true", help="Skip final merge (for multi-host Dual-GH200 before VPC rsync + --mode merge)")
    ap.add_argument("--run-dir", required=True, help="Run root directory (for shard logs & stage_timings.json)")
    ap.add_argument("--export-dir", default=None, help="Stage 2 export dir (default: <run-dir>/export)")
    ap.add_argument("--studio-dir", default=None, help="Optional override for studio output dir (default: <export-dir>/studio)")
    ap.add_argument("--sheet-filter", default="", help="Optional comma-separated feuille names to score (e.g. locked 30-sheet gate)")
    ap.add_argument("--ct-url", default="", help="L0 CT OME-Zarr URL or local NVMe cache path")
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--fli-repo", default=DEFAULT_FLI_REPO)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--stride", type=int, default=64, help="Tile stride in px (64=lossless Hann96, 88/92=Tukey accelerated)")
    ap.add_argument("--quadtree-thr", type=float, default=0.0, help="Hierarchical 2x2 quadtree directional-wake prob threshold (0=disabled)")
    ap.add_argument("--use-cudagraph", action="store_true", help="Capture CUDA Graph for fixed-batch Studio forward")
    ap.add_argument("--auto-hw", action="store_true", help="Auto-tune batch size, HBM3/RAM caches, workers, and CUDA Graph for GH200 / H100 / portable GPU")
    ap.add_argument("--no-triton-ct17", action="store_true", help="Disable fused Triton upsample+sample_ct17")
    ap.add_argument("--no-inline-thumbs", action="store_true", help="Skip inline subturbo_v2 WebP gallery thumbnail generation")
    ap.add_argument("--no-inline-clarity", action="store_true", help="Skip inline text_clarity_score computation")
    ap.add_argument("--sign-mode", default="both", choices=("both", "auto", "pos", "neg"))
    ap.add_argument("--combine-mode", default="max", choices=("max", "best_sign"))
    ap.add_argument("--pixel-spacing", type=float, default=1.0)
    ap.add_argument("--max-png-dim", type=int, default=2048)
    ap.add_argument("--max-feuilles", type=int, default=None)
    ap.add_argument("--fetch-workers", type=int, default=16)
    ap.add_argument("--max-cache-gb", type=float, default=16.0)
    ap.add_argument("--gpu-cache-chunks", type=int, default=1280)
    ap.add_argument("--stagger-sec", type=float, default=4.0)
    ap.add_argument("--live-merge-sec", type=float, default=30.0, help="Periodic atomic live merge interval in seconds (<=0 disables)")
    ap.add_argument("--inductor-cache-dir", default=DEFAULT_INDUCTOR_CACHE)
    ap.add_argument("--finalize-cmd", default="", help="Optional command executed after final verified merge & stage_timings update")
    args = ap.parse_args(argv)
    if not args.export_dir:
        args.export_dir = str(Path(args.run_dir) / "export")
    if args.mode in ("orchestrate", "worker") and not args.ct_url:
        ap.error("--ct-url is required in orchestrate/worker mode")
    return args


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if args.mode == "worker":
        return run_worker(args)
    if args.mode == "merge":
        merge_and_finalize(args, 0.0, 0)
        return 0
    return run_orchestrator(args)


if __name__ == "__main__":
    raise SystemExit(main())
