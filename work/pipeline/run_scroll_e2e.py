#!/usr/bin/env python3
"""Turnkey Scroll-Agnostic E2E Pipeline Runner (1x GH200 & Dual-GH200).

Executes the complete Vesuvius Surface pipeline end-to-end on ANY CT Zarr volume
with ZERO hardcoded scroll names, volume shapes, Z-ranges, S3 URLs, or umbilicus
coordinates:

  Stage 0   : Auto-detect Zarr geometry & umbilicus (`scroll_config.py`) +
              optional parallel surface mining/packing (`v2_data/mine_scroll_pool.py`)
  Stage 1   : Optional warm-start `SurfaceModel` finetune (1x GPU or 2x VPC DDP)
  Stage 1+1B: Fused Stage 1+1B inference + overlapped streaming fragment extraction
              (1x GPU or 2x GPU 640-vx cube-aligned Z-sharded over 50 Gbps VPC)
  Stage 2   : `stitch_raccords` pass 1 -> `score_seams_embed` -> `stitch_raccords` pass 2
              -> `export_and_render` -> exact-shape `verify_tifxyz`
  Stage 3   : 100% Studio Ink (1x GPU 3-shard or 2x GPU 6-shard over 50 Gbps VPC)
              + `text_clarity_score` + `subturbo_v2` WebP gallery thumbnails
  Stage 4   : Live registration verification in `:8911` & `:8910` (default `Text Clarity ↓`)
  Stage 5   : Lossless `.tar.zst` archive + SHA256SUMS + rehydration README +
              optional `rclone` upload & clean offloading of heavy intermediates

Examples:
  # Single-GH200 fast full-scroll run
  python work/pipeline/run_scroll_e2e.py \
    --scroll <SCROLL_ID> --ct-url <S3_CT_ZARR_URL> \
    --single-gpu --mode fast --base-checkpoint ./runs/surface_model_v2/surface_model_v2_ema.pt

  # Dual-GH200 E2E run over private VPC (with Stage 5 archive)
  python work/pipeline/run_scroll_e2e.py \
    --scroll <SCROLL_ID> --ct-url <S3_CT_ZARR_URL> \
    --hosts <HOST_A_PRIVATE_IP>,<HOST_B_PRIVATE_IP> \
    --mode fast --archive
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_THIS_DIR = Path(__file__).resolve().parent
_CODE_ROOT = _THIS_DIR.parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))
if str(_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT))

import archive_scroll
import hw_profile
import scroll_config


_HELP_CACHE: Dict[str, str] = {}


def _script_help(py: str, script: Path) -> str:
    key = str(script.resolve())
    if key in _HELP_CACHE:
        return _HELP_CACHE[key]
    if not script.is_file():
        _HELP_CACHE[key] = ""
        return ""
    try:
        env = dict(os.environ)
        prev_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{_CODE_ROOT}:{prev_pp}" if prev_pp else str(_CODE_ROOT)
        cmd = (
            [py, "-m", f"{script.parent.name}.{script.stem}", "--help"]
            if (script.parent / "__init__.py").is_file() and script.parent.parent.resolve() == _CODE_ROOT.resolve()
            else [py, str(script), "--help"]
        )
        out = subprocess.check_output(
            cmd,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=15,
            cwd=str(_CODE_ROOT),
            env=env,
        )
    except Exception as e:
        out = getattr(e, "output", "") or ""
    _HELP_CACHE[key] = out
    return out


def _supports_flag(py: str, script: Path, flag: str) -> bool:
    return flag in _script_help(py, script)


def _sample_vram_loop(stop_evt: threading.Event, state: Dict[str, int]) -> None:
    peak = 0
    while not stop_evt.is_set():
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True,
                timeout=5,
            ).strip()
            val = int(out.splitlines()[0].strip())
            if val > peak:
                peak = val
        except Exception:
            pass
        stop_evt.wait(1.0)
    state["peak_vram_mib"] = peak


def split_z_bbox_for_dual_host(
    bbox_zyx: Sequence[int],
    *,
    cube_size: int = 640,
) -> Tuple[List[int], List[int]]:
    """Split `[z0, z1, y0, y1, x0, x1]` cleanly at a `cube_size`-aligned Z boundary for 0% seam loss."""
    z0, z1, y0, y1, x0, x1 = [int(v) for v in bbox_zyx]
    span = z1 - z0
    if span <= cube_size:
        return ([z0, z1, y0, y1, x0, x1], [z1, z1, y0, y1, x0, x1])
    n_cubes = max(2, math.ceil(span / cube_size))
    n_lo = n_cubes // 2
    z_mid = min(z1 - 2, max(z0 + 2, z0 + n_lo * cube_size))
    z_mid = z_mid & ~1
    return (
        [z0, z_mid, y0, y1, x0, x1],
        [z_mid, z1, y0, y1, x0, x1],
    )


def select_bootstrap_draft_slabs(
    bbox_zyx: Sequence[int],
    *,
    slab_z: int = 1280,
    max_slabs: int = 4,
) -> List[List[int]]:
    """Select evenly spaced `slab_z`-thick Z-slabs for the sparse-ATLAS fast draft pass.

    If the scroll's Z-span is `<= max_slabs * slab_z`, returns the full scroll bbox as a single slab.
    """
    z0, z1, y0, y1, x0, x1 = [int(v) for v in bbox_zyx]
    span = max(0, z1 - z0)
    k = max(1, int(max_slabs))
    sz = max(128, int(slab_z))
    if span <= k * sz:
        return [[z0, z1, y0, y1, x0, x1]]
    if k == 1:
        mid = (z0 + max(0, (span - sz) // 2)) & ~1
        return [[mid, min(z1, mid + sz), y0, y1, x0, x1]]
    step = (span - sz) / float(k - 1)
    slabs: List[List[int]] = []
    for i in range(k):
        a = max(z0, min(z1 - sz, int(round(z0 + i * step)) & ~1))
        b = min(z1, a + sz)
        if slabs and a < slabs[-1][1]:
            a = slabs[-1][1]
            b = min(z1, a + sz)
        if b > a:
            slabs.append([a, b, y0, y1, x0, x1])
    return slabs


def _dir_has_npz(d: Optional[Path]) -> bool:
    if d is None or not d.is_dir():
        return False
    return any(p.suffix == ".npz" and not p.name.endswith(".tmp.npz") for p in d.iterdir())


def build_finetune_source_specs(
    datasets_root: Path,
    *,
    pool_dir: Optional[Path],
    bootstrap_dir: Optional[Path] = None,
) -> List[str]:
    """Build balanced `--source-dir` specs combining target ATLAS pool, optional sparse bootstrap, and multi-scroll anchors."""
    has_pool = _dir_has_npz(pool_dir)
    b_strict = (bootstrap_dir / "strict") if bootstrap_dir is not None else None
    b_med = (bootstrap_dir / "medium") if bootstrap_dir is not None else None
    has_b_strict = _dir_has_npz(b_strict)
    has_b_med = _dir_has_npz(b_med)
    has_boot = has_b_strict or has_b_med

    specs: List[str] = []
    if has_pool and has_boot:
        specs.append(f"{pool_dir}:0.20:1.0")
        if has_b_strict and has_b_med:
            specs.append(f"{b_strict}:0.20:1.0")
            specs.append(f"{b_med}:0.10:0.80")
        elif has_b_strict:
            specs.append(f"{b_strict}:0.30:1.0")
        else:
            specs.append(f"{b_med}:0.25:0.80")
        anchors = (
            ("surface_model_windows/train", 0.20, 1.0),
            ("v2_data/atlas_twins_noholdout", 0.20, 1.0),
            ("v2_data/s3_high_ink_bundles", 0.10, 0.95),
        )
    elif has_boot:
        if has_b_strict and has_b_med:
            specs.append(f"{b_strict}:0.30:1.0")
            specs.append(f"{b_med}:0.15:0.80")
        elif has_b_strict:
            specs.append(f"{b_strict}:0.45:1.0")
        else:
            specs.append(f"{b_med}:0.40:0.80")
        anchors = (
            ("surface_model_windows/train", 0.25, 1.0),
            ("v2_data/atlas_twins_noholdout", 0.20, 1.0),
            ("v2_data/s3_high_ink_bundles", 0.10, 0.95),
        )
    elif has_pool:
        specs.append(f"{pool_dir}:0.45:1.0")
        anchors = (
            ("surface_model_windows/train", 0.25, 1.0),
            ("v2_data/atlas_twins_noholdout", 0.20, 1.0),
            ("v2_data/s3_high_ink_bundles", 0.10, 0.95),
        )
    else:
        return []

    for rel_anchor, prob, sw in anchors:
        ap_dir = datasets_root / rel_anchor
        if ap_dir.is_dir():
            specs.append(f"{ap_dir}:{prob}:{sw}")
    return specs


def merge_extract_manifests(manifest_paths: Sequence[Path], out_path: Path) -> Dict[str, Any]:
    """Merge Z-sharded `extract_manifest.json` files from multiple hosts into one canonical manifest."""
    cubes_by_key: Dict[Tuple[int, int, int], Dict[str, Any]] = {}
    base: Dict[str, Any] = {}
    for mp in manifest_paths:
        if not mp.is_file():
            continue
        data = json.loads(mp.read_text(encoding="utf-8"))
        if not base:
            base = dict(data)
        for c in data.get("cubes", []):
            key = (int(c.get("cz", c.get("z0", 0))), int(c.get("cy", c.get("y0", 0))), int(c.get("cx", c.get("x0", 0))))
            cubes_by_key[key] = c

    merged_cubes = [cubes_by_key[k] for k in sorted(cubes_by_key.keys())]
    n_tot = len(merged_cubes)
    n_nonempty = sum(1 for c in merged_cubes if int(c.get("n_fragments", 0)) > 0)
    n_frags = sum(int(c.get("n_fragments", 0)) for c in merged_cubes)
    base["cubes"] = merged_cubes
    summ = dict(base.get("summary", {}))
    summ.update(
        {
            "n_cubes_total": n_tot,
            "n_cubes_completed": n_tot,
            "n_cubes_nonempty": n_nonempty,
            "n_fragments_total": n_frags,
        }
    )
    base["summary"] = summ
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(base, indent=2), encoding="utf-8")
    os.replace(tmp, out_path)
    return base


def merge_studio_indices(index_paths: Sequence[Path], out_path: Path) -> Dict[str, Any]:
    """Merge multi-shard / multi-host `studio_index.json` files atomically."""
    merged: Dict[str, Any] = {"schema_version": 1, "feuilles": {}}
    for ip in index_paths:
        if not ip.is_file():
            continue
        data = json.loads(ip.read_text(encoding="utf-8"))
        for k, v in data.items():
            if k != "feuilles":
                merged[k] = v
        merged["feuilles"].update(data.get("feuilles", {}))
    merged["n_scored"] = len(merged["feuilles"])
    merged["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    os.replace(tmp, out_path)
    return merged


def _run_cmd_logged(
    root: Path,
    timings_path: Path,
    timings: Dict[str, Any],
    name: str,
    cmd: List[str],
    env_extra: Dict[str, str],
    *,
    use_gpu: bool,
    allow_fail: bool = False,
) -> int:
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    print(f"\n==================== [{name}] START {ts} ====================", flush=True)
    print("CMD:", " ".join(shlex.quote(c) for c in cmd), flush=True)
    env = os.environ.copy()
    env.update(env_extra)
    prev_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{_CODE_ROOT}:{prev_pp}" if prev_pp else str(_CODE_ROOT)
    env["PYTHONUNBUFFERED"] = "1"
    log_path = root / f"{name}.log"

    stop_evt = threading.Event()
    vram_state: Dict[str, int] = {"peak_vram_mib": 0}
    t_mon = None
    if use_gpu:
        t_mon = threading.Thread(target=_sample_vram_loop, args=(stop_evt, vram_state), daemon=True)
        t_mon.start()

    t0 = time.perf_counter()
    with open(log_path, "w", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, text=True, bufsize=1
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lf.write(line)
        rc = proc.wait()
    dt = time.perf_counter() - t0
    if t_mon is not None:
        stop_evt.set()
        t_mon.join(timeout=3)

    pv = vram_state.get("peak_vram_mib", 0) if use_gpu else 0
    timings[name] = {
        "wall_sec": round(dt, 3),
        "wall_min": round(dt / 60.0, 3),
        "returncode": rc,
        "peak_vram_mib": pv,
        "log": str(log_path),
    }
    timings_path.write_text(json.dumps(timings, indent=2), encoding="utf-8")
    print(
        f"==================== [{name}] END rc={rc} wall={dt:.2f}s ({dt/60:.2f}m) peak_vram={pv} MiB ====================",
        flush=True,
    )
    if rc != 0 and not allow_fail:
        raise RuntimeError(f"Stage {name} failed with rc={rc} (see {log_path})")
    return rc


def _ensure_stream_runner_script(root: Path, code_root: Path) -> Path:
    """Write a scroll-agnostic `run_stream_extract.py` wrapper invoking `perf_r2.slab_streamer`."""
    script_p = root / "run_stream_extract.py"
    script_p.write_text(
        "#!/usr/bin/env python3\n"
        "import argparse, sys\n"
        f"sys.path.insert(0, {str(code_root)!r})\n"
        "from perf_r2.slab_streamer import SlabExtractStreamer\n"
        "def main():\n"
        "    ap = argparse.ArgumentParser()\n"
        "    ap.add_argument('--pred', required=True)\n"
        "    ap.add_argument('--embed-affinity', required=True)\n"
        "    ap.add_argument('--out', required=True)\n"
        "    ap.add_argument('--jobs', type=int, default=28)\n"
        "    ap.add_argument('--max-cpu-threads', type=int, default=28)\n"
        "    ap.add_argument('--poll-sec', type=float, default=5.0)\n"
        "    ap.add_argument('--band-thr', type=float, default=0.50)\n"
        "    ap.add_argument('--band-thr-low', type=float, default=0.35)\n"
        "    ap.add_argument('--min-voxels', type=int, default=600)\n"
        "    ap.add_argument('--aff-min-cc', type=float, default=0.55)\n"
        "    ap.add_argument('--aff-min-sp', type=float, default=0.65)\n"
        "    ap.add_argument('--aff-boost', type=float, default=2.0)\n"
        "    ap.add_argument('--micro-crack-bridge', action='store_true')\n"
        "    a = ap.parse_args()\n"
        "    s = SlabExtractStreamer(\n"
        "        pred_zarr=a.pred, embed_aff_zarr=a.embed_affinity, out_dir=a.out,\n"
        "        jobs=a.jobs, max_cpu_threads=a.max_cpu_threads, poll_sec=a.poll_sec,\n"
        "        band_thr=a.band_thr, band_thr_low=a.band_thr_low, min_voxels=a.min_voxels,\n"
        "        aff_min_cc=a.aff_min_cc, aff_min_sp=a.aff_min_sp, aff_boost=a.aff_boost,\n"
        "        micro_crack_bridge=a.micro_crack_bridge,\n"
        "    )\n"
        "    s.run()\n"
        "if __name__ == '__main__':\n"
        "    main()\n",
        encoding="utf-8",
    )
    return script_p


def _build_stage1_infer_cmd(
    py: str,
    code_root: Path,
    cfg: Dict[str, Any],
    bbox_zyx: Sequence[int],
    run_dir: Path,
    checkpoint: str,
    args: argparse.Namespace,
    prof: hw_profile.MachineProfile,
    *,
    use_integrated_stream: bool = False,
    z_shard_id: int = 0,
    z_num_shards: int = 1,
) -> List[str]:
    infer_script = code_root / "stage1_infer" / "infer_fused.py"
    cmd = [
        py,
        str(infer_script),
        "--scan-url", str(cfg["ct_url"]),
        "--scroll", str(cfg["scroll"]),
        "--voxel-um", str(cfg["voxel_um"]),
        "--bbox", *[str(int(v)) for v in bbox_zyx],
        "--surface-model-checkpoint", str(checkpoint),
        "--slab-z", str(args.slab_z),
        "--block-yx", str(args.block_yx),
        "--batch-size", str(args.infer_batch_size),
        "--stride", str(args.infer_stride),
        "--normal-min-band", "15",
        "--band-gate", "10",
        "--clevel", "1",
        "--write-workers", "8",
        "--workers", str(args.fetch_workers),
        "--channels-last-3d",
        "--compile",
        "--compile-mode", args.compile_mode,
        "--face-embed-cache", str(run_dir / "face_embed_cache"),
        "--face-cache-half-width", str(args.face_cache_half_width),
        "--face-cache-band-thr", str(args.face_cache_band_thr),
        "--tta", args.tta,
        "--tta-z-min", str(args.tta_z_min),
        "--stats-json", str(run_dir / "fused_timing.json"),
        "--resume",
    ]
    if use_integrated_stream:
        cmd += [
            "--stream-extract-out", str(run_dir / "extract"),
            "--extract-jobs", str(args.stream_jobs),
            "--extract-max-cpu-threads", str(args.stream_max_cpu_threads),
        ]
        if args.micro_crack_bridge and _supports_flag(py, infer_script, "--extract-micro-crack-bridge"):
            cmd.append("--extract-micro-crack-bridge")
        if args.keep_stage1_zarr:
            cmd += [
                "--keep-stage1-zarr",
                "--output", str(run_dir / "stage1.zarr"),
                "--embed-output", str(run_dir / "embed_aff.zarr"),
            ]
    else:
        cmd += [
            "--output", str(run_dir / "stage1.zarr"),
            "--embed-output", str(run_dir / "embed_aff.zarr"),
        ]
    if z_num_shards > 1 and _supports_flag(py, infer_script, "--z-num-shards"):
        cmd += ["--z-shard-id", str(z_shard_id), "--z-num-shards", str(z_num_shards)]
    if not prof.use_hopper_sm90 and _supports_flag(py, infer_script, "--no-hopper-fast"):
        cmd.append("--no-hopper-fast")
    if args.fp8 and prof.use_fp8_capable:
        if _supports_flag(py, infer_script, "--fp8-decoder"):
            cmd.append("--fp8-decoder")
        elif _supports_flag(py, infer_script, "--fp8"):
            cmd.append("--fp8")
    return cmd


def _cleanup_dead_shm_streams() -> None:
    """Remove stale `/dev/shm/stage1_stream_<pid>` dirs whose owning PID is no longer alive."""
    shm = Path("/dev/shm")
    if not shm.is_dir():
        return
    for d in shm.glob("stage1_stream_*"):
        if not d.is_dir():
            continue
        suffix = d.name.rsplit("_", 1)[-1]
        if not suffix.isdigit():
            continue
        pid = int(suffix)
        try:
            os.kill(pid, 0)
            continue  # still alive
        except ProcessLookupError:
            pass
        except PermissionError:
            continue  # owned by another user / alive
        shutil.rmtree(d, ignore_errors=True)


def _run_local_stage1_and_extract(
    py: str,
    code_root: Path,
    root: Path,
    timings_path: Path,
    timings: Dict[str, Any],
    cfg: Dict[str, Any],
    bbox_zyx: Sequence[int],
    checkpoint: str,
    args: argparse.Namespace,
    prof: hw_profile.MachineProfile,
    gpu_env: Dict[str, str],
    cpu_env: Dict[str, str],
    *,
    z_shard_id: int = 0,
    z_num_shards: int = 1,
) -> None:
    _cleanup_dead_shm_streams()
    infer_script = code_root / "stage1_infer" / "infer_fused.py"
    use_integrated = _supports_flag(py, infer_script, "--stream-extract-out") and (
        prof.use_shm_streaming or args.keep_stage1_zarr
    )
    if use_integrated:
        infer_cmd = _build_stage1_infer_cmd(
            py, code_root, cfg, bbox_zyx, root, checkpoint, args, prof,
            use_integrated_stream=True, z_shard_id=z_shard_id, z_num_shards=z_num_shards,
        )
        _run_cmd_logged(root, timings_path, timings, "stage1_plus_1b_fused", infer_cmd, gpu_env, use_gpu=True)
        aff_dir = root / "embed_aff.zarr"
        if aff_dir.exists() and not args.keep_embed_aff:
            shutil.rmtree(aff_dir)
        return

    stream_script = _ensure_stream_runner_script(root, code_root)
    infer_cmd = _build_stage1_infer_cmd(
        py, code_root, cfg, bbox_zyx, root, checkpoint, args, prof,
        use_integrated_stream=False, z_shard_id=z_shard_id, z_num_shards=z_num_shards,
    )
    stream_cmd = [
        py,
        str(stream_script),
        "--pred", str(root / "stage1.zarr"),
        "--embed-affinity", str(root / "embed_aff.zarr"),
        "--out", str(root / "extract"),
        "--jobs", str(args.stream_jobs),
        "--max-cpu-threads", str(args.stream_max_cpu_threads),
        "--poll-sec", "3.0",
        "--band-thr", str(args.band_thr),
        "--band-thr-low", str(args.band_thr_low),
        "--min-voxels", str(args.min_voxels),
        "--aff-min-cc", str(args.aff_min_cc),
        "--aff-min-sp", str(args.aff_min_sp),
        "--aff-boost", str(args.aff_boost),
    ]
    if args.micro_crack_bridge:
        stream_cmd.append("--micro-crack-bridge")

    env_gpu = {**os.environ, **gpu_env, "PYTHONUNBUFFERED": "1"}
    env_cpu = {**os.environ, **cpu_env, "PYTHONUNBUFFERED": "1"}

    stop_evt = threading.Event()
    vram_state: Dict[str, int] = {"peak_vram_mib": 0}
    t_mon = threading.Thread(target=_sample_vram_loop, args=(stop_evt, vram_state), daemon=True)
    t_mon.start()

    t0 = time.perf_counter()
    s1_log = root / "stage1_plus_1b_fused.log"
    st_log = root / "extract_fragments_stream.log"

    def _pump(proc: subprocess.Popen, log_p: Path, echo: bool) -> None:
        with open(log_p, "w", encoding="utf-8") as lf:
            assert proc.stdout is not None
            for line in proc.stdout:
                lf.write(line)
                lf.flush()
                if echo:
                    sys.stdout.write(line)
                    sys.stdout.flush()

    p_gpu = subprocess.Popen(infer_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env_gpu, text=True, bufsize=1)
    p_cpu = subprocess.Popen(stream_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env_cpu, text=True, bufsize=1)
    t_g = threading.Thread(target=_pump, args=(p_gpu, s1_log, True), daemon=True)
    t_c = threading.Thread(target=_pump, args=(p_cpu, st_log, False), daemon=True)
    t_g.start()
    t_c.start()

    rc_gpu = p_gpu.wait()
    t_gpu_done = time.perf_counter() - t0
    stop_evt.set()
    t_mon.join(timeout=3)
    t_g.join(timeout=5)
    if rc_gpu != 0:
        p_cpu.terminate()
        raise RuntimeError(f"stage1_plus_1b_fused failed rc={rc_gpu} (see {s1_log})")

    rc_cpu = p_cpu.wait()
    t_all_done = time.perf_counter() - t0
    t_c.join(timeout=5)
    tail_s = max(0.0, t_all_done - t_gpu_done)
    if rc_cpu != 0:
        raise RuntimeError(f"extract_fragments_stream failed rc={rc_cpu} (see {st_log})")

    timings["stage1_plus_1b_fused"] = {
        "wall_sec": round(t_gpu_done, 3),
        "wall_min": round(t_gpu_done / 60.0, 3),
        "returncode": rc_gpu,
        "peak_vram_mib": vram_state.get("peak_vram_mib", 0),
        "log": str(s1_log),
    }
    timings["extract_fragments_stream_tail"] = {
        "wall_sec": round(tail_s, 3),
        "wall_min": round(tail_s / 60.0, 3),
        "total_overlap_sec": round(t_all_done, 3),
        "returncode": rc_cpu,
        "peak_vram_mib": 0,
        "log": str(st_log),
    }
    timings_path.write_text(json.dumps(timings, indent=2), encoding="utf-8")

    # Verify 100% cube extraction before reclaiming disposable embed_aff.zarr
    em = json.loads((root / "extract" / "extract_manifest.json").read_text(encoding="utf-8"))
    n_tot = int(em["summary"]["n_cubes_total"])
    n_done = int(em["summary"].get("n_cubes_completed", len(em.get("cubes", []))))
    if n_done != n_tot or n_tot <= 0:
        raise RuntimeError(f"Extract incomplete: {n_done}/{n_tot}")
    aff_dir = root / "embed_aff.zarr"
    if aff_dir.exists() and not args.keep_embed_aff:
        shutil.rmtree(aff_dir)


def _run_dual_host_stage1_and_extract(
    py: str,
    code_root: Path,
    root: Path,
    timings_path: Path,
    timings: Dict[str, Any],
    cfg: Dict[str, Any],
    bbox_zyx: Sequence[int],
    checkpoint: str,
    peer_host: str,
    args: argparse.Namespace,
    prof: hw_profile.MachineProfile,
    gpu_env: Dict[str, str],
    cpu_env: Dict[str, str],
) -> None:
    """Run cost-balanced Dual-GH200 Z-sharded Stage 1+1B on Host A (shard 0) & `peer_host` (shard 1), then merge over VPC."""
    infer_script = code_root / "stage1_infer" / "infer_fused.py"
    merge_script = code_root / "stage1_infer" / "merge_stage1_shards.py"
    use_native_z_shards = _supports_flag(py, infer_script, "--z-num-shards") and merge_script.is_file()

    bbox_a, bbox_b = split_z_bbox_for_dual_host(bbox_zyx, cube_size=640)
    if not use_native_z_shards and bbox_b[0] >= bbox_b[1]:
        _run_local_stage1_and_extract(
            py, code_root, root, timings_path, timings, cfg, bbox_zyx, checkpoint, args, prof, gpu_env, cpu_env
        )
        return

    print(
        f"[dual-gh200] Stage 1+1B Z-sharding ({'cost-balanced --z-num-shards 2' if use_native_z_shards else f'midpoint {bbox_a[0]}:{bbox_a[1]} | {bbox_b[0]}:{bbox_b[1]}'}) on local + {peer_host}",
        flush=True,
    )
    remote_shard_dir = Path(str(root) + "_peer_z1")
    local_shard_dir = root / "_local_z0"
    local_shard_dir.mkdir(parents=True, exist_ok=True)

    # Sync checkpoint if needed over 50 Gbps VPC
    ckpt_p = Path(checkpoint).resolve()
    subprocess.check_call(["ssh", "-o", "BatchMode=yes", peer_host, f"mkdir -p {shlex.quote(str(ckpt_p.parent))} {shlex.quote(str(remote_shard_dir))}"])
    subprocess.check_call(["rsync", "-az", str(ckpt_p), f"{peer_host}:{ckpt_p}"])

    # Launch peer shard via recursive single-stage invocation on peer_host
    peer_bbox = list(bbox_zyx) if use_native_z_shards else bbox_b
    peer_cmd = [
        py,
        str(Path(__file__).resolve()),
        "--scroll", str(cfg["scroll"]),
        "--ct-url", str(cfg["ct_url"]),
        "--voxel-um", str(cfg["voxel_um"]),
        "--run-dir", str(remote_shard_dir),
        "--run-id", f"{args.run_id}_z1",
        "--bbox", *[str(v) for v in peer_bbox],
        "--base-checkpoint", str(ckpt_p),
        "--single-gpu",
        "--skip-finetune",
        "--only-stage1",
        "--infer-batch-size", str(args.infer_batch_size),
        "--compile-mode", args.compile_mode,
        "--tta", args.tta,
        "--tta-z-min", str(args.tta_z_min),
        "--face-cache-half-width", str(args.face_cache_half_width),
        "--face-cache-band-thr", str(args.face_cache_band_thr),
        "--stream-jobs", str(args.stream_jobs),
        "--stream-max-cpu-threads", str(args.stream_max_cpu_threads),
    ]
    if use_native_z_shards:
        peer_cmd += ["--z-shard-id", "1", "--z-num-shards", "2"]
    if args.micro_crack_bridge:
        peer_cmd.append("--micro-crack-bridge")
    if args.keep_stage1_zarr:
        peer_cmd.append("--keep-stage1-zarr")
    if args.fp8:
        peer_cmd.append("--fp8")
    else:
        peer_cmd.append("--no-fp8")

    peer_log = root / "stage1_peer_z1.log"
    t0 = time.perf_counter()
    with open(peer_log, "w", encoding="utf-8") as plf:
        p_peer = subprocess.Popen(
            ["ssh", "-o", "BatchMode=yes", peer_host, " ".join(shlex.quote(c) for c in peer_cmd)],
            stdout=plf,
            stderr=subprocess.STDOUT,
        )
        # Run local shard 0 concurrently
        _run_local_stage1_and_extract(
            py, code_root, local_shard_dir, local_shard_dir / "stage_timings.json", {},
            cfg, list(bbox_zyx) if use_native_z_shards else bbox_a, str(ckpt_p), args, prof, gpu_env, cpu_env,
            z_shard_id=0, z_num_shards=2 if use_native_z_shards else 1,
        )
        rc_peer = p_peer.wait()
    if rc_peer != 0:
        raise RuntimeError(f"Peer Stage 1+1B failed on {peer_host} rc={rc_peer} (see {peer_log})")

    # Sync peer compact extract/ and face_embed_cache/ over 50 Gbps VPC & merge seamlessly
    t_sync0 = time.perf_counter()
    peer_local_stage = root / "_peer_z1"
    peer_local_stage.mkdir(parents=True, exist_ok=True)
    subprocess.check_call(["rsync", "-a", f"{peer_host}:{remote_shard_dir}/extract/", f"{peer_local_stage}/extract/"])
    subprocess.check_call(["rsync", "-a", f"{peer_host}:{remote_shard_dir}/face_embed_cache/", f"{peer_local_stage}/face_embed_cache/"])

    if use_native_z_shards:
        subprocess.check_call(
            [
                py, str(merge_script),
                "--extract-shards", str(local_shard_dir / "extract"), str(peer_local_stage / "extract"),
                "--extract-out", str(root / "extract"),
                "--face-cache-shards", str(local_shard_dir / "face_embed_cache"), str(peer_local_stage / "face_embed_cache"),
                "--face-cache-out", str(root / "face_embed_cache"),
                "--full-bbox", *[str(int(v)) for v in bbox_zyx],
            ]
        )
    else:
        (root / "extract").mkdir(parents=True, exist_ok=True)
        (root / "face_embed_cache").mkdir(parents=True, exist_ok=True)
        subprocess.check_call(["rsync", "-a", f"{local_shard_dir}/extract/", f"{root}/extract/"])
        subprocess.check_call(["rsync", "-a", f"{local_shard_dir}/face_embed_cache/", f"{root}/face_embed_cache/"])
        subprocess.check_call(
            ["rsync", "-a", "--exclude", "extract_manifest.json", f"{peer_local_stage}/extract/", f"{root}/extract/"]
        )
        subprocess.check_call(["rsync", "-a", f"{peer_local_stage}/face_embed_cache/", f"{root}/face_embed_cache/"])
        merge_extract_manifests(
            [local_shard_dir / "extract" / "extract_manifest.json", peer_local_stage / "extract" / "extract_manifest.json"],
            root / "extract" / "extract_manifest.json",
        )
    dt_tot = time.perf_counter() - t0
    dt_sync = time.perf_counter() - t_sync0
    timings["stage1_plus_1b_dual_gh200"] = {
        "wall_sec": round(dt_tot, 3),
        "wall_min": round(dt_tot / 60.0, 3),
        "vpc_merge_sec": round(dt_sync, 2),
        "returncode": 0,
        "peer_host": peer_host,
        "z_sharding_mode": "cost_balanced_native" if use_native_z_shards else "midpoint_bbox",
    }
    timings_path.write_text(json.dumps(timings, indent=2), encoding="utf-8")


def _run_studio_ink_stage(
    py: str,
    code_root: Path,
    root: Path,
    timings_path: Path,
    timings: Dict[str, Any],
    cfg: Dict[str, Any],
    peer_host: Optional[str],
    args: argparse.Namespace,
    prof: hw_profile.MachineProfile,
    gpu_env: Dict[str, str],
) -> None:
    """Run 100% Studio Ink (1x GPU or Dual-GH200 6-shard via `run_fast_studio_sharded.py`) + Clarity + WebP Thumbs."""
    sharded_script = code_root / "fast_refit" / "run_fast_studio_sharded.py"
    fast_studio = code_root / "fast_refit" / "fast_studio.py"
    umb = cfg["geometry"]["umbilicus_xy"]
    export_dir = root / "export"
    n_local = max(1, int(args.studio_shards_per_gpu))

    use_native_sharded = sharded_script.is_file() and _supports_flag(py, sharded_script, "--local-shards")

    t0 = time.perf_counter()
    if use_native_sharded:
        def _sharded_cmd(target_run: Path, target_export: Path, num_shards: int, local_shards: str, *, mode: str = "orchestrate", no_final_merge: bool = False) -> List[str]:
            cmd = [
                py, str(sharded_script),
                "--mode", mode,
                "--num-shards", str(num_shards),
                "--run-dir", str(target_run),
                "--export-dir", str(target_export),
                "--ct-url", str(cfg["ct_url"]),
                "--checkpoint", str(args.studio_checkpoint),
                "--fli-repo", str(args.fli_repo),
                "--sign-mode", args.sign_mode,
                "--inductor-cache-dir", str(args.inductor_cache),
            ]
            if mode != "merge":
                if _supports_flag(py, sharded_script, "--auto-hw"):
                    cmd.append("--auto-hw")
                else:
                    cmd += ["--batch-size", str(args.studio_batch_size), "--fetch-workers", str(args.studio_fetch_workers)]
                if args.studio_stride != 64 and _supports_flag(py, sharded_script, "--stride"):
                    cmd += ["--stride", str(args.studio_stride)]
                if args.studio_quadtree_thr > 0.0 and _supports_flag(py, sharded_script, "--quadtree-thr"):
                    cmd += ["--quadtree-thr", str(args.studio_quadtree_thr)]
                if local_shards:
                    cmd += ["--local-shards", local_shards]
                if no_final_merge:
                    cmd.append("--no-final-merge")
            return cmd

        if peer_host:
            total_shards = n_local * 2
            local_ids = ",".join(str(i) for i in range(n_local))
            peer_ids = ",".join(str(i) for i in range(n_local, total_shards))
            peer_run = Path(str(root) + "_peer_studio")
            peer_export = peer_run / "export"

            subprocess.check_call(["ssh", "-o", "BatchMode=yes", peer_host, f"mkdir -p {shlex.quote(str(peer_export))}"])
            subprocess.check_call(["rsync", "-a", f"{export_dir}/tifxyz/", f"{peer_host}:{peer_export}/tifxyz/"])
            subprocess.check_call(["rsync", "-a", f"{export_dir}/export_manifest.json", f"{peer_host}:{peer_export}/export_manifest.json"])

            cmd_a = _sharded_cmd(root, export_dir, total_shards, local_ids, no_final_merge=True)
            cmd_b = _sharded_cmd(peer_run, peer_export, total_shards, peer_ids, no_final_merge=True)
            env_gpu = {**os.environ, **gpu_env, "PYTHONUNBUFFERED": "1"}
            with open(root / "studio_host_a.log", "w", encoding="utf-8") as la, open(root / "studio_host_b.log", "w", encoding="utf-8") as lb:
                p_a = subprocess.Popen(cmd_a, stdout=la, stderr=subprocess.STDOUT, env=env_gpu)
                p_b = subprocess.Popen(
                    ["ssh", "-o", "BatchMode=yes", peer_host, " ".join(shlex.quote(c) for c in cmd_b)],
                    stdout=lb, stderr=subprocess.STDOUT,
                )
                rc_a = p_a.wait()
                rc_b = p_b.wait()
            if rc_a != 0 or rc_b != 0:
                raise RuntimeError(f"Dual-GH200 Studio Ink failed (local rc={rc_a}, peer rc={rc_b})")

            # Sync peer studio assets + shard index files over 50 Gbps VPC & run native merge
            subprocess.check_call(["rsync", "-a", f"{peer_host}:{peer_export}/studio/", f"{export_dir}/studio/"])
            merge_cmd = _sharded_cmd(root, export_dir, total_shards, "", mode="merge")
            subprocess.check_call(merge_cmd, env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
            dt = time.perf_counter() - t0
            timings["studio_infer"] = {
                "wall_sec": round(dt, 3),
                "wall_min": round(dt / 60.0, 3),
                "returncode": 0,
                "mode": f"dual_gh200_{total_shards}shard_native",
            }
            timings_path.write_text(json.dumps(timings, indent=2), encoding="utf-8")
        else:
            cmd_1x = _sharded_cmd(root, export_dir, n_local, "")
            _run_cmd_logged(root, timings_path, timings, "studio_infer", cmd_1x, gpu_env, use_gpu=True)
    else:
        # Legacy single-process fast_studio.py fallback
        cmd = [
            py, str(fast_studio),
            "--export-dir", str(export_dir),
            "--ct-url", str(cfg["ct_url"]),
            "--checkpoint", str(args.studio_checkpoint),
            "--fli-repo", str(args.fli_repo),
            "--batch-size", str(args.studio_batch_size),
            "--max-feuilles", "999999",
            "--min-area-mm2", "0.0",
            "--sign-mode", args.sign_mode,
            "--fetch-workers", str(args.studio_fetch_workers),
            "--inductor-cache-dir", str(args.inductor_cache),
        ]
        if _supports_flag(py, fast_studio, "--umbilicus"):
            cmd += ["--umbilicus", f"{umb[0]},{umb[1]}"]
        _run_cmd_logged(root, timings_path, timings, "studio_infer", cmd, gpu_env, use_gpu=True)

    # Fallback: backfill Text Clarity ONLY if not already populated inline
    clarity_script = code_root / "fast_refit" / "text_clarity.py"
    si_p = export_dir / "studio" / "studio_index.json"
    si_feuilles: Dict[str, Any] = {}
    if si_p.is_file():
        si_feuilles = json.loads(si_p.read_text(encoding="utf-8")).get("feuilles", {})
    if clarity_script.is_file() and (not si_feuilles or not all("text_clarity_score" in v for v in si_feuilles.values())):
        _run_cmd_logged(
            root, timings_path, timings, "text_clarity_backfill",
            [py, str(clarity_script), "--export-dir", str(export_dir), "--workers", str(args.export_jobs)],
            {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
            use_gpu=False,
        )

    # Fallback: pre-bake subturbo_v2 WebP thumbnails ONLY if any sheet lacks an inline thumb
    prebake_script = code_root / "dashboard" / "prebake_gallery_thumbs.py"
    thumbs_dir = export_dir / "studio" / "thumbs"
    thumbs_ready = bool(
        si_feuilles
        and (thumbs_dir / ".thumb_version").is_file()
        and all((thumbs_dir / f"{fid}_overlay.webp").is_file() for fid in si_feuilles)
    )
    if prebake_script.is_file() and not thumbs_ready:
        _run_cmd_logged(
            root, timings_path, timings, "prebake_gallery_thumbs",
            [py, str(prebake_script), "--export-dir", str(export_dir), "--workers", str(args.export_jobs)],
            {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
            use_gpu=False,
        )


def _register_in_dashboards(root: Path, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Ensure manifest metadata is complete and probe live `:8911` & `:8910` auto-discovery."""
    export_dir = root / "export"
    mf_p = export_dir / "export_manifest.json"
    if mf_p.is_file():
        mf = json.loads(mf_p.read_text(encoding="utf-8"))
        changed = False
        if not mf.get("scroll"):
            mf["scroll"] = cfg["scroll"]
            changed = True
        if not mf.get("voxel_um"):
            mf["voxel_um"] = cfg["voxel_um"]
            changed = True
        if changed:
            tmp = mf_p.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(mf, indent=2), encoding="utf-8")
            os.replace(tmp, mf_p)

    status: Dict[str, Any] = {"run_dir": str(root), "scroll": cfg["scroll"]}
    for svc, port in (("fast_gallery_8911", 8911), ("dashboard_8910", 8910)):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/tracks", timeout=3) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                tracks = data.get("tracks", data) if isinstance(data, dict) else data
                ids = [t.get("id") for t in tracks if isinstance(t, dict)]
                status[svc] = {"reachable": True, "registered": root.name in ids, "n_tracks": len(ids)}
        except Exception:
            status[svc] = {"reachable": False, "registered": False}
    return status


def build_summary(root: Path, cfg: Dict[str, Any], timings: Dict[str, Any], args: argparse.Namespace) -> Path:
    import numpy as np

    ext_p = root / "extract" / "extract_manifest.json"
    st_p = root / "stitch" / "feuilles_manifest.json"
    ext_m = json.loads(ext_p.read_text(encoding="utf-8")) if ext_p.exists() else {}
    st_m = json.loads(st_p.read_text(encoding="utf-8")) if st_p.exists() else {}
    exp_m = json.loads((root / "export" / "export_manifest.json").read_text(encoding="utf-8"))
    vf = json.loads((root / "export" / "verify_tifxyz.json").read_text(encoding="utf-8"))
    si = json.loads((root / "export" / "studio" / "studio_index.json").read_text(encoding="utf-8"))

    fs = exp_m.get("feuilles", [])
    sf_dict = si.get("feuilles", {})
    vf_res = vf.get("results", [])
    vf_ok = sum(1 for r in vf_res if r.get("ok"))
    ink05_tot = sum(float(v.get("ink_area_mm2_gt05") or 0.0) for v in sf_dict.values())
    ink03_tot = sum(float(v.get("ink_area_mm2_gt03") or 0.0) for v in sf_dict.values())
    mesh_cm2 = sum(float(f.get("mesh_area_mm2") or f.get("area_mm2") or 0.0) for f in fs) / 100.0
    ratios = [
        float(f.get("mesh_area_mm2") or f.get("area_mm2") or 0.0) / max(float(f.get("area_mm2") or 1e-6), 1e-6)
        for f in fs
    ]
    clarity_scores = [
        (name, float(v["text_clarity_score"]))
        for name, v in sf_dict.items()
        if isinstance(v.get("text_clarity_score"), (int, float))
    ]
    clarity_scores.sort(key=lambda kv: -kv[1])
    total_wall_sec = sum(float(v.get("wall_sec", 0.0)) for v in timings.values() if isinstance(v, dict))

    summary = {
        "run_id": args.run_id,
        "scroll": cfg["scroll"],
        "volume_id": cfg["volume_id"],
        "ct_url": cfg["ct_url"],
        "vol_shape_zyx": cfg["vol_shape_zyx"],
        "voxel_um": cfg["voxel_um"],
        "bbox_zyx": cfg["geometry"]["inference_bbox_zyx"],
        "umbilicus_xy": cfg["geometry"]["umbilicus_xy"],
        "timings": timings,
        "total_wall_sec": round(total_wall_sec, 2),
        "total_wall_min": round(total_wall_sec / 60.0, 2),
        "total_wall_hr": round(total_wall_sec / 3600.0, 3),
        "quality_metrics": {
            "n_cubes_total": ext_m["summary"]["n_cubes_total"],
            "n_fragments_extracted": ext_m["summary"]["n_fragments_total"],
            "n_feuilles_stitched": st_m["summary"]["n_feuilles"],
            "n_feuilles_exported": len(fs),
            "exported_mesh_cm2": round(mesh_cm2, 2),
            "top100_purity_median": round(float(np.median(ratios[:100])), 4) if ratios else 0.0,
            "verify_tifxyz_ok": vf_ok,
            "verify_tifxyz_checked": len(vf_res),
            "verify_tifxyz_pass_pct": round(100.0 * vf_ok / max(len(vf_res), 1), 2),
            "studio_scored": len(sf_dict),
            "studio_coverage_pct": round(100.0 * len(sf_dict) / max(len(fs), 1), 2),
            "ink_area_cm2_gt05": round(ink05_tot / 100.0, 2),
            "ink_area_cm2_gt03": round(ink03_tot / 100.0, 2),
            "n_clarity_scored": len(clarity_scores),
            "top10_by_text_clarity": [{"name": k, "text_clarity_score": round(v, 2)} for k, v in clarity_scores[:10]],
        },
    }
    out_p = root / f"{args.run_id}_summary.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[e2e] Wrote summary -> {out_p} (wall={summary['total_wall_min']:.2f}m)", flush=True)
    return out_p


def _run_sparse_bootstrap_pipeline(
    py: str,
    code_root: Path,
    root: Path,
    timings_path: Path,
    timings: Dict[str, Any],
    cfg: Dict[str, Any],
    draft_slabs: Sequence[Sequence[int]],
    bootstrap_out_dir: Path,
    args: argparse.Namespace,
    prof: hw_profile.MachineProfile,
    gpu_env: Dict[str, str],
    cpu_env: Dict[str, str],
    should_run,
) -> None:
    """Run fast base-checkpoint draft pass over `draft_slabs` + Qual-filtered bootstrap harvester."""
    draft_root = root / "bootstrap_draft"
    draft_export_dir = draft_root / "export"
    stitch_script = code_root / "stage2_stitch" / "stitch_raccords.py"
    export_script = code_root / "stage2_stitch" / "export_and_render.py"
    harvest_script = code_root / "v2_bootstrap" / "harvest_scroll_bootstrap.py"
    vol_shape_zyx = tuple(int(v) for v in cfg["vol_shape_zyx"])

    if should_run("stage0_bootstrap_draft"):
        draft_root.mkdir(parents=True, exist_ok=True)
        merged_feuilles: List[Dict[str, Any]] = []
        merged_verify_results: List[Dict[str, Any]] = []
        t_draft0 = time.perf_counter()

        for s_idx, slab_bbox in enumerate(draft_slabs):
            slab_dir = draft_root if len(draft_slabs) == 1 else (draft_root / f"slab_{s_idx:02d}")
            slab_dir.mkdir(parents=True, exist_ok=True)
            slab_timings_p = slab_dir / "stage_timings.json"
            slab_timings: Dict[str, Any] = (
                json.loads(slab_timings_p.read_text(encoding="utf-8"))
                if slab_timings_p.is_file()
                else {}
            )

            # 1) Fast Stage 1+1B fused streaming with base checkpoint
            if not (slab_dir / "extract" / "extract_manifest.json").is_file():
                _run_local_stage1_and_extract(
                    py, code_root, slab_dir, slab_timings_p, slab_timings, cfg,
                    slab_bbox, str(args.base_checkpoint), args, prof, gpu_env, cpu_env,
                )

            # 2) Track C stitch (pass 1 -> clean draft feuilles)
            if not (slab_dir / "stitch" / "stitch_manifest.json").is_file():
                st_cmd = [
                    py, str(stitch_script),
                    "--extract-dir", str(slab_dir / "extract"),
                    "--out", str(slab_dir / "stitch"),
                    "--tol-vx", "4.0",
                    "--strict-one-to-one",
                    "--corner-min-voxels", "0",
                    "--min-cannot-link-hits", "12",
                    "--jobs", str(args.stitch_jobs),
                    "--v33-stitch",
                ]
                _run_cmd_logged(slab_dir, slab_timings_p, slab_timings, "draft_stitch", st_cmd, cpu_env, use_gpu=False)

            # 3) Export tifxyz
            slab_exp = slab_dir / "export"
            if not (slab_exp / "export_manifest.json").is_file():
                ex_cmd = [
                    py, str(export_script),
                    "--stitch-dir", str(slab_dir / "stitch"),
                    "--out", str(slab_exp),
                    "--max-hole-cells", "64",
                    "--grid-step", str(args.grid_step),
                    "--max-feuilles", str(min(1200, int(args.max_feuilles))),
                    "--min-area-mm2", str(args.min_area_mm2),
                    "--n-unwraps", "0",
                    "--jobs", str(args.export_jobs),
                    "--ct-url", str(cfg["ct_url"]),
                    "--v32-remesh",
                ]
                if _supports_flag(py, export_script, "--skip-obj"):
                    ex_cmd.append("--skip-obj")
                _run_cmd_logged(slab_dir, slab_timings_p, slab_timings, "draft_export", ex_cmd, cpu_env, use_gpu=False)

            # 4) Verify tifxyz against exact scroll volume shape
            vt_path = slab_exp / "verify_tifxyz.json"
            if not vt_path.is_file():
                vscript = slab_dir / "run_verify_tifxyz.py"
                vscript.write_text(
                    "import json, sys\n"
                    "from concurrent.futures import ProcessPoolExecutor\n"
                    "from pathlib import Path\n"
                    f"sys.path.insert(0, {str(code_root / 'stage2_stitch')!r})\n"
                    "from verify_tifxyz import verify_one_tifxyz\n"
                    f"VOL = {vol_shape_zyx!r}\n"
                    "def _v(d):\n"
                    "    return verify_one_tifxyz(d, vol_shape_zyx=VOL, check_bounds=True)\n"
                    "if __name__ == '__main__':\n"
                    f"    dirs = sorted(p for p in Path({str(slab_exp / 'tifxyz')!r}).glob('*.tifxyz') if p.is_dir())\n"
                    f"    with ProcessPoolExecutor(max_workers={max(1, min(32, args.export_jobs))}) as ex:\n"
                    "        results = list(ex.map(_v, dirs, chunksize=4))\n"
                    "    n_ok = sum(1 for r in results if r['ok'])\n"
                    f"    out = {{'scroll': {cfg['scroll']!r}, 'vol_shape_zyx': list(VOL), 'n_checked': len(results), 'n_ok': n_ok, 'all_ok': (n_ok == len(results)), 'results': results}}\n"
                    f"    Path({str(vt_path)!r}).write_text(json.dumps(out, indent=2))\n",
                    encoding="utf-8",
                )
                _run_cmd_logged(slab_dir, slab_timings_p, slab_timings, "draft_verify_tifxyz", [py, str(vscript)], cpu_env, use_gpu=False)

            if len(draft_slabs) > 1:
                em = json.loads((slab_exp / "export_manifest.json").read_text(encoding="utf-8"))
                vt = json.loads(vt_path.read_text(encoding="utf-8"))
                prefix = f"s{s_idx:02d}_"
                for f in em.get("feuilles", []):
                    fc = dict(f)
                    orig = fc["name"]
                    fc["name"] = f"{prefix}{orig}"
                    fc["tifxyz_dir"] = str(fc.get("tifxyz_dir") or (slab_exp / "tifxyz" / f"{orig}.tifxyz"))
                    merged_feuilles.append(fc)
                for r in vt.get("results", []):
                    rc = dict(r)
                    st = dict(rc.get("stats", {}))
                    orig_nm = Path(st["dir"]).name.replace(".tifxyz", "")
                    st["dir"] = str(Path(st["dir"]).parent / f"{prefix}{orig_nm}.tifxyz")
                    rc["stats"] = st
                    merged_verify_results.append(rc)

        if len(draft_slabs) > 1:
            draft_export_dir.mkdir(parents=True, exist_ok=True)
            (draft_export_dir / "export_manifest.json").write_text(
                json.dumps({"scroll": cfg["scroll"], "voxel_um": cfg["voxel_um"], "feuilles": merged_feuilles}, indent=2),
                encoding="utf-8",
            )
            n_ok = sum(1 for r in merged_verify_results if r.get("ok", False))
            (draft_export_dir / "verify_tifxyz.json").write_text(
                json.dumps(
                    {
                        "scroll": cfg["scroll"],
                        "vol_shape_zyx": list(vol_shape_zyx),
                        "n_checked": len(merged_verify_results),
                        "n_ok": n_ok,
                        "all_ok": n_ok == len(merged_verify_results),
                        "results": merged_verify_results,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

        timings["stage0_bootstrap_draft"] = {
            "wall_sec": round(time.perf_counter() - t_draft0, 3),
            "returncode": 0,
            "n_slabs": len(draft_slabs),
        }
        timings_path.write_text(json.dumps(timings, indent=2), encoding="utf-8")

    if harvest_script.is_file() and (draft_export_dir / "export_manifest.json").is_file() and should_run("stage0_bootstrap_harvest"):
        umb = cfg["geometry"].get("umbilicus_xy")
        h_cmd = [
            py, str(harvest_script),
            "--scroll", str(cfg["scroll"]),
            "--ct-url", str(cfg["ct_url"]),
            "--export-dir", str(draft_export_dir),
            "--out-dir", str(bootstrap_out_dir),
            "--max-windows", str(args.bootstrap_max_windows),
            "--workers", str(min(16, max(1, prof.mine_workers))),
            "--fetch-workers", str(min(32, max(1, prof.mine_fetch_workers))),
        ]
        if umb and len(umb) == 2:
            h_cmd += ["--umbilicus-xy", f"{umb[0]},{umb[1]}"]
        s1_draft = draft_root / "stage1.zarr"
        if len(draft_slabs) == 1 and (s1_draft / ".zgroup").is_file():
            h_cmd += ["--stage1-zarr", str(s1_draft)]
        _run_cmd_logged(root, timings_path, timings, "stage0_bootstrap_harvest", h_cmd, cpu_env, use_gpu=False)

        # Clean up heavy draft extract/cache intermediates once bootstrap windows are harvested
        for sub_d in ([draft_root] if len(draft_slabs) == 1 else list(draft_root.glob("slab_*"))):
            for heavy in ("extract", "face_embed_cache", "embed_aff.zarr"):
                hp = sub_d / heavy
                if hp.exists():
                    shutil.rmtree(hp, ignore_errors=True)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ct-url", required=True, help="CT Zarr URL (HTTP/S3) or local Zarr path")
    ap.add_argument("--scroll", default=None, help="Optional scroll name (auto-detected from URL if omitted)")
    ap.add_argument("--voxel-um", type=float, default=None, help="Optional voxel size override in microns")
    ap.add_argument("--umbilicus", default=None, help="Optional umbilicus X,Y override in L0 voxels")
    ap.add_argument("--bbox", type=int, nargs=6, default=None, help="Optional inference bbox override: z0 z1 y0 y1 x0 x1")
    ap.add_argument("--seed-dir", action="append", default=[], help="Optional seed surface directory (repeatable)")
    ap.add_argument("--datasets-root", default=str(_CODE_ROOT / "datasets"), help="Datasets root for ATLAS-15k & packed pools")
    ap.add_argument("--run-dir", default=None, help="Output run directory (defaults to <runs-root>/<run-id>)")
    ap.add_argument("--runs-root", default=str(_CODE_ROOT / "runs"), help="Base runs directory")
    ap.add_argument("--run-id", default=None, help="Run ID (defaults to <scroll_lower>_v2)")
    ap.add_argument("--python", default=sys.executable, help="Python executable path")

    # Cluster topology & hardware auto-detection profile
    ap.add_argument("--hosts", default=None, help="Comma-separated private VPC hosts (e.g. hostA,hostB) for Dual-GH200")
    ap.add_argument("--single-gpu", action="store_true", help="Force single-GPU execution even if --hosts is set")
    ap.add_argument("--mode", choices=("fast", "full"), default="fast", help="Pipeline speed/quality preset")
    ap.add_argument("--hw-profile", default="auto", choices=("auto", "gh200", "h100", "generic", "cpu"), help="Hardware capability profile (default: auto-detect)")

    # Stage 0 & Stage 1 finetune
    ap.add_argument("--skip-finetune", action="store_true", help="Skip Stage 0 mining & Stage 1 warm-start finetune")
    ap.add_argument("--base-checkpoint", default=str(_CODE_ROOT / "runs/surface_model_v2/surface_model_v2_ema.pt"))
    ap.add_argument("--finetune-steps", type=int, default=None, help="Warm-start unfrozen finetune steps (default: 1400 on 2x DDP, 1000 on 1x GPU)")
    ap.add_argument(
        "--bootstrap-sparse",
        action="store_true",
        help="Enable sparse-ATLAS draft + Qual-filtered self-extraction bootstrap when atlas_15k_patches < --sparse-atlas-threshold",
    )
    ap.add_argument(
        "--auto-bootstrap-sparse",
        action="store_true",
        help="Auto-enable sparse-ATLAS bootstrap when atlas_15k_patches < --sparse-atlas-threshold (skipped on ATLAS-rich scrolls)",
    )
    ap.add_argument(
        "--sparse-atlas-threshold",
        type=int,
        default=200,
        help="ATLAS-15k patch count threshold below which sparse bootstrap activates (default: 200)",
    )
    ap.add_argument(
        "--bootstrap-max-windows",
        type=int,
        default=2400,
        help="Target max clean 224^3 windows harvested during sparse-ATLAS bootstrap (default: 2400)",
    )
    ap.add_argument(
        "--bootstrap-draft-slabs",
        type=int,
        default=4,
        help="Number of evenly spaced Z-slabs for the sparse-ATLAS fast draft pass (default: 4; uses full bbox if smaller)",
    )

    # Stage 1+1B inference & extraction (None defaults auto-filled from hw_profile)
    ap.add_argument("--slab-z", type=int, default=1280)
    ap.add_argument("--block-yx", type=int, default=1280)
    ap.add_argument("--infer-batch-size", type=int, default=None)
    ap.add_argument("--infer-stride", type=int, default=96)
    ap.add_argument("--compile-mode", default=None)
    ap.add_argument("--tta", default="none", choices=("none", "mirror_x"))
    ap.add_argument("--tta-z-min", type=int, default=-1)
    ap.add_argument("--face-cache-half-width", type=int, default=32)
    ap.add_argument("--face-cache-band-thr", type=float, default=0.25)
    ap.add_argument("--fetch-workers", type=int, default=None)
    ap.add_argument("--stream-jobs", type=int, default=None)
    ap.add_argument("--stream-max-cpu-threads", type=int, default=None)
    ap.add_argument("--band-thr", type=float, default=0.50)
    ap.add_argument("--band-thr-low", type=float, default=0.35)
    ap.add_argument("--min-voxels", type=int, default=600)
    ap.add_argument("--aff-min-cc", type=float, default=0.55)
    ap.add_argument("--aff-min-sp", type=float, default=0.65)
    ap.add_argument("--aff-boost", type=float, default=2.0)
    ap.add_argument("--micro-crack-bridge", action="store_true", default=True)
    ap.add_argument("--no-stage1-zarr", action="store_true", help="Alias (default on GH200): zero-disk /dev/shm streaming")
    ap.add_argument("--keep-stage1-zarr", action="store_true", help="Persist ~500GB stage1.zarr on disk instead of zero-disk /dev/shm streaming")
    ap.add_argument("--fp8", dest="fp8", action="store_true", default=None, help="Enable Hopper FP8 decoder (default ON on SM90; auto-disabled if SM<9.0)")
    ap.add_argument("--no-fp8", dest="fp8", action="store_false", help="Disable Hopper FP8 decoder (use pure BF16 HopperFastSurfaceModel)")
    ap.add_argument("--keep-embed-aff", action="store_true")
    ap.add_argument("--z-shard-id", type=int, default=0, help="Internal: Z-shard index for Dual-GH200 peer worker")
    ap.add_argument("--z-num-shards", type=int, default=1, help="Internal: total Z-shards for Dual-GH200 peer worker")

    # Stage 2 stitch & export
    ap.add_argument("--stitch-jobs", type=int, default=None)
    ap.add_argument("--export-jobs", type=int, default=None)
    ap.add_argument("--rescue-embed-dist", type=float, default=0.70)
    ap.add_argument("--max-feuilles", type=int, default=2400)
    ap.add_argument("--min-area-mm2", type=float, default=40.0)
    ap.add_argument("--grid-step", type=float, default=10.0)
    ap.add_argument("--skip-obj-meshes", action="store_true", default=True)

    # Stage 3 Studio Ink
    ap.add_argument("--studio-checkpoint", default=os.path.expanduser("~/studio-scratch-export-check-20261028/published/model.safetensors"))
    ap.add_argument("--fli-repo", default=os.path.expanduser("~/first-letters-inference-optimized"))
    ap.add_argument("--studio-batch-size", type=int, default=None)
    ap.add_argument("--studio-fetch-workers", type=int, default=None)
    ap.add_argument("--studio-shards-per-gpu", type=int, default=None)
    ap.add_argument("--studio-stride", type=int, default=64, help="Studio tile stride (64=bit-exact lossless)")
    ap.add_argument("--studio-quadtree-thr", type=float, default=0.0, help="Optional hierarchical quadtree wake threshold")
    ap.add_argument("--sign-mode", default="both", choices=("both", "auto", "pos", "neg"))
    ap.add_argument("--inductor-cache", default=str(_CODE_ROOT / "runs/.inductor_cache"))

    # Stage 5 Archive & control flags
    ap.add_argument("--archive", action="store_true", help="Run Stage 5 lossless .tar.zst archival")
    ap.add_argument("--rclone-remote", default=None, help="Optional rclone destination for Stage 5 upload")
    ap.add_argument("--offload-intermediates", action="store_true", help="Offload heavy intermediates after verified archive")
    ap.add_argument("--drop-stage1-zarr", action="store_true", help="Also drop stage1.zarr during --offload-intermediates")
    ap.add_argument("--skip-completed", action="store_true", help="Skip stages already recorded rc=0 in stage_timings.json")
    ap.add_argument("--only-stage1", action="store_true", help="Internal flag: run only Stage 1+1B (used for peer Z-shard)")
    ap.add_argument("--dry-run", action="store_true", help="Run Stage 0 geometry auto-detection, write e2e_plan.json, and exit")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    py = args.python

    # Auto-detect hardware profile (GH200 vs H100 vs generic GPU vs CPU fallback)
    prof = hw_profile.detect_machine_profile(override=args.hw_profile)
    if args.infer_batch_size is None:
        args.infer_batch_size = prof.infer_batch_size
    if args.compile_mode is None:
        args.compile_mode = prof.infer_compile_mode
    if args.fetch_workers is None:
        args.fetch_workers = prof.infer_fetch_workers
    if args.stream_jobs is None:
        args.stream_jobs = prof.stream_jobs
    if args.stream_max_cpu_threads is None:
        args.stream_max_cpu_threads = prof.stream_max_cpu_threads
    if args.stitch_jobs is None:
        args.stitch_jobs = prof.stitch_jobs
    if args.export_jobs is None:
        args.export_jobs = prof.export_jobs
    if args.studio_batch_size is None:
        args.studio_batch_size = prof.studio_batch_size
    if args.studio_fetch_workers is None:
        args.studio_fetch_workers = prof.studio_fetch_workers
    if args.studio_shards_per_gpu is None:
        args.studio_shards_per_gpu = prof.studio_shards_per_gpu
    # Auto-enable verified Hopper FP8 decoder on SM90 (both Slab A & B PASS),
    # and enforce portable fallback (never request FP8 on non-SM90 profiles)
    if args.fp8 is None:
        args.fp8 = bool(prof.use_fp8_capable)
    elif args.fp8 and not prof.use_fp8_capable:
        args.fp8 = False

    # Stage 0A: Auto-detect scroll Zarr metadata, papyrus bbox, umbilicus, and seed surfaces
    cfg = scroll_config.build_scroll_config(
        args.ct_url,
        scroll=args.scroll,
        voxel_um=args.voxel_um,
        umbilicus_xy=scroll_config.parse_umbilicus_arg(args.umbilicus),
        bbox_zyx=args.bbox,
        seed_dirs=args.seed_dir,
        datasets_root=args.datasets_root,
    )
    if not args.run_id:
        args.run_id = f"{cfg['scroll'].lower()}_v2"
    root = Path(args.run_dir) if args.run_dir else (Path(args.runs_root) / args.run_id)
    root.mkdir(parents=True, exist_ok=True)
    Path(args.inductor_cache).mkdir(parents=True, exist_ok=True)

    cfg_path = root / "scroll_config.json"
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    hosts = [h.strip() for h in (args.hosts or "").split(",") if h.strip()]
    peer_host = None if (args.single_gpu or len(hosts) < 2) else hosts[1]
    bbox_zyx = cfg["geometry"]["inference_bbox_zyx"]
    vol_shape_zyx = tuple(int(v) for v in cfg["vol_shape_zyx"])

    atlas_patches = int(cfg["seeds"].get("atlas_15k_patches", 0))
    bootstrap_requested = bool(args.bootstrap_sparse or args.auto_bootstrap_sparse)
    will_bootstrap_sparse = bool(
        bootstrap_requested
        and not args.only_stage1
        and not args.skip_finetune
        and atlas_patches < int(args.sparse_atlas_threshold)
    )
    bootstrap_out_dir = Path(args.datasets_root) / "v2_data" / f"{cfg['scroll'].lower()}_bootstrap_v2"
    draft_slabs = (
        select_bootstrap_draft_slabs(bbox_zyx, slab_z=args.slab_z, max_slabs=args.bootstrap_draft_slabs)
        if will_bootstrap_sparse
        else []
    )
    will_finetune = bool(
        not args.only_stage1
        and not args.skip_finetune
        and (cfg["seeds"]["has_any_gt_or_seeds"] or will_bootstrap_sparse)
    )

    plan = {
        "run_id": args.run_id,
        "run_dir": str(root),
        "scroll": cfg["scroll"],
        "ct_url": cfg["ct_url"],
        "vol_shape_zyx": list(vol_shape_zyx),
        "voxel_um": cfg["voxel_um"],
        "bbox_zyx": bbox_zyx,
        "umbilicus_xy": cfg["geometry"]["umbilicus_xy"],
        "topology": "dual_gh200" if peer_host else "single_gh200",
        "peer_host": peer_host,
        "dual_z_split": list(split_z_bbox_for_dual_host(bbox_zyx)) if peer_host else None,
        "skip_finetune": not will_finetune,
        "sparse_bootstrap": {
            "enabled": will_bootstrap_sparse,
            "requested": bootstrap_requested,
            "atlas_15k_patches": atlas_patches,
            "threshold": int(args.sparse_atlas_threshold),
            "draft_slabs": draft_slabs,
            "out_dir": str(bootstrap_out_dir),
            "max_windows": int(args.bootstrap_max_windows),
        },
        "mode": args.mode,
        "hw_profile": prof.to_dict(),
        "effective_params": {
            "infer_batch_size": args.infer_batch_size,
            "compile_mode": args.compile_mode,
            "fp8": args.fp8,
            "use_shm_streaming": prof.use_shm_streaming,
            "keep_stage1_zarr": bool(args.keep_stage1_zarr),
            "stream_jobs": args.stream_jobs,
            "stream_max_cpu_threads": args.stream_max_cpu_threads,
            "stitch_jobs": args.stitch_jobs,
            "export_jobs": args.export_jobs,
            "studio_batch_size": args.studio_batch_size,
            "studio_shards_per_gpu": args.studio_shards_per_gpu,
        },
    }
    (root / "e2e_plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(f"[e2e] Plan ({plan['topology']}): {json.dumps(plan)}", flush=True)
    if args.dry_run:
        return 0

    timings_path = root / "stage_timings.json"
    timings: Dict[str, Any] = json.loads(timings_path.read_text(encoding="utf-8")) if timings_path.is_file() else {}

    gpu_env = {
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "TORCHINDUCTOR_CACHE_DIR": str(args.inductor_cache),
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    }
    cpu_env = {
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    }

    def should_run(name: str) -> bool:
        return not (args.skip_completed and name in timings and timings[name].get("returncode") == 0)

    # Stage 0B + Stage 1: Optional scroll-specific mining, sparse-ATLAS bootstrap, & warm-start SurfaceModel finetune
    active_ckpt = str(args.base_checkpoint)
    if will_finetune:
        mine_script = _CODE_ROOT / "v2_data" / "mine_scroll_pool.py"
        atlas_dir = Path(args.datasets_root) / "ATLAS-15k-meta"
        v2_data_root = Path(args.datasets_root) / "v2_data"
        train_subdir = f"{cfg['scroll'].lower()}_atlas_pool"
        pool_dir = v2_data_root / train_subdir
        if mine_script.is_file() and atlas_dir.is_dir() and atlas_patches > 0 and should_run("stage0_mine_pool"):
            mine_cmd = [
                py, str(mine_script),
                "--scroll", str(cfg["scroll"]),
                "--ct-url", str(cfg["ct_url"]),
                "--atlas-dir", str(atlas_dir),
                "--out-root", str(v2_data_root),
                "--train-subdir", train_subdir,
                "--no-val",
                "--workers", str(prof.mine_workers),
                "--fetch-workers", str(prof.mine_fetch_workers),
                "--compress", "none",
            ]
            _run_cmd_logged(root, timings_path, timings, "stage0_mine_pool", mine_cmd, cpu_env, use_gpu=False)

        if will_bootstrap_sparse:
            _run_sparse_bootstrap_pipeline(
                py, _CODE_ROOT, root, timings_path, timings, cfg,
                draft_slabs, bootstrap_out_dir, args, prof, gpu_env, cpu_env, should_run,
            )

        train_script = _CODE_ROOT / "surface_model" / "train.py"
        ddp_launcher = _CODE_ROOT / "surface_model" / "launch_ddp.py"
        ft_dir = root / "finetune"
        ckpt_fname = f"surface_model_{cfg['scroll'].lower()}_ema.pt"
        ft_ckpt = ft_dir / ckpt_fname
        source_specs = build_finetune_source_specs(
            Path(args.datasets_root),
            pool_dir=pool_dir,
            bootstrap_dir=bootstrap_out_dir if will_bootstrap_sparse else None,
        )
        if train_script.is_file() and source_specs and should_run("stage1_finetune"):
            use_ddp = bool(peer_host and ddp_launcher.is_file())
            n_steps = int(args.finetune_steps) if args.finetune_steps is not None else (1400 if use_ddp else 1000)
            train_hw = prof.name if prof.name in ("gh200", "h100") else "portable"

            train_args = [
                "--out", str(ft_dir),
                "--resume", str(args.base_checkpoint),
                "--checkpoint-name", ckpt_fname,
                "--no-holdout",
                "--frozen-steps", "0",
                "--unfrozen-steps", str(n_steps),
                "--batch-size", str(prof.train_batch_size),
                "--accum", "1" if use_ddp else str(prof.train_grad_accum),
                "--workers", str(prof.train_num_workers),
            ]
            for sp in source_specs:
                train_args += ["--source-dir", sp]
            if (Path(args.datasets_root) / "surface_model_windows").is_dir():
                train_args += ["--data-dir", str(Path(args.datasets_root) / "surface_model_windows")]
            if (_CODE_ROOT / "v2_synth" / "deformations.py").is_file():
                train_args += [
                    "--synth-deform-module", "v2_synth.deformations:apply_v2_synth_deform_hard",
                    "--ct-appearance-module", "v2_synth.deformations:apply_v2_ct_appearance",
                ]
            if _supports_flag(py, train_script, "--hw-profile"):
                train_args += ["--hw-profile", train_hw]
            elif not prof.train_grad_ckpt and _supports_flag(py, train_script, "--no-grad-ckpt"):
                train_args.append("--no-grad-ckpt")
            if _supports_flag(py, train_script, "--polish-tail-frac"):
                train_args += [
                    "--polish-tail-frac", "0.20",
                    "--polish-p-synth", "0.25",
                    "--polish-p-ct-appear", "0.20",
                    "--polish-ema-decay", "0.99",
                ]
            if _supports_flag(py, train_script, "--eval-primary-only-mid"):
                train_args.append("--eval-primary-only-mid")

            if use_ddp:
                master_ip = hosts[0]
                sync_dirs = []
                if _dir_has_npz(pool_dir):
                    sync_dirs.append(pool_dir)
                if will_bootstrap_sparse and bootstrap_out_dir.is_dir():
                    sync_dirs.append(bootstrap_out_dir)
                ft_cmd = [
                    py, str(ddp_launcher),
                    "--hosts", f"local,{peer_host}",
                    "--master-addr", master_ip,
                    "--repo-dir", str(_CODE_ROOT),
                    "--python-bin", py,
                    "--inductor-cache", str(args.inductor_cache),
                ]
                for sd in sync_dirs:
                    ft_cmd += ["--sync-dir", str(sd)]
                ft_cmd += ["--", *train_args]
            else:
                ft_cmd = [py, "-m", "surface_model.train", *train_args]
            _run_cmd_logged(root, timings_path, timings, "stage1_finetune", ft_cmd, gpu_env, use_gpu=True)
        if ft_ckpt.is_file():
            active_ckpt = str(ft_ckpt)
        elif (ft_dir / "surface_model_ema.pt").is_file():
            active_ckpt = str(ft_dir / "surface_model_ema.pt")

    # Stage 1+1B: Fused Stage 1+1B Inference + Overlapped Stream Extract (1x or 2x GH200)
    if should_run("stage1_plus_1b_fused") and should_run("stage1_plus_1b_dual_gh200"):
        if peer_host:
            _run_dual_host_stage1_and_extract(
                py, _CODE_ROOT, root, timings_path, timings, cfg, bbox_zyx, active_ckpt, peer_host, args, prof, gpu_env, cpu_env
            )
        else:
            _run_local_stage1_and_extract(
                py, _CODE_ROOT, root, timings_path, timings, cfg, bbox_zyx, active_ckpt, args, prof, gpu_env, cpu_env,
                z_shard_id=args.z_shard_id, z_num_shards=args.z_num_shards,
            )
    if args.only_stage1:
        return 0

    # Stage 2A: Stitch Pass 1 (with binary IPC + face-cache replay when supported)
    stitch_script = _CODE_ROOT / "stage2_stitch" / "stitch_raccords.py"
    seam_script = _CODE_ROOT / "stage1b_embed" / "score_seams_embed.py"
    use_bin_ipc = _supports_flag(py, stitch_script, "--save-face-cache")
    cand_file = root / ("seam_candidates.bin" if use_bin_ipc else "seam_candidates.json")
    scores_file = root / ("seam_embed_scores.bin" if use_bin_ipc else "seam_embed_scores.json")
    face_cache_file = root / "face_cache.pkl"

    if should_run("stitch_raccords_pass1"):
        st1 = [
            py, str(stitch_script),
            "--extract-dir", str(root / "extract"),
            "--out", str(root / "stitch_pass1"),
            "--tol-vx", "4.0",
            "--strict-one-to-one",
            "--corner-min-voxels", "0",
            "--min-cannot-link-hits", "12",
            "--dump-candidates", str(cand_file),
            "--dump-min-feuille-area-mm2", "0.0",
            "--jobs", str(args.stitch_jobs),
            "--v33-stitch",
        ]
        if use_bin_ipc:
            st1 += ["--save-face-cache", str(face_cache_file)]
        if _supports_flag(py, stitch_script, "--skip-manifest"):
            st1.append("--skip-manifest")
        _run_cmd_logged(root, timings_path, timings, "stitch_raccords_pass1", st1, cpu_env, use_gpu=False)

    # Stage 2B: Seam Embed Oracle (C++17 .femb reader + HopperFastSurfaceModel fallback)
    if should_run("score_seams_embed"):
        sc_cmd = [
            py, str(seam_script),
            "--candidates", str(cand_file),
            "--surface-model-checkpoint", active_ckpt,
            "--face-embed-cache", str(root / "face_embed_cache"),
            "--output", str(scores_file),
            "--scan-url", str(cfg["ct_url"]),
            "--channels-last-3d",
            "--batch-size", str(args.infer_batch_size),
            "--workers", str(args.fetch_workers),
            "--max-cache-gb", "32",
            "--checkpoint-every", "5000",
            "--compile",
            "--resume",
        ]
        if _supports_flag(py, seam_script, "--face-cache-workers"):
            sc_cmd += ["--face-cache-workers", str(min(16, max(1, prof.hw.cpu_cores // 4)))]
        if not prof.use_hopper_sm90 and _supports_flag(py, seam_script, "--no-hopper-fast"):
            sc_cmd.append("--no-hopper-fast")
        _run_cmd_logged(root, timings_path, timings, "score_seams_embed", sc_cmd, gpu_env, use_gpu=True)

    # Stage 2C: Stitch Pass 2 (replaying face_cache.pkl when available)
    if should_run("stitch_raccords"):
        st2 = [
            py, str(stitch_script),
            "--extract-dir", str(root / "extract"),
            "--out", str(root / "stitch"),
            "--tol-vx", "4.0",
            "--strict-one-to-one",
            "--corner-min-voxels", "0",
            "--min-cannot-link-hits", "12",
            "--embed-seams", str(scores_file),
            "--max-embed-dist", "1.8",
            "--boost-embed-dist", "0.8",
            "--rescue-embed-dist", str(args.rescue_embed_dist),
            "--jobs", str(args.stitch_jobs),
            "--v33-stitch",
        ]
        if use_bin_ipc and face_cache_file.is_file() and _supports_flag(py, stitch_script, "--load-face-cache"):
            st2 += ["--load-face-cache", str(face_cache_file)]
        _run_cmd_logged(root, timings_path, timings, "stitch_raccords", st2, cpu_env, use_gpu=False)

    # Stage 2D: Export & Render
    export_script = _CODE_ROOT / "stage2_stitch" / "export_and_render.py"
    if should_run("export_and_render"):
        ex_cmd = [
            py, str(export_script),
            "--stitch-dir", str(root / "stitch"),
            "--out", str(root / "export"),
            "--max-hole-cells", "64",
            "--grid-step", str(args.grid_step),
            "--max-feuilles", str(args.max_feuilles),
            "--min-area-mm2", str(args.min_area_mm2),
            "--n-unwraps", "0",
            "--jobs", str(args.export_jobs),
            "--ct-url", str(cfg["ct_url"]),
            "--v32-remesh",
        ]
        # In zero-disk /dev/shm mode (default), omit --pred (~20% faster export_and_render,
        # 1.000000 mask IoU, 0.0000 vx median diff). Pass --pred only when --keep-stage1-zarr is active.
        if args.keep_stage1_zarr and (root / "stage1.zarr" / ".zgroup").is_file():
            ex_cmd += ["--pred", str(root / "stage1.zarr")]
        if args.skip_obj_meshes and _supports_flag(py, export_script, "--skip-obj"):
            ex_cmd.append("--skip-obj")
        _run_cmd_logged(root, timings_path, timings, "export_and_render", ex_cmd, cpu_env, use_gpu=False)

    # Stage 2E: Exact-shape verify_tifxyz (zero hardcoded dims!)
    if should_run("verify_tifxyz"):
        verify_script = root / "run_verify_tifxyz.py"
        verify_script.write_text(
            "import json, sys\n"
            "from concurrent.futures import ProcessPoolExecutor\n"
            "from pathlib import Path\n"
            f"sys.path.insert(0, {str(_CODE_ROOT / 'stage2_stitch')!r})\n"
            "from verify_tifxyz import verify_one_tifxyz\n"
            f"VOL = {vol_shape_zyx!r}\n"
            "def _v(d):\n"
            "    return verify_one_tifxyz(d, vol_shape_zyx=VOL, check_bounds=True)\n"
            "if __name__ == '__main__':\n"
            f"    dirs = sorted(p for p in Path({str(root / 'export' / 'tifxyz')!r}).glob('*.tifxyz') if p.is_dir())\n"
            f"    with ProcessPoolExecutor(max_workers={max(1, min(32, args.export_jobs))}) as ex:\n"
            "        results = list(ex.map(_v, dirs, chunksize=4))\n"
            "    n_ok = sum(1 for r in results if r['ok'])\n"
            "    all_ok = (n_ok == len(results))\n"
            f"    out = {{'scroll': {cfg['scroll']!r}, 'vol_shape_zyx': list(VOL), 'n_checked': len(results), 'n_ok': n_ok, 'all_ok': all_ok, 'results': results}}\n"
            f"    Path({str(root / 'export' / 'verify_tifxyz.json')!r}).write_text(json.dumps(out, indent=2))\n"
            "    print(f'VERIFY_TIFXYZ: {n_ok}/{len(results)} PASS (all_ok={all_ok})')\n",
            encoding="utf-8",
        )
        _run_cmd_logged(root, timings_path, timings, "verify_tifxyz", [py, str(verify_script)], cpu_env, use_gpu=False)

    # Stage 3: 100% Studio Ink + Text Clarity + WebP Thumbs
    if should_run("studio_infer"):
        _run_studio_ink_stage(py, _CODE_ROOT, root, timings_path, timings, cfg, peer_host, args, prof, gpu_env)

    # Stage 4: Live registration in :8911 & :8910 + final summary
    reg_status = _register_in_dashboards(root, cfg)
    print(f"[e2e] Dashboard registration: {json.dumps(reg_status)}", flush=True)
    build_summary(root, cfg, timings, args)

    # Stage 5: Archive & optional offload
    if args.archive:
        t_a0 = time.perf_counter()
        arc_res = archive_scroll.archive_scroll_run(
            root,
            root.with_name(root.name + "_archive"),
            run_id=args.run_id,
            rclone_remote=args.rclone_remote,
            offload_intermediates=args.offload_intermediates,
            drop_stage1_zarr=args.drop_stage1_zarr,
        )
        timings["stage5_archive"] = {
            "wall_sec": round(time.perf_counter() - t_a0, 3),
            "returncode": 0,
            "result": arc_res,
        }
        timings_path.write_text(json.dumps(timings, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
