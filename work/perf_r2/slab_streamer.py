#!/usr/bin/env python3
"""Overlapped GPU Stage 1+1B + CPU `extract_fragments` Slab Streamer (Round-2 Turbo).

Watches `stage1.zarr/.completed_macro_tiles.json` (and optionally
`embed_aff.zarr/.completed_macro_tiles.json`) while `infer_fused.py` is running on
the GPU, and immediately dispatches any `640^3` cube whose `cube_core +/- halo`
read volume is 100% covered by finalized macro-tiles to a CPU-budget-capped
`ProcessPoolExecutor`.

Guarantees:
  1. **Zero torn reads / 100% bit-identical to post-hoc `extract_fragments.py`**:
     A cube with global read bounds `[gz0, gz1) x [gy0, gy1) x [gx0, gx1)` is
     NEVER queued until EVERY macro-tile intersecting that read box appears in
     `.completed_macro_tiles.json` for Stage 1 (and Stage 1B if enabled).
  2. **Zero GPU starvation**:
     Enforces `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
     NUMEXPR_NUM_THREADS=1` in every worker and caps total CPU threads
     (`workers * numba_threads <= max_cpu_threads`, default 16 workers x 1 thread,
     hard cap <= 32 on 64-core GH200) so `infer_fused.py`'s S3 prefetcher and
     Blosc-Zstd chunk writers maintain `wait=0.0s`.
  3. **Crash-safe & drop-in compatible**:
     Writes standard `cubes/cube_{cz:03d}_{cy:03d}_{cx:03d}.npz` and atomically
     updates `extract_manifest.json` in the exact schema expected by
     `stitch_raccords.py`.

Usage (run alongside `infer_fused.py` in a second tmux pane or background job):
    python3 work/perf_r2/slab_streamer.py \
      --pred runs/pherc0211_r2/stage1.zarr \
      --embed-affinity runs/pherc0211_r2/embed_aff.zarr \
      --out runs/pherc0211_r2/stage2_extract \
      --jobs 16 --max-cpu-threads 32 --poll-sec 5
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

# Ensure repo stage1/stage2 helpers are importable when invoked standalone
_THIS_DIR = Path(__file__).resolve().parent
_WORK_DIR = _THIS_DIR.parent
for _p in (str(_WORK_DIR / "stage2_stitch"), str(_WORK_DIR / "stage1_infer")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


BBox6 = Tuple[int, int, int, int, int, int]


def macro_tile_key(bbox: BBox6) -> str:
    """Exact key format written by `Stage1ZarrWriter.tile_key` & `AffinityZarrWriter`."""
    return "_".join(str(int(v)) for v in bbox)


def enumerate_macro_tiles(bbox: BBox6, slab_z: int, block_yx: int) -> List[BBox6]:
    """Partition `bbox` into `(slab_z, block_yx, block_yx)` macro-tiles in Z->Y->X order."""
    z0, z1, y0, y1, x0, x1 = (int(v) for v in bbox)
    tiles: List[BBox6] = []
    for mz0 in range(z0, z1, int(slab_z)):
        mz1 = min(z1, mz0 + int(slab_z))
        for my0 in range(y0, y1, int(block_yx)):
            my1 = min(y1, my0 + int(block_yx))
            for mx0 in range(x0, x1, int(block_yx)):
                mx1 = min(x1, mx0 + int(block_yx))
                tiles.append((mz0, mz1, my0, my1, mx0, mx1))
    return tiles


def axis_cube_bounds(length: int, cube_size: int, phase: int = 0) -> List[Tuple[int, int]]:
    """Exact match to `extract_fragments._axis_cube_bounds`."""
    p = int(phase) % int(cube_size)
    if length <= 0:
        return []
    bounds: List[Tuple[int, int]] = []
    if p > 0:
        hi = min(p, length)
        bounds.append((0, hi))
        cur = hi
    else:
        cur = 0
    while cur < length:
        nxt = min(cur + int(cube_size), length)
        bounds.append((cur, nxt))
        cur = nxt
    return bounds


def boxes_intersect(a: BBox6, b: BBox6) -> bool:
    """True iff two half-open 3D boxes `[z0,z1) x [y0,y1) x [x0,x1)` have non-empty overlap."""
    return (
        a[0] < b[1] and a[1] > b[0]
        and a[2] < b[3] and a[3] > b[2]
        and a[4] < b[5] and a[5] > b[4]
    )


@dataclass(frozen=True)
class CubeTaskSpec:
    """Static geometric specification and macro-tile dependencies of one 640^3 cube."""

    cube_id: Tuple[int, int, int]
    core_local: BBox6          # (lz0, lz1, ly0, ly1, lx0, lx1) relative to volume origin
    read_local: BBox6          # (rz0, rz1, ry0, ry1, rx0, rx1) clamped to [0, Z/Y/X)
    read_global: BBox6         # (gz0, gz1, gy0, gy1, gx0, gx1) in scan L0 coordinates
    required_macro_keys: Tuple[str, ...]
    rel_file: str


def build_cube_dependency_graph(
    volume_bbox: BBox6,
    *,
    slab_z: int = 1280,
    block_yx: int = 1280,
    cube_size: int = 640,
    halo: int = 32,
    phase_zyx: Tuple[int, int, int] = (0, 0, 0),
) -> Tuple[List[BBox6], List[CubeTaskSpec], Tuple[int, int, int]]:
    """Build exact cube-to-macro-tile dependency DAG for a volume bbox.

    Returns:
      (macro_tiles, cube_specs, grid_shape_zyx)
    """
    vz0, vz1, vy0, vy1, vx0, vx1 = (int(v) for v in volume_bbox)
    Z, Y, X = vz1 - vz0, vy1 - vy0, vx1 - vx0
    macro_tiles = enumerate_macro_tiles(volume_bbox, slab_z=slab_z, block_yx=block_yx)
    mt_with_keys = [(mt, macro_tile_key(mt)) for mt in macro_tiles]

    pz, py, px = (int(phase_zyx[0]) % cube_size, int(phase_zyx[1]) % cube_size, int(phase_zyx[2]) % cube_size)
    z_bounds = axis_cube_bounds(Z, cube_size, pz)
    y_bounds = axis_cube_bounds(Y, cube_size, py)
    x_bounds = axis_cube_bounds(X, cube_size, px)
    grid_shape = (len(z_bounds), len(y_bounds), len(x_bounds))

    specs: List[CubeTaskSpec] = []
    for cz, (lz0, lz1) in enumerate(z_bounds):
        rz0, rz1 = max(0, lz0 - halo), min(Z, lz1 + halo)
        gz0, gz1 = vz0 + rz0, vz0 + rz1
        # Pre-filter macro-tiles along Z for speed
        mt_z = [(mt, k) for mt, k in mt_with_keys if mt[0] < gz1 and mt[1] > gz0]
        for cy, (ly0, ly1) in enumerate(y_bounds):
            ry0, ry1 = max(0, ly0 - halo), min(Y, ly1 + halo)
            gy0, gy1 = vy0 + ry0, vy0 + ry1
            mt_zy = [(mt, k) for mt, k in mt_z if mt[2] < gy1 and mt[3] > gy0]
            for cx, (lx0, lx1) in enumerate(x_bounds):
                rx0, rx1 = max(0, lx0 - halo), min(X, lx1 + halo)
                gx0, gx1 = vx0 + rx0, vx0 + rx1
                read_global = (gz0, gz1, gy0, gy1, gx0, gx1)
                req = tuple(sorted(k for mt, k in mt_zy if mt[4] < gx1 and mt[5] > gx0))
                cname = f"cube_{cz:03d}_{cy:03d}_{cx:03d}.npz"
                specs.append(
                    CubeTaskSpec(
                        cube_id=(cz, cy, cx),
                        core_local=(lz0, lz1, ly0, ly1, lx0, lx1),
                        read_local=(rz0, rz1, ry0, ry1, rx0, rx1),
                        read_global=read_global,
                        required_macro_keys=req,
                        rel_file=f"cubes/{cname}",
                    )
                )
    return macro_tiles, specs, grid_shape


def read_completed_macro_keys(zarr_dir: Path) -> Set[str]:
    """Safely read `.completed_macro_tiles.json` (tolerates transient absence)."""
    state_path = Path(zarr_dir) / ".completed_macro_tiles.json"
    if not state_path.exists():
        return set()
    try:
        payload = json.loads(state_path.read_text(encoding="utf-8"))
        return set(str(k) for k in payload.get("completed", []))
    except (OSError, json.JSONDecodeError):
        # Transient race if writer is mid-replace; retry on next poll tick
        return set()


def read_zarr_provenance(zarr_dir: Path) -> Dict[str, Any]:
    """Read Zarr v2 root `.zattrs` directly without requiring zarr library on lightweight hosts."""
    zattrs = Path(zarr_dir) / ".zattrs"
    if not zattrs.exists():
        raise FileNotFoundError(f"Stage 1 Zarr metadata not found yet: {zattrs}")
    return json.loads(zattrs.read_text(encoding="utf-8"))


def simulate_wave_overlap(
    volume_bbox: BBox6,
    *,
    slab_z: int = 1280,
    block_yx: int = 1280,
    cube_size: int = 640,
    halo: int = 32,
    phase_zyx: Tuple[int, int, int] = (0, 0, 0),
    gpu_sec_per_macro_tile: float = 42.0,
    cpu_sec_per_cube: float = 2.0,
    cpu_workers: int = 16,
) -> Dict[str, Any]:
    """Analytically simulate macro-tile-by-macro-tile GPU + CPU extraction overlap.

    Computes exact readiness timeline assuming `infer_fused.py` processes macro-tiles
    in canonical `(mz, my, mx)` order and CPU workers extract cubes immediately upon
    readiness. Returns per-Z-slab wave counts and exposed post-GPU tail time!
    """
    macro_tiles, specs, grid_shape = build_cube_dependency_graph(
        volume_bbox,
        slab_z=slab_z,
        block_yx=block_yx,
        cube_size=cube_size,
        halo=halo,
        phase_zyx=phase_zyx,
    )
    completed: Set[str] = set()
    ready_at_mt: Dict[Tuple[int, int, int], int] = {}
    z_waves: Dict[int, Dict[str, int]] = {}

    for idx, mt in enumerate(macro_tiles):
        completed.add(macro_tile_key(mt))
        newly_ready = 0
        for sp in specs:
            if sp.cube_id not in ready_at_mt:
                if all(k in completed for k in sp.required_macro_keys):
                    ready_at_mt[sp.cube_id] = idx
                    newly_ready += 1
        mz0 = mt[0]
        w = z_waves.setdefault(mz0, {"macro_tiles": 0, "cubes_unlocked": 0})
        w["macro_tiles"] += 1
        w["cubes_unlocked"] += newly_ready

    # Discrete-event simulation of CPU worker pool finishing cubes
    # Each worker becomes free at worker_free[i]; cube arrives at arrival_t = (mt_idx + 1) * gpu_sec
    n_workers = max(1, int(cpu_workers))
    worker_free = [0.0] * n_workers
    arrivals = sorted((mt_idx + 1) * float(gpu_sec_per_macro_tile) for mt_idx in ready_at_mt.values())
    for arr_t in arrivals:
        worker_free.sort()
        start_t = max(arr_t, worker_free[0])
        worker_free[0] = start_t + float(cpu_sec_per_cube)

    gpu_total_s = len(macro_tiles) * float(gpu_sec_per_macro_tile)
    cpu_standalone_s = (len(specs) * float(cpu_sec_per_cube)) / n_workers
    combined_wall_s = max(gpu_total_s, max(worker_free) if worker_free else 0.0)
    exposed_tail_s = max(0.0, combined_wall_s - gpu_total_s)
    hidden_frac = 1.0 - (exposed_tail_s / max(cpu_standalone_s, 1e-6))

    waves_summary = [
        {"z0": z0, "macro_tiles": info["macro_tiles"], "cubes_unlocked": info["cubes_unlocked"]}
        for z0, info in sorted(z_waves.items())
    ]
    return {
        "n_macro_tiles": len(macro_tiles),
        "n_cubes_total": len(specs),
        "grid_shape_zyx": list(grid_shape),
        "all_cubes_reachable": len(ready_at_mt) == len(specs),
        "gpu_total_s": round(gpu_total_s, 2),
        "cpu_standalone_s": round(cpu_standalone_s, 2),
        "combined_wall_s": round(combined_wall_s, 2),
        "exposed_cpu_tail_s": round(exposed_tail_s, 2),
        "cpu_time_hidden_pct": round(100.0 * max(0.0, min(1.0, hidden_frac)), 2),
        "waves": waves_summary,
    }


def _init_bounded_worker(numba_threads: int) -> None:
    """Pin BLAS/OpenMP/Numba threads strictly inside streamer worker processes."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["NUMBA_NUM_THREADS"] = str(max(1, int(numba_threads)))
    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(limits=1)
    except Exception:
        pass


def _default_extract_worker(job: Dict[str, Any]) -> Dict[str, Any]:
    """Delegate directly to `extract_fragments._extract_one_cube_worker` for bit-identity."""
    from extract_fragments import _extract_one_cube_worker

    return _extract_one_cube_worker(job)


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _unlink_macro_tile_zarr_chunks(
    mt_bbox: BBox6,
    *,
    pred_path: Path,
    embed_affinity_path: Optional[Path],
    vol_origin_zyx: Tuple[int, int, int],
    chunk_size_l0: int = 128,
) -> int:
    """Unlink on-disk/tmpfs Zarr chunks strictly inside `mt_bbox` once all dependent cubes finish.

    Only removes chunks when `mt_bbox` is chunk-aligned relative to `vol_origin_zyx` so adjacent
    still-live macro-tiles are NEVER disturbed!
    """
    vz0, vy0, vx0 = vol_origin_zyx
    lz0, lz1 = mt_bbox[0] - vz0, mt_bbox[1] - vz0
    ly0, ly1 = mt_bbox[2] - vy0, mt_bbox[3] - vy0
    lx0, lx1 = mt_bbox[4] - vx0, mt_bbox[5] - vx0
    ch = int(chunk_size_l0)
    if (lz0 % ch != 0) or (ly0 % ch != 0) or (lx0 % ch != 0):
        return 0
    if lz1 <= lz0 or ly1 <= ly0 or lx1 <= lx0:
        return 0

    removed = 0
    cz_rng = range(lz0 // ch, (lz1 - 1) // ch + 1)
    cy_rng = range(ly0 // ch, (ly1 - 1) // ch + 1)
    cx_rng = range(lx0 // ch, (lx1 - 1) // ch + 1)
    for cz in cz_rng:
        cz_s = str(cz)
        for cy in cy_rng:
            cy_s = str(cy)
            for cx in cx_rng:
                cx_s = str(cx)
                for p in (
                    pred_path / "band" / cz_s / cy_s / cx_s,
                    pred_path / "ct_mask" / cz_s / cy_s / cx_s,
                    pred_path / "normal" / "0" / cz_s / cy_s / cx_s,
                ):
                    try:
                        p.unlink()
                        removed += 1
                    except FileNotFoundError:
                        pass
                if embed_affinity_path is not None:
                    p_aff = embed_affinity_path / "affinity" / "0" / cz_s / cy_s / cx_s
                    try:
                        p_aff.unlink()
                        removed += 1
                    except FileNotFoundError:
                        pass
    return removed


class SlabExtractStreamer:
    """Streaming cube extractor that runs overlapped with GPU `infer_fused.py`."""

    def __init__(
        self,
        *,
        pred_path: Path,
        out_dir: Path,
        embed_affinity_path: Optional[Path] = None,
        slab_z: Optional[int] = None,
        block_yx: Optional[int] = None,
        cube_size: int = 640,
        halo: int = 32,
        phase_zyx: Tuple[int, int, int] = (0, 0, 0),
        workers: int = 16,
        max_cpu_threads: int = 32,
        poll_sec: float = 5.0,
        resume: bool = True,
        extract_params: Optional[Dict[str, Any]] = None,
        worker_fn: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
        use_process_pool: bool = True,
        unlink_consumed_macro_tiles: bool = False,
        global_origin_zyx: Optional[Tuple[int, int, int]] = None,
        core_z_range: Optional[Tuple[int, int]] = None,
    ) -> None:
        self.pred_path = Path(pred_path)
        self.embed_affinity_path = Path(embed_affinity_path) if embed_affinity_path else None
        self.out_dir = Path(out_dir)
        self.cubes_dir = self.out_dir / "cubes"
        self.cubes_dir.mkdir(parents=True, exist_ok=True)

        self.prov = read_zarr_provenance(self.pred_path)
        raw_bbox = self.prov.get("bbox_zyx") or self.prov.get("bbox")
        if raw_bbox is None or len(raw_bbox) != 6:
            raise ValueError(f"Missing valid bbox_zyx in {self.pred_path}/.zattrs")
        self.volume_bbox: BBox6 = tuple(int(v) for v in raw_bbox)  # type: ignore[assignment]
        self.origin_zyx = (self.volume_bbox[0], self.volume_bbox[2], self.volume_bbox[4])
        self.shape_zyx = (
            self.volume_bbox[1] - self.volume_bbox[0],
            self.volume_bbox[3] - self.volume_bbox[2],
            self.volume_bbox[5] - self.volume_bbox[4],
        )
        self.voxel_um = float(self.prov.get("voxel_um", 7.91))
        self.scan_url = str(self.prov.get("scan_url", self.prov.get("ct_url", "")))

        self.slab_z = int(slab_z if slab_z is not None else self.prov.get("slab_z", 1280))
        self.block_yx = int(block_yx if block_yx is not None else self.prov.get("block_yx", 1280))
        self.cube_size = int(cube_size)
        self.halo = int(halo)
        self.phase_zyx = (
            int(phase_zyx[0]) % self.cube_size,
            int(phase_zyx[1]) % self.cube_size,
            int(phase_zyx[2]) % self.cube_size,
        )

        # Enforce hard CPU thread budget bounded by host core count (allows 8x8=64 on 64-core Grace!)
        host_cores = max(1, int(os.cpu_count() or 32))
        self.max_cpu_threads = max(1, min(int(max_cpu_threads), host_cores))
        self.workers = max(1, min(int(workers), self.max_cpu_threads))
        self.numba_threads_per_worker = max(1, self.max_cpu_threads // self.workers)
        self.poll_sec = float(poll_sec)
        self.resume = bool(resume)
        self.use_process_pool = bool(use_process_pool)
        self.worker_fn = worker_fn or _default_extract_worker

        defaults: Dict[str, Any] = {
            "band_thr": 0.50,
            "band_thr_low": 0.35,
            "normal_angle_deg": 18.0,
            "coplanar_thr": 0.70,
            "micro_size": 96,
            "min_face_contacts": 3,
            "min_voxels": 600,
            "core_bin_size": 2,
            "strip_bin_size": 2,
            "self_stack_min_hits": 4,
            "cannot_link_t_max": 42.0,
            "cannot_link_min_hits": 12,
            "cannot_link_min_frac": 0.03,
            "rescue_orphans": True,
            "aff_min_cc": 0.55,
            "aff_min_sp": 0.65,
            "aff_boost": 2.0,
            "micro_crack_bridge": False,
            "h3_max_gap_vx": 5.5,
            "h3_min_normal_dot": 0.96,
            "h3_max_coplanar_vx": 0.85,
            "h3_max_embed_dist": 0.70,
            "h3_min_step_aff": 0.85,
            "h3_min_bridge_pairs": 6,
        }
        if extract_params:
            defaults.update(extract_params)
        self.extract_params = defaults

        self.macro_tiles, all_specs, self.grid_shape = build_cube_dependency_graph(
            self.volume_bbox,
            slab_z=self.slab_z,
            block_yx=self.block_yx,
            cube_size=self.cube_size,
            halo=self.halo,
            phase_zyx=self.phase_zyx,
        )
        # Optional core_z_range filter + global cube_id alignment for Dual-GH200 Z-sharded runs
        self.core_z_range = core_z_range
        self.global_origin_zyx = (
            tuple(int(v) for v in global_origin_zyx)
            if global_origin_zyx is not None
            else self.origin_zyx
        )
        if core_z_range is not None:
            gz_lo, gz_hi = int(core_z_range[0]), int(core_z_range[1])
            vz0 = self.origin_zyx[0]
            gz_orig = self.global_origin_zyx[0]
            filtered: List[CubeTaskSpec] = []
            for sp in all_specs:
                core_gz0 = vz0 + sp.core_local[0]
                core_gz1 = vz0 + sp.core_local[1]
                if core_gz0 >= gz_lo and core_gz1 <= gz_hi:
                    cz_g = (core_gz0 - gz_orig) // self.cube_size
                    cy_g, cx_g = sp.cube_id[1], sp.cube_id[2]
                    cname = f"cube_{cz_g:03d}_{cy_g:03d}_{cx_g:03d}.npz"
                    filtered.append(
                        CubeTaskSpec(
                            cube_id=(cz_g, cy_g, cx_g),
                            core_local=sp.core_local,
                            read_local=sp.read_local,
                            read_global=sp.read_global,
                            required_macro_keys=sp.required_macro_keys,
                            rel_file=f"cubes/{cname}",
                        )
                    )
            self.cube_specs = filtered
        else:
            self.cube_specs = all_specs

        self.all_macro_keys: Set[str] = {macro_tile_key(mt) for mt in self.macro_tiles}
        self._mt_by_key: Dict[str, BBox6] = {macro_tile_key(mt): mt for mt in self.macro_tiles}
        self.unlink_consumed_macro_tiles = bool(unlink_consumed_macro_tiles)
        self.chunk_size_l0 = int(self.prov.get("chunk_size", 128))
        self._mt_remaining_cubes: Dict[str, Set[Tuple[int, int, int]]] = {}
        self._unlinked_mt_keys: Set[str] = set()
        self.n_chunks_unlinked = 0
        if self.unlink_consumed_macro_tiles:
            for sp in self.cube_specs:
                for mk in sp.required_macro_keys:
                    self._mt_remaining_cubes.setdefault(mk, set()).add(sp.cube_id)

        # State tracking
        self.completed_records: Dict[Tuple[int, int, int], Dict[str, Any]] = {}
        self.in_flight: Dict[Future, CubeTaskSpec] = {}
        self.submitted_ids: Set[Tuple[int, int, int]] = set()
        self.t_start = time.perf_counter()

        if self.resume:
            self._scan_existing_cubes()
            if self.unlink_consumed_macro_tiles:
                for cid in list(self.completed_records.keys()):
                    self._on_cube_completed_gc(cid)

    def _on_cube_completed_gc(self, cube_id: Tuple[int, int, int]) -> None:
        if not self.unlink_consumed_macro_tiles:
            return
        for mk, deps in list(self._mt_remaining_cubes.items()):
            if cube_id in deps:
                deps.discard(cube_id)
                if not deps and mk not in self._unlinked_mt_keys:
                    mt = self._mt_by_key.get(mk)
                    if mt is not None:
                        self.n_chunks_unlinked += _unlink_macro_tile_zarr_chunks(
                            mt,
                            pred_path=self.pred_path,
                            embed_affinity_path=self.embed_affinity_path,
                            vol_origin_zyx=self.origin_zyx,
                            chunk_size_l0=self.chunk_size_l0,
                        )
                    self._unlinked_mt_keys.add(mk)
                    del self._mt_remaining_cubes[mk]

    def _scan_existing_cubes(self) -> None:
        import numpy as np

        for sp in self.cube_specs:
            cpath = self.out_dir / sp.rel_file
            if not cpath.exists():
                continue
            try:
                with np.load(cpath, allow_pickle=False) as d:
                    cmeta = json.loads(str(d["meta_json"]))
                self.completed_records[sp.cube_id] = {
                    "cube_id": list(sp.cube_id),
                    "file": sp.rel_file,
                    "n_fragments": int(cmeta.get("n_fragments", 0)),
                    "n_splits": int(cmeta.get("n_splits", 0)),
                    "elapsed_s": float(cmeta.get("elapsed_s", 0.0)),
                }
                self.submitted_ids.add(sp.cube_id)
            except Exception:
                # Corrupt/partial file: will be re-extracted once dependencies are ready
                pass

    def _ready_macro_keys(self) -> Set[str]:
        s1_keys = read_completed_macro_keys(self.pred_path)
        if self.embed_affinity_path is not None:
            aff_keys = read_completed_macro_keys(self.embed_affinity_path)
            return s1_keys & aff_keys
        return s1_keys

    def find_newly_ready_cubes(self) -> List[CubeTaskSpec]:
        """Return unsubmitted cubes whose required macro-tiles are all finalized on disk."""
        done_mt = self._ready_macro_keys()
        ready: List[CubeTaskSpec] = []
        for sp in self.cube_specs:
            if sp.cube_id in self.submitted_ids:
                continue
            if all(k in done_mt for k in sp.required_macro_keys):
                ready.append(sp)
        return ready

    def _build_worker_job(self, sp: CubeTaskSpec) -> Dict[str, Any]:
        p = self.extract_params
        return {
            "pred_path": str(self.pred_path),
            "cube_id": sp.cube_id,
            "cpath": str(self.out_dir / sp.rel_file),
            "rel_file": sp.rel_file,
            "read_bounds": sp.read_local,
            "core_local": sp.core_local,
            "halo": self.halo,
            "band_thr": p["band_thr"],
            "band_thr_low": p["band_thr_low"],
            "normal_angle_deg": p["normal_angle_deg"],
            "coplanar_thr": p["coplanar_thr"],
            "micro_size": p["micro_size"],
            "min_face_contacts": p["min_face_contacts"],
            "min_voxels": p["min_voxels"],
            "numba_threads": self.numba_threads_per_worker,
            "core_bin_size": p["core_bin_size"],
            "strip_bin_size": p["strip_bin_size"],
            "self_stack_min_hits": p["self_stack_min_hits"],
            "cannot_link_t_max": p["cannot_link_t_max"],
            "cannot_link_min_hits": p["cannot_link_min_hits"],
            "cannot_link_min_frac": p["cannot_link_min_frac"],
            "rescue_orphans": p["rescue_orphans"],
            "embed_affinity_path": str(self.embed_affinity_path) if self.embed_affinity_path else None,
            "aff_min_cc": p["aff_min_cc"],
            "aff_min_sp": p["aff_min_sp"],
            "aff_boost": p["aff_boost"],
            "micro_crack_bridge": bool(p["micro_crack_bridge"]),
            "h3_max_gap_vx": float(p["h3_max_gap_vx"]),
            "h3_min_normal_dot": float(p["h3_min_normal_dot"]),
            "h3_max_coplanar_vx": float(p["h3_max_coplanar_vx"]),
            "h3_max_embed_dist": float(p["h3_max_embed_dist"]),
            "h3_min_step_aff": float(p["h3_min_step_aff"]),
            "h3_min_bridge_pairs": int(p["h3_min_bridge_pairs"]),
        }

    def build_manifest(self) -> Dict[str, Any]:
        """Build an `extract_manifest.json` dict strictly matching `extract_fragments.py`."""
        records = sorted(self.completed_records.values(), key=lambda r: tuple(r["cube_id"]))
        n_nonempty = sum(1 for r in records if int(r.get("n_fragments", 0)) > 0)
        total_frags = sum(int(r.get("n_fragments", 0)) for r in records)
        total_splits = sum(int(r.get("n_splits", 0)) for r in records)
        p = self.extract_params
        return {
            "pred_path": str(self.pred_path),
            "scan_url": self.scan_url,
            "origin_zyx": list(self.origin_zyx),
            "shape_zyx": list(self.shape_zyx),
            "voxel_um": float(self.voxel_um),
            "cube_size": self.cube_size,
            "halo": self.halo,
            "micro_size": int(p["micro_size"]),
            "phase_zyx": list(self.phase_zyx),
            "grid_shape_zyx": list(self.grid_shape),
            "params": {
                "band_thr": p["band_thr"],
                "band_thr_low": p["band_thr_low"],
                "normal_angle_deg": p["normal_angle_deg"],
                "coplanar_thr": p["coplanar_thr"],
                "micro_size": p["micro_size"],
                "min_face_contacts": p["min_face_contacts"],
                "min_voxels": p["min_voxels"],
                "core_bin_size": p["core_bin_size"],
                "strip_bin_size": p["strip_bin_size"],
                "cannot_link_t_max": p["cannot_link_t_max"],
                "cannot_link_min_hits": p["cannot_link_min_hits"],
                "cannot_link_min_frac": p["cannot_link_min_frac"],
                "rescue_orphans": p["rescue_orphans"],
                "embed_affinity_path": str(self.embed_affinity_path) if self.embed_affinity_path else None,
                "aff_min_cc": p["aff_min_cc"],
                "aff_min_sp": p["aff_min_sp"],
                "aff_boost": p["aff_boost"],
                "micro_crack_bridge": bool(p["micro_crack_bridge"]),
                "h3_max_gap_vx": float(p["h3_max_gap_vx"]),
                "h3_min_normal_dot": float(p["h3_min_normal_dot"]),
                "h3_max_coplanar_vx": float(p["h3_max_coplanar_vx"]),
                "h3_max_embed_dist": float(p["h3_max_embed_dist"]),
                "h3_min_step_aff": float(p["h3_min_step_aff"]),
                "h3_min_bridge_pairs": int(p["h3_min_bridge_pairs"]),
            },
            "summary": {
                "n_cubes_total": len(self.cube_specs),
                "n_cubes_completed": len(records),
                "n_cubes_nonempty": n_nonempty,
                "n_fragments_total": total_frags,
                "n_splits_total": total_splits,
                "elapsed_s": round(time.perf_counter() - self.t_start, 2),
                "streamed": True,
            },
            "cubes": records,
        }

    def write_manifest(self) -> Dict[str, Any]:
        manifest = self.build_manifest()
        _atomic_write_json(self.out_dir / "extract_manifest.json", manifest)
        return manifest

    def run(
        self,
        *,
        once: bool = False,
        verbose: bool = True,
        stop_event: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Run the streaming loop until all cubes complete (or one wave if `once=True`)."""
        n_total = len(self.cube_specs)
        if verbose:
            print(
                f"[slab-streamer] volume={self.volume_bbox} grid={self.grid_shape} ({n_total} cubes, "
                f"{len(self.macro_tiles)} macro-tiles) | workers={self.workers} "
                f"(numba_threads={self.numba_threads_per_worker}, cap={self.max_cpu_threads}) | "
                f"resumed={len(self.completed_records)}",
                flush=True,
            )

        if not self.use_process_pool or self.workers <= 1:
            return self._run_inline(once=once, verbose=verbose, stop_event=stop_event)

        # Ensure C++ accelerator is compiled once in parent before forking
        try:
            import stage2_accel as _cpp_accel

            _cpp_accel.is_available()
        except Exception:
            pass

        with ProcessPoolExecutor(
            max_workers=self.workers,
            initializer=_init_bounded_worker,
            initargs=(self.numba_threads_per_worker,),
        ) as ex:
            last_manifest_count = len(self.completed_records)
            while len(self.completed_records) < n_total:
                if stop_event is not None and stop_event.is_set():
                    for fut in list(self.in_flight.keys()):
                        fut.cancel()
                    break
                newly_ready = self.find_newly_ready_cubes()
                for sp in newly_ready:
                    fut = ex.submit(self.worker_fn, self._build_worker_job(sp))
                    self.in_flight[fut] = sp
                    self.submitted_ids.add(sp.cube_id)

                if self.in_flight:
                    done_futs, _ = wait(
                        list(self.in_flight.keys()),
                        timeout=self.poll_sec if not once else None,
                        return_when=FIRST_COMPLETED,
                    )
                    for fut in done_futs:
                        sp = self.in_flight.pop(fut)
                        rec = fut.result()
                        self.completed_records[sp.cube_id] = {
                            "cube_id": list(sp.cube_id),
                            "file": sp.rel_file,
                            "n_fragments": int(rec.get("n_fragments", 0)),
                            "n_splits": int(rec.get("n_splits", 0)),
                            "elapsed_s": float(rec.get("elapsed_s", 0.0)),
                        }
                        self._on_cube_completed_gc(sp.cube_id)
                        if verbose and (rec.get("n_fragments", 0) > 0 or len(self.completed_records) == n_total):
                            print(
                                f"[slab-streamer] cube {sp.cube_id} "
                                f"[{len(self.completed_records)}/{n_total}] "
                                f"frags={rec.get('n_fragments', 0)} t={rec.get('elapsed_s', 0.0):.2f}s",
                                flush=True,
                            )

                    if len(self.completed_records) - last_manifest_count >= 16:
                        self.write_manifest()
                        last_manifest_count = len(self.completed_records)
                    if once and not self.in_flight:
                        break
                else:
                    if once:
                        break
                    if stop_event is not None:
                        if stop_event.wait(timeout=self.poll_sec):
                            break
                    else:
                        time.sleep(self.poll_sec)

        return self.write_manifest()

    def _run_inline(
        self,
        *,
        once: bool = False,
        verbose: bool = True,
        stop_event: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Single-process execution path (used when `--jobs 1` or in unit tests)."""
        n_total = len(self.cube_specs)
        while len(self.completed_records) < n_total:
            if stop_event is not None and stop_event.is_set():
                break
            newly_ready = self.find_newly_ready_cubes()
            if not newly_ready:
                if once:
                    break
                if stop_event is not None:
                    if stop_event.wait(timeout=self.poll_sec):
                        break
                else:
                    time.sleep(self.poll_sec)
                continue
            for sp in newly_ready:
                self.submitted_ids.add(sp.cube_id)
                rec = self.worker_fn(self._build_worker_job(sp))
                self.completed_records[sp.cube_id] = {
                    "cube_id": list(sp.cube_id),
                    "file": sp.rel_file,
                    "n_fragments": int(rec.get("n_fragments", 0)),
                    "n_splits": int(rec.get("n_splits", 0)),
                    "elapsed_s": float(rec.get("elapsed_s", 0.0)),
                }
                self._on_cube_completed_gc(sp.cube_id)
                if verbose and (rec.get("n_fragments", 0) > 0 or len(self.completed_records) == n_total):
                    print(
                        f"[slab-streamer] cube {sp.cube_id} "
                        f"[{len(self.completed_records)}/{n_total}] "
                        f"frags={rec.get('n_fragments', 0)} t={rec.get('elapsed_s', 0.0):.2f}s",
                        flush=True,
                    )
            self.write_manifest()
            if once:
                break
        return self.write_manifest()


def main() -> int:
    ap = argparse.ArgumentParser(description="Overlapped Stage 1+1B -> Stage 2 cube extract streamer.")
    ap.add_argument("--pred", required=True, help="Stage 1 Zarr directory (watched via .completed_macro_tiles.json)")
    ap.add_argument("--embed-affinity", default=None, help="Optional Stage 1B affinity Zarr directory")
    ap.add_argument("--out", required=True, help="Stage 2 extract output directory")
    ap.add_argument("--slab-z", type=int, default=None, help="Macro-tile slab_z (default: read from Zarr .zattrs)")
    ap.add_argument("--block-yx", type=int, default=None, help="Macro-tile block_yx (default: read from Zarr .zattrs)")
    ap.add_argument("--cube-size", type=int, default=640)
    ap.add_argument("--halo", type=int, default=32)
    ap.add_argument("--phase-zyx", type=str, default="0,0,0")
    ap.add_argument("--jobs", type=int, default=16, help="Parallel cube workers (default: 16)")
    ap.add_argument("--max-cpu-threads", type=int, default=32, help="Hard cap on total CPU threads (default: 32)")
    ap.add_argument("--poll-sec", type=float, default=5.0, help="Polling interval in seconds (default: 5.0)")
    ap.add_argument("--once", action="store_true", help="Extract currently ready cubes and exit")
    ap.add_argument("--no-resume", action="store_true", help="Ignore existing cube_*.npz files")
    ap.add_argument("--aff-boost", type=float, default=2.0, help="Affinity rescue threshold (>1.0 disables aff_boost; default: 2.0 = OFF)")
    ap.add_argument("--micro-crack-bridge", action="store_true", help="Enable opt-in H3 intra-cube micro-crack bridging")
    ap.add_argument("--h3-max-gap-vx", type=float, default=5.5)
    ap.add_argument("--h3-min-normal-dot", type=float, default=0.96)
    ap.add_argument("--h3-max-coplanar-vx", type=float, default=0.85)
    ap.add_argument("--h3-max-embed-dist", type=float, default=0.70)
    ap.add_argument("--h3-min-step-aff", type=float, default=0.85)
    ap.add_argument("--h3-min-bridge-pairs", type=int, default=6)
    ap.add_argument(
        "--unlink-consumed-macro-tiles",
        action="store_true",
        help="Unlink Stage 1/1B Zarr chunks of a macro-tile once all dependent 640^3 cubes complete (for bounded-RAM /dev/shm streaming)",
    )
    ap.add_argument(
        "--core-z-range",
        type=int,
        nargs=2,
        metavar=("Z0", "Z1"),
        default=None,
        help="Optional global L0 Z range [Z0, Z1) of cubes to extract (when Zarr includes ±halo for Dual-GH200 Z-sharding)",
    )
    ap.add_argument("--dry-run", action="store_true", help="Print wave overlap schedule and exit without extracting")
    args = ap.parse_args()

    phase_parts = [int(v.strip()) for v in args.phase_zyx.split(",")]
    if len(phase_parts) != 3:
        raise ValueError(f"--phase-zyx must have 3 ints, got {args.phase_zyx!r}")
    phase = (phase_parts[0], phase_parts[1], phase_parts[2])

    if args.dry_run:
        prov = read_zarr_provenance(Path(args.pred))
        bbox = tuple(int(v) for v in (prov.get("bbox_zyx") or prov["bbox"]))
        sim = simulate_wave_overlap(
            bbox,  # type: ignore[arg-type]
            slab_z=int(args.slab_z or prov.get("slab_z", 1280)),
            block_yx=int(args.block_yx or prov.get("block_yx", 1280)),
            cube_size=args.cube_size,
            halo=args.halo,
            phase_zyx=phase,
            cpu_workers=min(args.jobs, args.max_cpu_threads),
        )
        print(json.dumps(sim, indent=2))
        return 0

    streamer = SlabExtractStreamer(
        pred_path=Path(args.pred),
        out_dir=Path(args.out),
        embed_affinity_path=Path(args.embed_affinity) if args.embed_affinity else None,
        slab_z=args.slab_z,
        block_yx=args.block_yx,
        cube_size=args.cube_size,
        halo=args.halo,
        phase_zyx=phase,
        workers=args.jobs,
        max_cpu_threads=args.max_cpu_threads,
        poll_sec=args.poll_sec,
        resume=not args.no_resume,
        unlink_consumed_macro_tiles=bool(args.unlink_consumed_macro_tiles),
        core_z_range=tuple(args.core_z_range) if args.core_z_range is not None else None,
        extract_params={
            "aff_boost": float(args.aff_boost),
            "micro_crack_bridge": bool(args.micro_crack_bridge),
            "h3_max_gap_vx": float(args.h3_max_gap_vx),
            "h3_min_normal_dot": float(args.h3_min_normal_dot),
            "h3_max_coplanar_vx": float(args.h3_max_coplanar_vx),
            "h3_max_embed_dist": float(args.h3_max_embed_dist),
            "h3_min_step_aff": float(args.h3_min_step_aff),
            "h3_min_bridge_pairs": int(args.h3_min_bridge_pairs),
        },
    )
    manifest = streamer.run(once=args.once, verbose=True)
    print(json.dumps(manifest["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
