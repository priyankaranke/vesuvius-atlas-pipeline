"""On-demand C++17+OpenMP native accelerator loader for Stage 2 (`stage2_stitch`).

Compiles `_stage2_accel.cpp` into a versioned shared library cached beside this
file (using `fcntl.flock` so parallel `ProcessPoolExecutor` workers never race),
with automatic OpenMP detection (`-fopenmp` on Linux/GCC, single-thread fallback
on macOS Apple Clang) and clean fallback to Numba/Python if `g++` is unavailable.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

_LIB: Optional[ctypes.CDLL] = None
_LIB_LOAD_ATTEMPTED: bool = False
_LIB_HAS_OPENMP: bool = False


def _compile_or_load_lib() -> Optional[ctypes.CDLL]:
    global _LIB, _LIB_LOAD_ATTEMPTED, _LIB_HAS_OPENMP
    if _LIB_LOAD_ATTEMPTED:
        return _LIB
    _LIB_LOAD_ATTEMPTED = True

    if os.environ.get("STAGE2_DISABLE_CPP_ACCEL", "0") == "1":
        return None

    here = Path(__file__).resolve().parent
    src = here / "_stage2_accel.cpp"
    if not src.exists():
        return None

    cxx = shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        return None

    cache_dir = here / "__pycache__"
    cache_dir.mkdir(parents=True, exist_ok=True)
    src_hash = hashlib.sha256(src.read_bytes()).hexdigest()[:12]
    arch = platform.machine().lower()
    sys_name = platform.system().lower()
    ext = ".dylib" if sys_name == "darwin" else ".so"
    so_path = cache_dir / f"_stage2_accel_{sys_name}_{arch}_{src_hash}{ext}"
    lock_path = cache_dir / f"._stage2_accel_{sys_name}_{arch}_{src_hash}.lock"

    def _build() -> bool:
        nonlocal so_path
        tmp_out = cache_dir / f".tmp_{os.getpid()}_{so_path.name}"
        base_flags = [cxx, "-O3", "-std=c++17", "-shared", "-fPIC", "-ffp-contract=off"]
        # Use native tuning on Linux ARM64/x86_64 where safe
        if sys_name == "linux":
            base_flags.append("-march=native")
        # Try with OpenMP first (Linux GCC), fallback without OpenMP (Apple Clang)
        for try_omp in (True, False):
            cmd = list(base_flags)
            if try_omp:
                cmd.append("-fopenmp")
            cmd.extend([str(src), "-o", str(tmp_out)])
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode == 0 and tmp_out.exists():
                os.replace(tmp_out, so_path)
                return try_omp
            if tmp_out.exists():
                try:
                    tmp_out.unlink()
                except OSError:
                    pass
        return False

    try:
        if not so_path.exists():
            try:
                import fcntl
                with open(lock_path, "w") as lf:
                    fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
                    if not so_path.exists():
                        _LIB_HAS_OPENMP = _build()
                    fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
            except Exception:
                if not so_path.exists():
                    _LIB_HAS_OPENMP = _build()
        else:
            _LIB_HAS_OPENMP = (sys_name == "linux")

        if not so_path.exists():
            return None

        lib = ctypes.CDLL(str(so_path))
        _configure_signatures(lib)
        _LIB = lib
        return lib
    except Exception:
        return None


def _configure_signatures(lib: ctypes.CDLL) -> None:
    c_i8p = ctypes.POINTER(ctypes.c_int8)
    c_u8p = ctypes.POINTER(ctypes.c_uint8)
    c_i16p = ctypes.POINTER(ctypes.c_int16)
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_i64p = ctypes.POINTER(ctypes.c_int64)
    c_u64p = ctypes.POINTER(ctypes.c_uint64)
    c_f32p = ctypes.POINTER(ctypes.c_float)
    c_f64p = ctypes.POINTER(ctypes.c_double)
    c_voidp = ctypes.c_void_p

    lib.nms_pass1_compact.argtypes = [
        c_u8p, c_i8p,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int32, ctypes.c_int32, c_i64p,
    ]
    lib.nms_pass1_compact.restype = c_voidp

    lib.nms_pass2_scatter_and_free.argtypes = [
        c_voidp, c_u8p, c_i8p,
        c_i32p, c_u64p, ctypes.c_int64,
        c_i16p, c_f32p, c_f32p, c_u8p,
        ctypes.c_int32,
    ]
    lib.nms_pass2_scatter_and_free.restype = None

    lib.nms_free_handle.argtypes = [c_voidp]
    lib.nms_free_handle.restype = None

    lib.microblock_coplanar_cc.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        c_i16p, c_f32p, c_f32p, c_u8p,
        ctypes.c_int32, ctypes.c_int32,
        ctypes.c_double, ctypes.c_double,
        ctypes.c_int32,
        c_u8p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        c_i8p, c_i8p,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_double,
        ctypes.c_int32,
        c_i32p, c_i32p,
    ]
    lib.microblock_coplanar_cc.restype = None

    lib.detect_self_stacking.argtypes = [
        c_i32p, c_u64p,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int64,
        c_f32p, c_f32p, c_i32p, c_i32p,
        ctypes.c_int32, ctypes.c_int32,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int32, c_i32p,
    ]
    lib.detect_self_stacking.restype = None

    lib.conflict_aware_uf.argtypes = [
        ctypes.c_int32,
        c_i32p, c_i32p, c_f32p, ctypes.c_int64,
        c_i32p, c_i32p, ctypes.c_int64,
        c_f32p,
        c_i32p, c_u8p, c_i32p,
    ]
    lib.conflict_aware_uf.restype = None

    lib.split_flagged_micro_components.argtypes = [
        ctypes.c_int64,
        c_i16p, c_f32p, c_f32p, c_u8p,
        c_i32p, ctypes.c_int32,
        c_i32p, ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_double, ctypes.c_double,
        c_u8p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        c_i8p, c_i8p,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int32,
        c_i32p,
    ]
    lib.split_flagged_micro_components.restype = ctypes.c_int32

    lib.extract_superpatch_boundary_edges_agg.argtypes = [
        c_i32p,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int64,
        c_i16p, c_f32p, c_f32p, c_u8p,
        c_i32p, ctypes.c_int32,
        ctypes.c_double, ctypes.c_double,
        c_u8p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        c_i8p, c_i8p,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_double,
        ctypes.c_int32,
        c_i64p,
    ]
    lib.extract_superpatch_boundary_edges_agg.restype = c_voidp

    lib.copy_and_free_superpatch_edges.argtypes = [
        c_voidp, c_i32p, c_i32p, c_f32p, c_f32p, c_f32p, c_f32p,
    ]
    lib.copy_and_free_superpatch_edges.restype = None

    lib.extract_superpatch_conflicts_agg.argtypes = [
        c_i32p, c_u64p,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int64,
        c_f32p, c_f32p, c_i32p, ctypes.c_int32,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int32, ctypes.c_int32,
        c_i64p,
    ]
    lib.extract_superpatch_conflicts_agg.restype = c_voidp

    lib.copy_and_free_superpatch_conflicts.argtypes = [
        c_voidp, c_i32p, c_i32p, c_i64p,
    ]
    lib.copy_and_free_superpatch_conflicts.restype = None

    lib.rescue_orphan_superpatches.argtypes = [
        ctypes.c_int32, c_i32p, c_i32p, c_u8p,
        c_i32p, c_i32p, c_f32p, c_f32p, c_f32p, c_f32p, ctypes.c_int64,
        c_i32p, c_i32p, ctypes.c_int64,
        ctypes.c_int32, ctypes.c_double, ctypes.c_int32, ctypes.c_int32,
    ]
    lib.rescue_orphan_superpatches.restype = ctypes.c_int32

    lib.compute_cannot_link_pairs.argtypes = [
        c_i32p, c_u64p,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int64,
        c_f32p, c_f32p, c_i32p, ctypes.c_int32,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int32, ctypes.c_int32,
        c_i32p,
    ]
    lib.compute_cannot_link_pairs.restype = None

    lib.group_voxels_by_frag_id.argtypes = [
        ctypes.c_int64, c_i32p, ctypes.c_int32,
        c_i32p, c_i64p, c_i64p,
    ]
    lib.group_voxels_by_frag_id.restype = None

    lib.solve_poisson_csr_pcg.argtypes = [
        ctypes.c_int32, c_i32p, c_i32p, c_f64p, c_f64p, c_f64p, c_f64p,
        ctypes.c_double, ctypes.c_int32, c_f64p,
    ]
    lib.solve_poisson_csr_pcg.restype = ctypes.c_int32

    lib.write_obj_chunk_native.argtypes = [
        ctypes.c_char_p, ctypes.c_int32, ctypes.c_char_p,
        c_f32p, ctypes.c_int64, c_f32p, c_i32p, ctypes.c_int64,
        ctypes.c_int32, ctypes.c_int32,
        ctypes.c_float, ctypes.c_float, ctypes.c_float,
    ]
    lib.write_obj_chunk_native.restype = ctypes.c_int32

    c_u16p = ctypes.POINTER(ctypes.c_uint16)
    lib.compute_surface_area_vx2_native.argtypes = [c_i16p, c_f32p, ctypes.c_int64]
    lib.compute_surface_area_vx2_native.restype = ctypes.c_double

    lib.voxel_bin_points_native.argtypes = [
        c_f32p, c_f32p, c_u8p, ctypes.c_int64, ctypes.c_int32, c_i64p,
    ]
    lib.voxel_bin_points_native.restype = c_voidp

    lib.copy_and_free_voxel_bin.argtypes = [
        c_voidp, c_f32p, c_f32p, c_u8p, c_u16p,
    ]
    lib.copy_and_free_voxel_bin.restype = None

    lib.radix_argsort_u64_native.argtypes = [c_u64p, ctypes.c_int64, c_i32p]
    lib.radix_argsort_u64_native.restype = None


def is_available() -> bool:
    return _compile_or_load_lib() is not None


def _ptr(arr: np.ndarray, ctype):
    if arr.size == 0:
        return ctypes.POINTER(ctype)()
    return arr.ctypes.data_as(ctypes.POINTER(ctype))


# ---------------------------------------------------------------------------
# High-Level Python Wrappers
# ---------------------------------------------------------------------------


def nms_extract_cpp(
    band: np.ndarray,
    normal: np.ndarray,
    thr_u8: int,
    min_voxels: int,
    n_threads: int = 0,
) -> Tuple[int, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """Run fused C++ NMS Pass 1 + Pass 2, returning `(total_n, ridge_idx, occ_bits, zyx, pos_xyz, nrm_xyz, bval)`."""
    lib = _compile_or_load_lib()
    assert lib is not None
    band_c = np.ascontiguousarray(band, dtype=np.uint8)
    nrm_c = np.ascontiguousarray(normal, dtype=np.int8)
    D, H, W = band_c.shape
    total_n_c = ctypes.c_int64(0)
    handle = lib.nms_pass1_compact(
        _ptr(band_c, ctypes.c_uint8),
        _ptr(nrm_c, ctypes.c_int8),
        D, H, W,
        int(thr_u8), int(n_threads),
        ctypes.byref(total_n_c),
    )
    total_n = int(total_n_c.value)
    if total_n < min_voxels:
        lib.nms_free_handle(handle)
        return total_n, None, None, None, None, None, None

    W_words = (W + 63) // 64
    ridge_idx = np.empty((D, H, W), dtype=np.int32)
    occ_bits = np.empty((D, H, W_words), dtype=np.uint64)
    zyx = np.empty((total_n, 3), dtype=np.int16)
    pos_xyz = np.empty((total_n, 3), dtype=np.float32)
    nrm_xyz = np.empty((total_n, 3), dtype=np.float32)
    bval = np.empty(total_n, dtype=np.uint8)

    lib.nms_pass2_scatter_and_free(
        handle,
        _ptr(band_c, ctypes.c_uint8),
        _ptr(nrm_c, ctypes.c_int8),
        _ptr(ridge_idx, ctypes.c_int32),
        _ptr(occ_bits, ctypes.c_uint64),
        W_words,
        _ptr(zyx, ctypes.c_int16),
        _ptr(pos_xyz, ctypes.c_float),
        _ptr(nrm_xyz, ctypes.c_float),
        _ptr(bval, ctypes.c_uint8),
        int(n_threads),
    )
    return total_n, ridge_idx, occ_bits, zyx, pos_xyz, nrm_xyz, bval


def microblock_coplanar_cc_cpp(
    D: int, H: int, W: int,
    zyx: np.ndarray,
    pos_xyz: np.ndarray,
    nrm_xyz: np.ndarray,
    bval: np.ndarray,
    seed_thr_u8: int,
    min_seed_voxels: int,
    cos_thr: float,
    coplanar_thr: float,
    micro_size: int,
    aff_u8: np.ndarray,
    lut_ch: np.ndarray,
    lut_src: np.ndarray,
    off_z: int, off_y: int, off_x: int,
    sz0: int, sy0: int, sx0: int,
    aff_min_cc: float,
    n_threads: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    lib = _compile_or_load_lib()
    assert lib is not None
    N = zyx.shape[0]
    comp_id = np.empty(N, dtype=np.int32)
    n_comp_c = ctypes.c_int32(0)
    aff_c = np.ascontiguousarray(aff_u8, dtype=np.uint8)
    aC, aD, aH, aW = aff_c.shape if aff_c.ndim == 4 else (0, 0, 0, 0)
    lut_ch_c = np.ascontiguousarray(lut_ch, dtype=np.int8)
    lut_src_c = np.ascontiguousarray(lut_src, dtype=np.int8)

    lib.microblock_coplanar_cc(
        N, D, H, W,
        _ptr(zyx, ctypes.c_int16),
        _ptr(pos_xyz, ctypes.c_float),
        _ptr(nrm_xyz, ctypes.c_float),
        _ptr(bval, ctypes.c_uint8),
        int(seed_thr_u8), int(min_seed_voxels),
        float(cos_thr), float(coplanar_thr),
        int(micro_size),
        _ptr(aff_c, ctypes.c_uint8), aC, aD, aH, aW,
        _ptr(lut_ch_c, ctypes.c_int8), _ptr(lut_src_c, ctypes.c_int8),
        int(off_z), int(off_y), int(off_x),
        int(sz0), int(sy0), int(sx0),
        float(aff_min_cc),
        int(n_threads),
        _ptr(comp_id, ctypes.c_int32),
        ctypes.byref(n_comp_c),
    )
    n_comp = int(n_comp_c.value)
    if n_comp == 0:
        return comp_id, np.zeros(0, dtype=np.int32)
    counts = np.bincount(comp_id[comp_id >= 0], minlength=n_comp).astype(np.int32)
    return comp_id, counts


def detect_self_stacking_cpp(
    ridge_idx: np.ndarray,
    occ_bits: np.ndarray,
    pos_xyz: np.ndarray,
    nrm_xyz: np.ndarray,
    comp_id: np.ndarray,
    comp_counts: np.ndarray,
    min_voxels: int,
    t_min: float = 2.5,
    t_max: float = 10.0,
    lat_max: float = 2.0,
    min_cos: float = 0.70,
    n_threads: int = 0,
) -> np.ndarray:
    lib = _compile_or_load_lib()
    assert lib is not None
    D, H, W = ridge_idx.shape
    W_words = occ_bits.shape[2]
    N = pos_xyz.shape[0]
    n_comp = comp_counts.shape[0]
    out_hits = np.empty(n_comp, dtype=np.int32)
    lib.detect_self_stacking(
        _ptr(ridge_idx, ctypes.c_int32),
        _ptr(occ_bits, ctypes.c_uint64),
        D, H, W, W_words, N,
        _ptr(pos_xyz, ctypes.c_float),
        _ptr(nrm_xyz, ctypes.c_float),
        _ptr(comp_id, ctypes.c_int32),
        _ptr(comp_counts, ctypes.c_int32),
        n_comp, int(min_voxels),
        float(t_min), float(t_max), float(lat_max), float(min_cos),
        int(n_threads),
        _ptr(out_hits, ctypes.c_int32),
    )
    return out_hits


def conflict_aware_uf_cpp(
    n_nodes: int,
    eu: np.ndarray,
    ev: np.ndarray,
    ew: np.ndarray,
    cu: np.ndarray,
    cv: np.ndarray,
    edot: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    lib = _compile_or_load_lib()
    assert lib is not None
    if n_nodes == 0:
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.uint8)
    eu_c = np.ascontiguousarray(eu, dtype=np.int32)
    ev_c = np.ascontiguousarray(ev, dtype=np.int32)
    ew_c = np.ascontiguousarray(ew, dtype=np.float32)
    cu_c = np.ascontiguousarray(cu, dtype=np.int32)
    cv_c = np.ascontiguousarray(cv, dtype=np.int32)
    edot_c = np.ascontiguousarray(edot, dtype=np.float32) if edot is not None else None
    edot_ptr = _ptr(edot_c, ctypes.c_float) if edot_c is not None else ctypes.POINTER(ctypes.c_float)()

    labels = np.empty(n_nodes, dtype=np.int32)
    out_par = np.empty(n_nodes, dtype=np.uint8)
    n_comps_c = ctypes.c_int32(0)
    lib.conflict_aware_uf(
        int(n_nodes),
        _ptr(eu_c, ctypes.c_int32),
        _ptr(ev_c, ctypes.c_int32),
        _ptr(ew_c, ctypes.c_float),
        len(eu_c),
        _ptr(cu_c, ctypes.c_int32),
        _ptr(cv_c, ctypes.c_int32),
        len(cu_c),
        edot_ptr,
        _ptr(labels, ctypes.c_int32),
        _ptr(out_par, ctypes.c_uint8),
        ctypes.byref(n_comps_c),
    )
    return labels, out_par


def split_flagged_micro_components_cpp(
    zyx: np.ndarray,
    pos_xyz: np.ndarray,
    nrm_xyz: np.ndarray,
    bval: np.ndarray,
    patch_id: np.ndarray,
    cur_n_patches: int,
    flagged: np.ndarray,
    micro_min_split: int,
    cos_thr: float,
    coplanar_thr: float,
    aff_u8: np.ndarray,
    lut_ch: np.ndarray,
    lut_src: np.ndarray,
    off_z: int, off_y: int, off_x: int,
    sz0: int, sy0: int, sx0: int,
    aff_min_cc: float = 0.35,
    t_min: float = 2.5,
    t_max: float = 10.0,
    lat_max: float = 2.0,
    n_threads: int = 0,
) -> Tuple[int, int]:
    """Split all flagged micro-components in parallel C++. Returns `(splits_this_pass, next_pid)`."""
    lib = _compile_or_load_lib()
    assert lib is not None
    flagged_c = np.ascontiguousarray(flagged, dtype=np.int32)
    aff_c = np.ascontiguousarray(aff_u8, dtype=np.uint8)
    aC, aD, aH, aW = aff_c.shape if aff_c.ndim == 4 else (0, 0, 0, 0)
    lut_ch_c = np.ascontiguousarray(lut_ch, dtype=np.int8)
    lut_src_c = np.ascontiguousarray(lut_src, dtype=np.int8)
    next_pid_c = ctypes.c_int32(cur_n_patches)
    n_splits = lib.split_flagged_micro_components(
        zyx.shape[0],
        _ptr(zyx, ctypes.c_int16),
        _ptr(pos_xyz, ctypes.c_float),
        _ptr(nrm_xyz, ctypes.c_float),
        _ptr(bval, ctypes.c_uint8),
        _ptr(patch_id, ctypes.c_int32),
        int(cur_n_patches),
        _ptr(flagged_c, ctypes.c_int32),
        len(flagged_c),
        int(micro_min_split),
        float(cos_thr), float(coplanar_thr),
        _ptr(aff_c, ctypes.c_uint8), aC, aD, aH, aW,
        _ptr(lut_ch_c, ctypes.c_int8), _ptr(lut_src_c, ctypes.c_int8),
        int(off_z), int(off_y), int(off_x),
        int(sz0), int(sy0), int(sx0),
        float(aff_min_cc),
        float(t_min), float(t_max), float(lat_max),
        int(n_threads),
        ctypes.byref(next_pid_c),
    )
    return int(n_splits), int(next_pid_c.value)


def extract_superpatch_boundary_edges_agg_cpp(
    ridge_idx: np.ndarray,
    zyx: np.ndarray,
    pos_xyz: np.ndarray,
    nrm_xyz: np.ndarray,
    bval: np.ndarray,
    patch_id: np.ndarray,
    n_patches: int,
    cos_thr: float,
    coplanar_thr: float,
    aff_u8: np.ndarray,
    lut_ch: np.ndarray,
    lut_src: np.ndarray,
    off_z: int, off_y: int, off_x: int,
    sz0: int, sy0: int, sx0: int,
    aff_min_cc: float,
    n_threads: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    lib = _compile_or_load_lib()
    assert lib is not None
    D, H, W = ridge_idx.shape
    aff_c = np.ascontiguousarray(aff_u8, dtype=np.uint8)
    aC, aD, aH, aW = aff_c.shape if aff_c.ndim == 4 else (0, 0, 0, 0)
    lut_ch_c = np.ascontiguousarray(lut_ch, dtype=np.int8)
    lut_src_c = np.ascontiguousarray(lut_src, dtype=np.int8)
    n_uniq_c = ctypes.c_int64(0)
    handle = lib.extract_superpatch_boundary_edges_agg(
        _ptr(ridge_idx, ctypes.c_int32),
        D, H, W, zyx.shape[0],
        _ptr(zyx, ctypes.c_int16),
        _ptr(pos_xyz, ctypes.c_float),
        _ptr(nrm_xyz, ctypes.c_float),
        _ptr(bval, ctypes.c_uint8),
        _ptr(patch_id, ctypes.c_int32),
        int(n_patches),
        float(cos_thr), float(coplanar_thr),
        _ptr(aff_c, ctypes.c_uint8), aC, aD, aH, aW,
        _ptr(lut_ch_c, ctypes.c_int8), _ptr(lut_src_c, ctypes.c_int8),
        int(off_z), int(off_y), int(off_x),
        int(sz0), int(sy0), int(sx0),
        float(aff_min_cc),
        int(n_threads),
        ctypes.byref(n_uniq_c),
    )
    n_uniq = int(n_uniq_c.value)
    sp_u = np.empty(n_uniq, dtype=np.int32)
    sp_v = np.empty(n_uniq, dtype=np.int32)
    ecounts = np.empty(n_uniq, dtype=np.float32)
    sum_q = np.empty(n_uniq, dtype=np.float32)
    sum_d = np.empty(n_uniq, dtype=np.float32)
    sum_a = np.empty(n_uniq, dtype=np.float32)
    lib.copy_and_free_superpatch_edges(
        handle,
        _ptr(sp_u, ctypes.c_int32),
        _ptr(sp_v, ctypes.c_int32),
        _ptr(ecounts, ctypes.c_float),
        _ptr(sum_q, ctypes.c_float),
        _ptr(sum_d, ctypes.c_float),
        _ptr(sum_a, ctypes.c_float),
    )
    return sp_u, sp_v, ecounts, sum_q, sum_d, sum_a


def extract_superpatch_conflicts_agg_cpp(
    ridge_idx: np.ndarray,
    occ_bits: np.ndarray,
    pos_xyz: np.ndarray,
    nrm_xyz: np.ndarray,
    patch_id: np.ndarray,
    n_patches: int,
    t_min: float = 2.2,
    t_max: float = 14.0,
    lat_max: float = 2.0,
    min_cos: float = 0.70,
    stride: int = 2,
    n_threads: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    lib = _compile_or_load_lib()
    assert lib is not None
    D, H, W = ridge_idx.shape
    W_words = occ_bits.shape[2]
    n_uniq_c = ctypes.c_int64(0)
    handle = lib.extract_superpatch_conflicts_agg(
        _ptr(ridge_idx, ctypes.c_int32),
        _ptr(occ_bits, ctypes.c_uint64),
        D, H, W, W_words, pos_xyz.shape[0],
        _ptr(pos_xyz, ctypes.c_float),
        _ptr(nrm_xyz, ctypes.c_float),
        _ptr(patch_id, ctypes.c_int32),
        int(n_patches),
        float(t_min), float(t_max), float(lat_max), float(min_cos),
        int(stride), int(n_threads),
        ctypes.byref(n_uniq_c),
    )
    n_uniq = int(n_uniq_c.value)
    cu = np.empty(n_uniq, dtype=np.int32)
    cv = np.empty(n_uniq, dtype=np.int32)
    cnts = np.empty(n_uniq, dtype=np.int64)
    lib.copy_and_free_superpatch_conflicts(
        handle,
        _ptr(cu, ctypes.c_int32),
        _ptr(cv, ctypes.c_int32),
        _ptr(cnts, ctypes.c_int64),
    )
    return cu, cv, cnts


def rescue_orphan_superpatches_cpp(
    n_patches: int,
    p_sizes: np.ndarray,
    patch_to_comp: np.ndarray,
    patch_flip: np.ndarray,
    sp_u_all: np.ndarray,
    sp_v_all: np.ndarray,
    ecounts_all: np.ndarray,
    sum_q_all: np.ndarray,
    sum_d_all: np.ndarray,
    sum_a_all: np.ndarray,
    sp_cu: np.ndarray,
    sp_cv: np.ndarray,
    has_aff: bool,
    aff_min_sp: float,
    min_rescue_contacts: int = 8,
    max_orphan_voxels: int = 12000,
) -> int:
    lib = _compile_or_load_lib()
    assert lib is not None
    if n_patches <= 1 or len(sp_u_all) == 0:
        return 0
    return int(lib.rescue_orphan_superpatches(
        int(n_patches),
        _ptr(np.ascontiguousarray(p_sizes, dtype=np.int32), ctypes.c_int32),
        _ptr(patch_to_comp, ctypes.c_int32),
        _ptr(patch_flip, ctypes.c_uint8),
        _ptr(np.ascontiguousarray(sp_u_all, dtype=np.int32), ctypes.c_int32),
        _ptr(np.ascontiguousarray(sp_v_all, dtype=np.int32), ctypes.c_int32),
        _ptr(np.ascontiguousarray(ecounts_all, dtype=np.float32), ctypes.c_float),
        _ptr(np.ascontiguousarray(sum_q_all, dtype=np.float32), ctypes.c_float),
        _ptr(np.ascontiguousarray(sum_d_all, dtype=np.float32), ctypes.c_float),
        _ptr(np.ascontiguousarray(sum_a_all, dtype=np.float32), ctypes.c_float),
        len(sp_u_all),
        _ptr(np.ascontiguousarray(sp_cu, dtype=np.int32), ctypes.c_int32),
        _ptr(np.ascontiguousarray(sp_cv, dtype=np.int32), ctypes.c_int32),
        len(sp_cu),
        1 if has_aff else 0,
        float(aff_min_sp),
        int(min_rescue_contacts),
        int(max_orphan_voxels),
    ))


def compute_cannot_link_pairs_cpp(
    ridge_idx: np.ndarray,
    occ_bits: np.ndarray,
    pos_xyz: np.ndarray,
    nrm_xyz: np.ndarray,
    frag_id: np.ndarray,
    n_frags: int,
    t_min: float = 2.0,
    t_max: float = 48.0,
    lat_max: float = 3.0,
    min_cos: float = 0.70,
    stride: int = 4,
    n_threads: int = 0,
) -> np.ndarray:
    lib = _compile_or_load_lib()
    assert lib is not None
    D, H, W = ridge_idx.shape
    W_words = occ_bits.shape[2]
    hits = np.empty((n_frags, n_frags), dtype=np.int32)
    lib.compute_cannot_link_pairs(
        _ptr(ridge_idx, ctypes.c_int32),
        _ptr(occ_bits, ctypes.c_uint64),
        D, H, W, W_words, pos_xyz.shape[0],
        _ptr(pos_xyz, ctypes.c_float),
        _ptr(nrm_xyz, ctypes.c_float),
        _ptr(frag_id, ctypes.c_int32),
        int(n_frags),
        float(t_min), float(t_max), float(lat_max), float(min_cos),
        int(stride), int(n_threads),
        _ptr(hits, ctypes.c_int32),
    )
    return hits


def group_voxels_by_frag_id_cpp(
    frag_id: np.ndarray,
    n_frags: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    lib = _compile_or_load_lib()
    assert lib is not None
    n_keep = int(np.count_nonzero(frag_id >= 0))
    keep_idx = np.empty(n_keep, dtype=np.int32)
    starts = np.empty(n_frags, dtype=np.int64)
    ends = np.empty(n_frags, dtype=np.int64)
    lib.group_voxels_by_frag_id(
        frag_id.shape[0],
        _ptr(frag_id, ctypes.c_int32),
        int(n_frags),
        _ptr(keep_idx, ctypes.c_int32),
        _ptr(starts, ctypes.c_int64),
        _ptr(ends, ctypes.c_int64),
    )
    return keep_idx, starts, ends


def solve_poisson_csr_pcg_cpp(
    indptr: np.ndarray,
    nbrs: np.ndarray,
    edge_w: np.ndarray,
    diag: np.ndarray,
    rhs: np.ndarray,
    x0: np.ndarray,
    rtol: float = 3e-4,
    maxiter: int = 250,
) -> np.ndarray:
    lib = _compile_or_load_lib()
    assert lib is not None
    K = len(diag)
    indptr_c = np.ascontiguousarray(indptr, dtype=np.int32)
    nbrs_c = np.ascontiguousarray(nbrs, dtype=np.int32)
    ew_c = np.ascontiguousarray(edge_w, dtype=np.float64)
    diag_c = np.ascontiguousarray(diag, dtype=np.float64)
    rhs_c = np.ascontiguousarray(rhs, dtype=np.float64)
    x0_c = np.ascontiguousarray(x0, dtype=np.float64)
    out_x = np.empty(K, dtype=np.float64)
    lib.solve_poisson_csr_pcg(
        int(K),
        _ptr(indptr_c, ctypes.c_int32),
        _ptr(nbrs_c, ctypes.c_int32),
        _ptr(ew_c, ctypes.c_double),
        _ptr(diag_c, ctypes.c_double),
        _ptr(rhs_c, ctypes.c_double),
        _ptr(x0_c, ctypes.c_double),
        float(rtol),
        int(maxiter),
        _ptr(out_x, ctypes.c_double),
    )
    return out_x


def write_obj_chunk_cpp(
    path: str | Path,
    append_mode: bool,
    header_str: str,
    verts: np.ndarray,
    v_nrms: np.ndarray,
    faces: np.ndarray,
    v_offset: int,
    color_rgb: Optional[Tuple[int, int, int]] = None,
) -> bool:
    lib = _compile_or_load_lib()
    if lib is None:
        return False
    v_c = np.ascontiguousarray(verts, dtype=np.float32)
    n_c = np.ascontiguousarray(v_nrms, dtype=np.float32)
    f_c = np.ascontiguousarray(faces, dtype=np.int32)
    has_col = 1 if color_rgb is not None else 0
    r, g, b = (color_rgb[0] / 255.0, color_rgb[1] / 255.0, color_rgb[2] / 255.0) if color_rgb is not None else (0.0, 0.0, 0.0)
    rc = lib.write_obj_chunk_native(
        str(path).encode("utf-8"),
        1 if append_mode else 0,
        header_str.encode("utf-8"),
        _ptr(v_c, ctypes.c_float), len(v_c),
        _ptr(n_c, ctypes.c_float),
        _ptr(f_c, ctypes.c_int32), len(f_c),
        int(v_offset), has_col,
        float(r), float(g), float(b),
    )
    return rc == 0


def compute_surface_area_vx2_cpp(zyx: np.ndarray, nrm_xyz: np.ndarray) -> float:
    lib = _compile_or_load_lib()
    assert lib is not None
    if len(zyx) == 0:
        return 0.0
    z_c = np.ascontiguousarray(zyx, dtype=np.int16)
    n_c = np.ascontiguousarray(nrm_xyz, dtype=np.float32)
    return float(lib.compute_surface_area_vx2_native(
        _ptr(z_c, ctypes.c_int16), _ptr(n_c, ctypes.c_float), len(z_c)
    ))


def voxel_bin_points_cpp(
    pos_xyz: np.ndarray,
    nrm_xyz: np.ndarray,
    bval: np.ndarray,
    bin_size: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    lib = _compile_or_load_lib()
    assert lib is not None
    p_c = np.ascontiguousarray(pos_xyz, dtype=np.float32)
    n_c = np.ascontiguousarray(nrm_xyz, dtype=np.float32)
    b_c = np.ascontiguousarray(bval, dtype=np.uint8)
    n_out_c = ctypes.c_int64(0)
    handle = lib.voxel_bin_points_native(
        _ptr(p_c, ctypes.c_float),
        _ptr(n_c, ctypes.c_float),
        _ptr(b_c, ctypes.c_uint8),
        len(p_c),
        int(bin_size),
        ctypes.byref(n_out_c),
    )
    n_out = int(n_out_c.value)
    out_pos = np.empty((n_out, 3), dtype=np.float32)
    out_nrm = np.empty((n_out, 3), dtype=np.float32)
    out_bv = np.empty(n_out, dtype=np.uint8)
    out_wt = np.empty(n_out, dtype=np.uint16)
    lib.copy_and_free_voxel_bin(
        handle,
        _ptr(out_pos, ctypes.c_float),
        _ptr(out_nrm, ctypes.c_float),
        _ptr(out_bv, ctypes.c_uint8),
        _ptr(out_wt, ctypes.c_uint16),
    )
    return out_pos, out_nrm, out_bv, out_wt


def radix_argsort_u64_cpp(keys: np.ndarray) -> np.ndarray:
    lib = _compile_or_load_lib()
    assert lib is not None
    k_c = np.ascontiguousarray(keys, dtype=np.uint64)
    out = np.empty(len(k_c), dtype=np.int32)
    lib.radix_argsort_u64_native(_ptr(k_c, ctypes.c_uint64), len(k_c), _ptr(out, ctypes.c_int32))
    return out
