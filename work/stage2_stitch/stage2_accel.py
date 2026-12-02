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
        c_i16p, c_f32p, c_f32p, c_i32p, c_i32p,
        ctypes.c_int32, ctypes.c_int32,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int32, c_i32p,
    ]
    lib.detect_self_stacking.restype = None

    lib.detect_self_stacking_flagged.argtypes = [
        c_i32p, c_u64p,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int64,
        c_i16p, c_f32p, c_f32p, c_i32p, c_i32p,
        ctypes.c_int32, ctypes.c_int32,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int32, c_u8p,
        ctypes.c_int32, c_i32p,
    ]
    lib.detect_self_stacking_flagged.restype = None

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

    lib.match_shared_face_native.argtypes = [
        ctypes.c_int32, c_i32p, c_f32p, c_i8p, c_u16p,
        ctypes.c_int32, c_i32p, c_f32p, c_i8p, c_u16p,
        ctypes.c_double, ctypes.c_double, ctypes.c_int32, ctypes.c_double, ctypes.c_double,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_double, ctypes.c_int32, ctypes.c_int32,
        c_i32p, c_i32p, c_i32p,
    ]
    lib.match_shared_face_native.restype = c_voidp

    lib.copy_and_free_face_matches.argtypes = [
        c_voidp,
        c_i32p, c_i32p, c_f64p, c_f32p, c_f32p, c_f32p, c_f32p,
        c_i32p, c_f32p, c_i8p, c_u8p, c_i32p, c_i32p,
        c_i32p, c_i32p, c_i32p, c_i32p,
    ]
    lib.copy_and_free_face_matches.restype = None

    lib.stitch_global_uf_native.argtypes = [
        ctypes.c_int32, c_i32p,
        ctypes.c_int32, c_i32p, c_i32p, c_u8p,
        c_i32p, c_i32p,
        c_i32p, c_i32p,
        c_i32p, c_i32p,
        c_u8p, c_i32p,
    ]
    lib.stitch_global_uf_native.restype = None

    lib.smooth_normals_and_build_graph_native.argtypes = [
        ctypes.c_int32, c_f32p, c_f32p,
        ctypes.c_double, ctypes.c_double, ctypes.c_int32,
        c_f32p, c_i32p, c_i64p,
    ]
    lib.smooth_normals_and_build_graph_native.restype = c_voidp

    lib.uf_connected_components_native.argtypes = [
        ctypes.c_int32, ctypes.c_int64, c_i32p, c_i32p, c_i32p,
    ]
    lib.uf_connected_components_native.restype = None

    lib.smooth_normals_from_knn_native.argtypes = [
        ctypes.c_int32, ctypes.c_int32, c_f32p, c_f32p, c_f64p, c_i64p,
        ctypes.c_double, ctypes.c_double,
        c_f32p, c_i32p, c_i64p,
    ]
    lib.smooth_normals_from_knn_native.restype = c_voidp

    lib.cluster_oriented_points_native.argtypes = [
        ctypes.c_int64, c_f32p, c_f32p, c_i32p, ctypes.c_double, c_i64p,
    ]
    lib.cluster_oriented_points_native.restype = c_voidp

    lib.copy_and_free_cluster_oriented.argtypes = [
        c_voidp, c_f32p, c_f32p, c_i32p,
    ]
    lib.copy_and_free_cluster_oriented.restype = None

    lib.copy_and_free_graph_edges.argtypes = [c_voidp, c_i32p, c_i32p]
    lib.copy_and_free_graph_edges.restype = None

    lib.build_undirected_csr_native.argtypes = [
        ctypes.c_int32, ctypes.c_int64,
        c_i32p, c_i32p, c_f64p, c_f64p, c_f64p, ctypes.c_int32,
        c_i32p, c_i32p, c_f64p, c_f64p, c_f64p, c_i32p,
    ]
    lib.build_undirected_csr_native.restype = None

    lib.propagate_tu_native.argtypes = [
        ctypes.c_int32, c_i32p, c_i32p, c_f32p, c_f64p, c_u8p,
    ]
    lib.propagate_tu_native.restype = None

    lib.bfs_init_uv_native.argtypes = [
        ctypes.c_int32, c_i32p, c_i32p, c_f64p, c_f64p,
        ctypes.c_int32, c_f64p, c_f64p,
    ]
    lib.bfs_init_uv_native.restype = None

    lib.interp_uv_grid_native.argtypes = [
        ctypes.c_int32, c_f32p, c_f32p, c_f32p, c_f32p, c_i32p,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int32, ctypes.c_int32,
        c_f32p, c_f32p, c_i32p,
    ]
    lib.interp_uv_grid_native.restype = ctypes.c_int32

    lib.parabolic_snap_batch_native.argtypes = [
        c_u8p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, c_f32p, c_f32p,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int32,
        c_f32p,
    ]
    lib.parabolic_snap_batch_native.restype = None

    lib.smooth_seam_band_iters_native.argtypes = [
        ctypes.c_int32, ctypes.c_int32,
        c_f32p, c_f32p, c_f32p, c_u8p, c_f32p,
        ctypes.c_int32, c_i32p, c_i32p,
        ctypes.c_int32, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ]
    lib.smooth_seam_band_iters_native.restype = None

    lib.rasterize_triangles_native.argtypes = [
        ctypes.c_int32, ctypes.c_int32,
        c_f32p, c_f32p, c_f32p,
        ctypes.c_int64, c_i32p, c_u8p, c_u8p, c_f32p,
    ]
    lib.rasterize_triangles_native.restype = None

    lib.write_feuilles_manifest_native.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p, ctypes.c_int64,
        ctypes.c_char_p, ctypes.c_int64,
        ctypes.c_int32, c_u8p, c_i32p,
        ctypes.c_char_p, c_i64p,
        c_i32p, c_i32p, c_i32p,
        ctypes.c_char_p, c_i32p,
        c_i32p, c_i32p, c_f64p, c_f64p, c_f64p, c_f64p,
    ]
    lib.write_feuilles_manifest_native.restype = ctypes.c_int32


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
    zyx: Optional[np.ndarray] = None,
) -> np.ndarray:
    lib = _compile_or_load_lib()
    assert lib is not None
    D, H, W = ridge_idx.shape
    W_words = occ_bits.shape[2]
    N = pos_xyz.shape[0]
    n_comp = comp_counts.shape[0]
    out_hits = np.empty(n_comp, dtype=np.int32)
    if zyx is not None:
        zyx_c = np.ascontiguousarray(zyx, dtype=np.int16)
        zyx_ptr = _ptr(zyx_c, ctypes.c_int16)
    else:
        zyx_ptr = ctypes.POINTER(ctypes.c_int16)()
    lib.detect_self_stacking(
        _ptr(ridge_idx, ctypes.c_int32),
        _ptr(occ_bits, ctypes.c_uint64),
        D, H, W, W_words, N,
        zyx_ptr,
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


def detect_self_stacking_flagged_cpp(
    ridge_idx: np.ndarray,
    occ_bits: np.ndarray,
    pos_xyz: np.ndarray,
    nrm_xyz: np.ndarray,
    comp_id: np.ndarray,
    comp_counts: np.ndarray,
    min_voxels: int,
    early_stop_hits: int,
    check_mask: Optional[np.ndarray] = None,
    t_min: float = 2.5,
    t_max: float = 10.0,
    lat_max: float = 2.0,
    min_cos: float = 0.70,
    n_threads: int = 0,
    zyx: Optional[np.ndarray] = None,
) -> np.ndarray:
    lib = _compile_or_load_lib()
    assert lib is not None
    D, H, W = ridge_idx.shape
    W_words = occ_bits.shape[2]
    N = pos_xyz.shape[0]
    n_comp = comp_counts.shape[0]
    out_hits = np.empty(n_comp, dtype=np.int32)
    if check_mask is not None:
        cm_c = np.ascontiguousarray(check_mask, dtype=np.uint8)
        cm_ptr = _ptr(cm_c, ctypes.c_uint8)
    else:
        cm_ptr = ctypes.POINTER(ctypes.c_uint8)()
    if zyx is not None:
        zyx_c = np.ascontiguousarray(zyx, dtype=np.int16)
        zyx_ptr = _ptr(zyx_c, ctypes.c_int16)
    else:
        zyx_ptr = ctypes.POINTER(ctypes.c_int16)()
    lib.detect_self_stacking_flagged(
        _ptr(ridge_idx, ctypes.c_int32),
        _ptr(occ_bits, ctypes.c_uint64),
        D, H, W, W_words, N,
        zyx_ptr,
        _ptr(pos_xyz, ctypes.c_float),
        _ptr(nrm_xyz, ctypes.c_float),
        _ptr(comp_id, ctypes.c_int32),
        _ptr(comp_counts, ctypes.c_int32),
        n_comp, int(min_voxels),
        float(t_min), float(t_max), float(lat_max), float(min_cos),
        int(early_stop_hits), cm_ptr,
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


def match_shared_face_cpp(
    a_off: np.ndarray,
    a_pos: np.ndarray,
    a_nrm_i8: np.ndarray,
    a_wt: np.ndarray,
    b_off: np.ndarray,
    b_pos: np.ndarray,
    b_nrm_i8: np.ndarray,
    b_wt: np.ndarray,
    *,
    tol_vx: float,
    min_normal_dot: float,
    min_matched_voxels: int,
    min_overlap_recall: float,
    search_gate: float,
    corner_min_voxels: int = 50,
    enable_low_recall: bool = False,
    rescue_min_recall: float = 0.08,
    enable_small_mv: bool = False,
    small_mv_min_voxels: int = 35,
):
    """Exact C++17 batch shared-face matcher (exact NN + 2-level spatial grid)."""
    lib = _compile_or_load_lib()
    assert lib is not None
    na = int(len(a_off) - 1)
    nb = int(len(b_off) - 1)
    a_off_c = np.ascontiguousarray(a_off, dtype=np.int32)
    a_pos_c = np.ascontiguousarray(a_pos, dtype=np.float32)
    a_nrm_c = np.ascontiguousarray(a_nrm_i8, dtype=np.int8)
    a_wt_c = np.ascontiguousarray(a_wt, dtype=np.uint16)
    b_off_c = np.ascontiguousarray(b_off, dtype=np.int32)
    b_pos_c = np.ascontiguousarray(b_pos, dtype=np.float32)
    b_nrm_c = np.ascontiguousarray(b_nrm_i8, dtype=np.int8)
    b_wt_c = np.ascontiguousarray(b_wt, dtype=np.uint16)

    nm_c = ctypes.c_int32(0)
    nim_c = ctypes.c_int32(0)
    nc_c = ctypes.c_int32(0)
    handle = lib.match_shared_face_native(
        na, _ptr(a_off_c, ctypes.c_int32), _ptr(a_pos_c, ctypes.c_float),
        _ptr(a_nrm_c, ctypes.c_int8), _ptr(a_wt_c, ctypes.c_uint16),
        nb, _ptr(b_off_c, ctypes.c_int32), _ptr(b_pos_c, ctypes.c_float),
        _ptr(b_nrm_c, ctypes.c_int8), _ptr(b_wt_c, ctypes.c_uint16),
        float(tol_vx), float(min_normal_dot), int(min_matched_voxels),
        float(min_overlap_recall), float(search_gate),
        int(corner_min_voxels), 1 if enable_low_recall else 0, float(rescue_min_recall),
        1 if enable_small_mv else 0, int(small_mv_min_voxels),
        ctypes.byref(nm_c), ctypes.byref(nim_c), ctypes.byref(nc_c),
    )
    nm = int(nm_c.value)
    nim = int(nim_c.value)
    nc = int(nc_c.value)

    out_idx_a = np.empty(nm, dtype=np.int32)
    out_idx_b = np.empty(nm, dtype=np.int32)
    out_score = np.empty(nm, dtype=np.float64)
    out_med = np.empty(nm, dtype=np.float32)
    out_p75 = np.empty(nm, dtype=np.float32)
    out_dot = np.empty(nm, dtype=np.float32)
    out_nd = np.empty(nm, dtype=np.float32)
    out_mv = np.empty(nm, dtype=np.int32)
    out_rec = np.empty(nm, dtype=np.float32)
    out_sign = np.empty(nm, dtype=np.int8)
    out_flags = np.empty(nm, dtype=np.uint8)
    out_im_off = np.empty(nm, dtype=np.int32)
    out_im_len = np.empty(nm, dtype=np.int32)
    out_ia_m = np.empty(nim, dtype=np.int32)
    out_ib_m = np.empty(nim, dtype=np.int32)
    out_ca = np.empty(nc, dtype=np.int32)
    out_cb = np.empty(nc, dtype=np.int32)

    lib.copy_and_free_face_matches(
        handle,
        _ptr(out_idx_a, ctypes.c_int32), _ptr(out_idx_b, ctypes.c_int32),
        _ptr(out_score, ctypes.c_double), _ptr(out_med, ctypes.c_float),
        _ptr(out_p75, ctypes.c_float), _ptr(out_dot, ctypes.c_float),
        _ptr(out_nd, ctypes.c_float), _ptr(out_mv, ctypes.c_int32),
        _ptr(out_rec, ctypes.c_float), _ptr(out_sign, ctypes.c_int8),
        _ptr(out_flags, ctypes.c_uint8), _ptr(out_im_off, ctypes.c_int32),
        _ptr(out_im_len, ctypes.c_int32),
        _ptr(out_ia_m, ctypes.c_int32), _ptr(out_ib_m, ctypes.c_int32),
        _ptr(out_ca, ctypes.c_int32), _ptr(out_cb, ctypes.c_int32),
    )
    return (
        out_idx_a, out_idx_b, out_score, out_med, out_p75, out_dot, out_nd,
        out_mv, out_rec, out_sign, out_flags, out_im_off, out_im_len,
        out_ia_m, out_ib_m, out_ca, out_cb,
    )


def stitch_global_uf_cpp(
    n_uids: int,
    frag_cube_flat: np.ndarray,
    edge_u: np.ndarray,
    edge_v: np.ndarray,
    edge_skip_c: np.ndarray,
    cl_indptr: np.ndarray,
    cl_nbrs: np.ndarray,
    fc_indptr: np.ndarray,
    fc_nbrs: np.ndarray,
    pt_indptr: np.ndarray,
    pt_nbrs: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run global Control-Loop Union-Find (Constraints A, B, C) in C++17."""
    lib = _compile_or_load_lib()
    assert lib is not None
    fc_c = np.ascontiguousarray(frag_cube_flat, dtype=np.int32)
    eu_c = np.ascontiguousarray(edge_u, dtype=np.int32)
    ev_c = np.ascontiguousarray(edge_v, dtype=np.int32)
    esc_c = np.ascontiguousarray(edge_skip_c, dtype=np.uint8)
    cl_ip = np.ascontiguousarray(cl_indptr, dtype=np.int32)
    cl_nb = np.ascontiguousarray(cl_nbrs, dtype=np.int32)
    fc_ip = np.ascontiguousarray(fc_indptr, dtype=np.int32)
    fc_nb = np.ascontiguousarray(fc_nbrs, dtype=np.int32)
    pt_ip = np.ascontiguousarray(pt_indptr, dtype=np.int32)
    pt_nb = np.ascontiguousarray(pt_nbrs, dtype=np.int32)
    out_status = np.empty(len(eu_c), dtype=np.uint8)
    out_parent = np.empty(n_uids, dtype=np.int32)
    lib.stitch_global_uf_native(
        int(n_uids), _ptr(fc_c, ctypes.c_int32),
        len(eu_c), _ptr(eu_c, ctypes.c_int32), _ptr(ev_c, ctypes.c_int32), _ptr(esc_c, ctypes.c_uint8),
        _ptr(cl_ip, ctypes.c_int32), _ptr(cl_nb, ctypes.c_int32),
        _ptr(fc_ip, ctypes.c_int32), _ptr(fc_nb, ctypes.c_int32),
        _ptr(pt_ip, ctypes.c_int32), _ptr(pt_nb, ctypes.c_int32),
        _ptr(out_status, ctypes.c_uint8), _ptr(out_parent, ctypes.c_int32),
    )
    return out_status, out_parent


def smooth_normals_and_build_graph_cpp(
    pts: np.ndarray,
    nrm: np.ndarray,
    s_graph: float,
    grid_step: float,
    k_query: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    lib = _compile_or_load_lib()
    assert lib is not None
    K = len(pts)
    pts_c = np.ascontiguousarray(pts, dtype=np.float32)
    nrm_c = np.ascontiguousarray(nrm, dtype=np.float32)
    smooth_nrm = np.empty((K, 3), dtype=np.float32)
    roots = np.empty(K, dtype=np.int32)
    n_edges_c = ctypes.c_int64(0)
    handle = lib.smooth_normals_and_build_graph_native(
        int(K), _ptr(pts_c, ctypes.c_float), _ptr(nrm_c, ctypes.c_float),
        float(s_graph), float(grid_step), int(k_query),
        _ptr(smooth_nrm, ctypes.c_float), _ptr(roots, ctypes.c_int32),
        ctypes.byref(n_edges_c),
    )
    ne = int(n_edges_c.value)
    eu = np.empty(ne, dtype=np.int32)
    ev = np.empty(ne, dtype=np.int32)
    lib.copy_and_free_graph_edges(handle, _ptr(eu, ctypes.c_int32), _ptr(ev, ctypes.c_int32))
    return smooth_nrm, eu, ev, roots


def build_undirected_csr_cpp(
    K: int,
    eu: np.ndarray,
    ev: np.ndarray,
    du_e: np.ndarray,
    dv_e: np.ndarray,
    w_e: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    lib = _compile_or_load_lib()
    assert lib is not None
    E = len(eu)
    eu_c = np.ascontiguousarray(eu, dtype=np.int32)
    ev_c = np.ascontiguousarray(ev, dtype=np.int32)
    du_c = np.ascontiguousarray(du_e, dtype=np.float64)
    dv_c = np.ascontiguousarray(dv_e, dtype=np.float64)
    w_c = np.ascontiguousarray(w_e, dtype=np.float64)
    has_w = 1 if len(w_c) == E else 0
    indptr = np.empty(K + 1, dtype=np.int32)
    deg = np.empty(K, dtype=np.int32)
    nbrs = np.empty(2 * E, dtype=np.int32)
    out_du = np.empty(2 * E, dtype=np.float64)
    out_dv = np.empty(2 * E, dtype=np.float64)
    out_w = np.empty(2 * E, dtype=np.float64)
    lib.build_undirected_csr_native(
        int(K), int(E),
        _ptr(eu_c, ctypes.c_int32), _ptr(ev_c, ctypes.c_int32),
        _ptr(du_c, ctypes.c_double), _ptr(dv_c, ctypes.c_double), _ptr(w_c, ctypes.c_double),
        has_w,
        _ptr(indptr, ctypes.c_int32), _ptr(nbrs, ctypes.c_int32),
        _ptr(out_du, ctypes.c_double), _ptr(out_dv, ctypes.c_double), _ptr(out_w, ctypes.c_double),
        _ptr(deg, ctypes.c_int32),
    )
    return indptr, nbrs, out_du, out_dv, out_w, deg


def propagate_tu_cpp(
    indptr: np.ndarray,
    nbrs: np.ndarray,
    nrm: np.ndarray,
    t_u: np.ndarray,
    good_tu: np.ndarray,
) -> None:
    lib = _compile_or_load_lib()
    assert lib is not None
    K = len(indptr) - 1
    ip_c = np.ascontiguousarray(indptr, dtype=np.int32)
    nb_c = np.ascontiguousarray(nbrs, dtype=np.int32)
    nrm_c = np.ascontiguousarray(nrm, dtype=np.float32)
    tu_c = np.ascontiguousarray(t_u, dtype=np.float64)
    gt_c = np.ascontiguousarray(good_tu, dtype=np.uint8)
    lib.propagate_tu_native(
        int(K), _ptr(ip_c, ctypes.c_int32), _ptr(nb_c, ctypes.c_int32),
        _ptr(nrm_c, ctypes.c_float), _ptr(tu_c, ctypes.c_double), _ptr(gt_c, ctypes.c_uint8),
    )
    if tu_c is not t_u:
        t_u[:] = tu_c


def bfs_init_uv_cpp(
    indptr: np.ndarray,
    nbrs: np.ndarray,
    out_du: np.ndarray,
    out_dv: np.ndarray,
    root: int,
) -> Tuple[np.ndarray, np.ndarray]:
    lib = _compile_or_load_lib()
    assert lib is not None
    K = len(indptr) - 1
    ip_c = np.ascontiguousarray(indptr, dtype=np.int32)
    nb_c = np.ascontiguousarray(nbrs, dtype=np.int32)
    du_c = np.ascontiguousarray(out_du, dtype=np.float64)
    dv_c = np.ascontiguousarray(out_dv, dtype=np.float64)
    u0 = np.empty(K, dtype=np.float64)
    v0 = np.empty(K, dtype=np.float64)
    lib.bfs_init_uv_native(
        int(K), _ptr(ip_c, ctypes.c_int32), _ptr(nb_c, ctypes.c_int32),
        _ptr(du_c, ctypes.c_double), _ptr(dv_c, ctypes.c_double),
        int(root), _ptr(u0, ctypes.c_double), _ptr(v0, ctypes.c_double),
    )
    return u0, v0


def interp_uv_grid_cpp(
    u: np.ndarray,
    v: np.ndarray,
    g_pts: np.ndarray,
    g_nrm: np.ndarray,
    g_fuid: np.ndarray,
    u_min: float,
    v_min: float,
    grid_step: float,
    H: int,
    W: int,
) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    lib = _compile_or_load_lib()
    assert lib is not None
    K = len(u)
    u_c = np.ascontiguousarray(u, dtype=np.float32)
    v_c = np.ascontiguousarray(v, dtype=np.float32)
    p_c = np.ascontiguousarray(g_pts, dtype=np.float32)
    n_c = np.ascontiguousarray(g_nrm, dtype=np.float32)
    f_c = np.ascontiguousarray(g_fuid, dtype=np.int32)
    xyz_grid = np.full((H, W, 3), -1.0, dtype=np.float32)
    nrm_grid = np.zeros((H, W, 3), dtype=np.float32)
    fuid_grid = np.full((H, W), -1, dtype=np.int32)
    n_val = lib.interp_uv_grid_native(
        int(K), _ptr(u_c, ctypes.c_float), _ptr(v_c, ctypes.c_float),
        _ptr(p_c, ctypes.c_float), _ptr(n_c, ctypes.c_float), _ptr(f_c, ctypes.c_int32),
        float(u_min), float(v_min), float(grid_step), int(H), int(W),
        _ptr(xyz_grid, ctypes.c_float), _ptr(nrm_grid, ctypes.c_float), _ptr(fuid_grid, ctypes.c_int32),
    )
    return int(n_val), xyz_grid, nrm_grid, fuid_grid


def parabolic_snap_batch_cpp(
    sub: np.ndarray,
    local_pts_xyz: np.ndarray,
    nrm_xyz: np.ndarray,
    max_shift_vx: float,
    step_vx: float,
    min_band_u8: float,
    valley_guard: bool,
) -> np.ndarray:
    lib = _compile_or_load_lib()
    assert lib is not None
    sub_c = np.ascontiguousarray(sub, dtype=np.uint8)
    D, H, W = sub_c.shape
    pts_c = np.ascontiguousarray(local_pts_xyz, dtype=np.float32)
    nrm_c = np.ascontiguousarray(nrm_xyz, dtype=np.float32)
    N = len(pts_c)
    deltas = np.empty(N, dtype=np.float32)
    lib.parabolic_snap_batch_native(
        _ptr(sub_c, ctypes.c_uint8), int(D), int(H), int(W),
        int(N), _ptr(pts_c, ctypes.c_float), _ptr(nrm_c, ctypes.c_float),
        float(max_shift_vx), float(step_vx), float(min_band_u8), 1 if valley_guard else 0,
        _ptr(deltas, ctypes.c_float),
    )
    return deltas


def smooth_seam_band_iters_cpp(
    work_xyz: np.ndarray,
    orig_xyz: np.ndarray,
    nrm_grid: np.ndarray,
    valid_mask: np.ndarray,
    band_weight: np.ndarray,
    ar: np.ndarray,
    ac: np.ndarray,
    n_iters: int,
    max_nbr_d: float,
    lambda_tan: float,
    lambda_nrm: float,
    max_normal_shift_vx: float,
) -> np.ndarray:
    lib = _compile_or_load_lib()
    assert lib is not None
    H, W = valid_mask.shape
    out = np.ascontiguousarray(work_xyz, dtype=np.float32).copy()
    orig_c = np.ascontiguousarray(orig_xyz, dtype=np.float32)
    nrm_c = np.ascontiguousarray(nrm_grid, dtype=np.float32)
    val_c = np.ascontiguousarray(valid_mask, dtype=np.uint8)
    bw_c = np.ascontiguousarray(band_weight, dtype=np.float32)
    ar_c = np.ascontiguousarray(ar, dtype=np.int32)
    ac_c = np.ascontiguousarray(ac, dtype=np.int32)
    lib.smooth_seam_band_iters_native(
        int(H), int(W),
        _ptr(out, ctypes.c_float), _ptr(orig_c, ctypes.c_float),
        _ptr(nrm_c, ctypes.c_float), _ptr(val_c, ctypes.c_uint8), _ptr(bw_c, ctypes.c_float),
        len(ar_c), _ptr(ar_c, ctypes.c_int32), _ptr(ac_c, ctypes.c_int32),
        int(n_iters), float(max_nbr_d), float(lambda_tan), float(lambda_nrm), float(max_normal_shift_vx),
    )
    return out


def rasterize_triangles_cpp(
    sx: np.ndarray,
    sy: np.ndarray,
    sz: np.ndarray,
    faces: np.ndarray,
    tri_rgb: np.ndarray,
    img_rgb: np.ndarray,
    zbuf: np.ndarray,
) -> None:
    lib = _compile_or_load_lib()
    assert lib is not None
    H, W, _ = img_rgb.shape
    sx_c = np.ascontiguousarray(sx, dtype=np.float32)
    sy_c = np.ascontiguousarray(sy, dtype=np.float32)
    sz_c = np.ascontiguousarray(sz, dtype=np.float32)
    f_c = np.ascontiguousarray(faces, dtype=np.int32)
    rgb_c = np.ascontiguousarray(tri_rgb, dtype=np.uint8)
    lib.rasterize_triangles_native(
        int(H), int(W),
        _ptr(sx_c, ctypes.c_float), _ptr(sy_c, ctypes.c_float), _ptr(sz_c, ctypes.c_float),
        len(f_c), _ptr(f_c, ctypes.c_int32), _ptr(rgb_c, ctypes.c_uint8),
        _ptr(img_rgb, ctypes.c_uint8), _ptr(zbuf, ctypes.c_float),
    )


def uf_connected_components_cpp(
    K: int,
    eu: np.ndarray,
    ev: np.ndarray,
) -> np.ndarray:
    lib = _compile_or_load_lib()
    assert lib is not None
    eu_c = np.ascontiguousarray(eu, dtype=np.int32)
    ev_c = np.ascontiguousarray(ev, dtype=np.int32)
    roots = np.empty(int(K), dtype=np.int32)
    lib.uf_connected_components_native(
        int(K), len(eu_c), _ptr(eu_c, ctypes.c_int32), _ptr(ev_c, ctypes.c_int32),
        _ptr(roots, ctypes.c_int32),
    )
    return roots


def smooth_normals_from_knn_cpp(
    pts: np.ndarray,
    nrm: np.ndarray,
    dists: np.ndarray,
    nbrs: np.ndarray,
    s_graph: float,
    grid_step: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    lib = _compile_or_load_lib()
    assert lib is not None
    K = len(pts)
    k_query = dists.shape[1] if dists.ndim == 2 else 1
    pts_c = np.ascontiguousarray(pts, dtype=np.float32)
    nrm_c = np.ascontiguousarray(nrm, dtype=np.float32)
    d_c = np.ascontiguousarray(dists, dtype=np.float64)
    n_c = np.ascontiguousarray(nbrs, dtype=np.int64)
    out_nrm = np.empty((K, 3), dtype=np.float32)
    out_roots = np.empty(K, dtype=np.int32)
    n_edges_c = ctypes.c_int64(0)
    handle = lib.smooth_normals_from_knn_native(
        int(K), int(k_query),
        _ptr(pts_c, ctypes.c_float), _ptr(nrm_c, ctypes.c_float),
        _ptr(d_c, ctypes.c_double), _ptr(n_c, ctypes.c_int64),
        float(s_graph), float(grid_step),
        _ptr(out_nrm, ctypes.c_float), _ptr(out_roots, ctypes.c_int32),
        ctypes.byref(n_edges_c),
    )
    n_edges = int(n_edges_c.value)
    eu = np.empty(n_edges, dtype=np.int32)
    ev = np.empty(n_edges, dtype=np.int32)
    lib.copy_and_free_graph_edges(handle, _ptr(eu, ctypes.c_int32), _ptr(ev, ctypes.c_int32))
    return out_nrm, eu, ev, out_roots


def cluster_oriented_points_cpp(
    pts: np.ndarray,
    nrm: np.ndarray,
    frag_uids: np.ndarray,
    step: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    lib = _compile_or_load_lib()
    assert lib is not None
    M = len(pts)
    pts_c = np.ascontiguousarray(pts, dtype=np.float32)
    nrm_c = np.ascontiguousarray(nrm, dtype=np.float32)
    f_c = np.ascontiguousarray(frag_uids, dtype=np.int32)
    out_K_c = ctypes.c_int64(0)
    handle = lib.cluster_oriented_points_native(
        int(M), _ptr(pts_c, ctypes.c_float), _ptr(nrm_c, ctypes.c_float),
        _ptr(f_c, ctypes.c_int32), float(step), ctypes.byref(out_K_c),
    )
    K = int(out_K_c.value)
    out_pts = np.empty((K, 3), dtype=np.float32)
    out_nrm = np.empty((K, 3), dtype=np.float32)
    out_fuid = np.empty(K, dtype=np.int32)
    lib.copy_and_free_cluster_oriented(
        handle, _ptr(out_pts, ctypes.c_float), _ptr(out_nrm, ctypes.c_float), _ptr(out_fuid, ctypes.c_int32),
    )
    return out_pts, out_nrm, out_fuid


def write_feuilles_manifest_cpp(
    out_path: str | Path,
    prefix_json: bytes,
    suffix_json: bytes,
    order_is_multi: np.ndarray,
    order_idx: np.ndarray,
    multi_blob: bytes,
    multi_off: np.ndarray,
    s_uid: np.ndarray,
    s_cube_zyx: np.ndarray,
    s_cfile_idx: np.ndarray,
    cfiles_blob: bytes,
    cfiles_off: np.ndarray,
    s_frag_id: np.ndarray,
    s_n_voxels: np.ndarray,
    s_area_mm2: np.ndarray,
    s_area_vx2: np.ndarray,
    s_bmin: np.ndarray,
    s_bmax: np.ndarray,
) -> bool:
    lib = _compile_or_load_lib()
    if lib is None:
        return False
    o_multi = np.ascontiguousarray(order_is_multi, dtype=np.uint8)
    o_idx = np.ascontiguousarray(order_idx, dtype=np.int32)
    m_off = np.ascontiguousarray(multi_off, dtype=np.int64)
    su = np.ascontiguousarray(s_uid, dtype=np.int32)
    sc = np.ascontiguousarray(s_cube_zyx, dtype=np.int32)
    scf = np.ascontiguousarray(s_cfile_idx, dtype=np.int32)
    cfo = np.ascontiguousarray(cfiles_off, dtype=np.int32)
    sf = np.ascontiguousarray(s_frag_id, dtype=np.int32)
    snv = np.ascontiguousarray(s_n_voxels, dtype=np.int32)
    sam = np.ascontiguousarray(s_area_mm2, dtype=np.float64)
    sav = np.ascontiguousarray(s_area_vx2, dtype=np.float64)
    sb0 = np.ascontiguousarray(s_bmin, dtype=np.float64)
    sb1 = np.ascontiguousarray(s_bmax, dtype=np.float64)
    rc = lib.write_feuilles_manifest_native(
        str(out_path).encode("utf-8"),
        prefix_json, len(prefix_json),
        suffix_json, len(suffix_json),
        len(o_idx), _ptr(o_multi, ctypes.c_uint8), _ptr(o_idx, ctypes.c_int32),
        multi_blob if multi_blob else b"\x00", _ptr(m_off, ctypes.c_int64),
        _ptr(su, ctypes.c_int32), _ptr(sc, ctypes.c_int32), _ptr(scf, ctypes.c_int32),
        cfiles_blob if cfiles_blob else b"\x00", _ptr(cfo, ctypes.c_int32),
        _ptr(sf, ctypes.c_int32), _ptr(snv, ctypes.c_int32),
        _ptr(sam, ctypes.c_double), _ptr(sav, ctypes.c_double),
        _ptr(sb0, ctypes.c_double), _ptr(sb1, ctypes.c_double),
    )
    return rc == 0
