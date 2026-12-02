"""On-demand C++17+OpenMP native accelerator for Stage 1B Seam Embedding Scoring.

Compiles `_seam_accel.cpp` beside this file into `__pycache__/` (with `fcntl.flock`
safety) and provides:
  1. `score_seams_from_face_cache_fast(...)`: Multi-threaded Blosc decompression +
     zero-copy C++17 `.femb` shard indexing + tangential neighbor tile recovery.
     Scores 677k seams across 52 `.femb` shards in ~4-8s (vs 145s single-threaded Python).
  2. `write_scores_json_cpp(...)`: Buffered C++ legacy JSON writer (~0.3s vs ~20s).
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import platform
import shutil
import struct
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from seam_io import FlatCandidates, FlatScores

_LIB: Optional[ctypes.CDLL] = None
_LIB_ATTEMPTED: bool = False

_BLK_HDR = struct.Struct("<BIQQ")


def _compile_or_load_lib() -> Optional[ctypes.CDLL]:
    global _LIB, _LIB_ATTEMPTED
    if _LIB_ATTEMPTED:
        return _LIB
    _LIB_ATTEMPTED = True

    if os.environ.get("STAGE1B_DISABLE_CPP_ACCEL", "0") == "1":
        return None

    here = Path(__file__).resolve().parent
    src = here / "_seam_accel.cpp"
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
    so_path = cache_dir / f"_seam_accel_{sys_name}_{arch}_{src_hash}{ext}"
    lock_path = cache_dir / f"._seam_accel_{sys_name}_{arch}_{src_hash}.lock"

    def _build() -> None:
        tmp_out = cache_dir / f".tmp_{os.getpid()}_{so_path.name}"
        base_flags = [cxx, "-O3", "-std=c++17", "-shared", "-fPIC", "-ffp-contract=off"]
        if sys_name == "linux":
            base_flags.append("-march=native")
        for try_omp in (True, False):
            cmd = list(base_flags)
            if try_omp:
                cmd.append("-fopenmp")
            cmd.extend([str(src), "-o", str(tmp_out)])
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode == 0 and tmp_out.exists():
                os.replace(tmp_out, so_path)
                return
            if tmp_out.exists():
                try:
                    tmp_out.unlink()
                except OSError:
                    pass

    try:
        if not so_path.exists():
            try:
                import fcntl
                with open(lock_path, "w") as lf:
                    fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
                    if not so_path.exists():
                        _build()
                    fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
            except Exception:
                if not so_path.exists():
                    _build()
        if not so_path.exists():
            return None

        lib = ctypes.CDLL(str(so_path))
        c_u8p = ctypes.POINTER(ctypes.c_uint8)
        c_u8pp = ctypes.POINTER(c_u8p)
        c_u16p = ctypes.POINTER(ctypes.c_uint16)
        c_u32p = ctypes.POINTER(ctypes.c_uint32)
        c_u64p = ctypes.POINTER(ctypes.c_uint64)
        c_i16p = ctypes.POINTER(ctypes.c_int16)
        c_i32p = ctypes.POINTER(ctypes.c_int32)
        c_f32p = ctypes.POINTER(ctypes.c_float)

        lib.score_femb_shard_native.argtypes = [
            ctypes.c_int32, c_u8pp, c_u64p, c_u32p,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_double, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_int32, c_i32p,
            c_f32p, c_i32p, c_f32p, c_i32p, c_f32p,
            c_f32p, c_f32p, c_f32p, c_f32p, c_u16p, c_u16p, c_u8p,
            ctypes.c_int32,
        ]
        lib.score_femb_shard_native.restype = ctypes.c_int32

        lib.write_scores_json_native.argtypes = [
            ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int32,
            c_i32p, c_i32p, c_i16p, c_i16p, c_i32p, c_i32p,
            c_f32p, c_f32p, c_f32p, c_f32p, c_u16p, c_u16p, c_u8p, c_u8p,
        ]
        lib.write_scores_json_native.restype = ctypes.c_int32

        _LIB = lib
        return lib
    except Exception:
        return None


def is_available() -> bool:
    return _compile_or_load_lib() is not None


def _ptr(arr: np.ndarray, ctype):
    if arr.size == 0:
        return ctypes.POINTER(ctype)()
    return arr.ctypes.data_as(ctypes.POINTER(ctype))


def score_seams_from_face_cache_fast(
    fc: FlatCandidates,
    cache_dir: str | Path,
    *,
    sigma: float = 1.0,
    min_valid_pts: int = 4,
    try_tangential_neighbors: bool = True,
    max_shard_workers: int = 12,
    pending_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Score flat candidates against `.femb` shards in parallel C++17.

    Returns `(out_dist, out_prob, out_sig_a, out_sig_b, out_na, out_nb, out_hit, stats)`.
    """
    lib = _compile_or_load_lib()
    if lib is None:
        raise RuntimeError("C++ accelerator _seam_accel.cpp failed to build/load")

    t0 = time.perf_counter()
    cdir = Path(cache_dir)
    manifest = json.loads((cdir / "manifest.json").read_text(encoding="utf-8"))
    bbox_origin_zyx = tuple(int(v) for v in manifest["bbox_origin_zyx"])
    cube_size = int(manifest["cube_size"])
    phase_zyx = tuple(int(v) % cube_size for v in manifest.get("phase_zyx", (0, 0, 0)))
    stride = int(manifest["stride"])
    tile_size = int(manifest["tile_size"])
    shards_meta: Dict[str, dict] = manifest["shards"]

    n = fc.n
    out_dist = np.full(n, np.nan, dtype=np.float32)
    out_prob = np.full(n, 0.5, dtype=np.float32)
    out_sig_a = np.full(n, np.nan, dtype=np.float32)
    out_sig_b = np.full(n, np.nan, dtype=np.float32)
    out_na = np.zeros(n, dtype=np.uint16)
    out_nb = np.zeros(n, dtype=np.uint16)
    out_hit = np.zeros(n, dtype=np.uint8)

    # Vectorized grouping of candidates by `(axis_zyx, face_coord)` shard key!
    diff = fc.cube_b != fc.cube_a  # (N, 3)
    n_diff = diff.sum(axis=1)
    valid_face = (n_diff == 1)
    if pending_mask is not None:
        valid_face &= pending_mask

    idx_valid = np.flatnonzero(valid_face).astype(np.int32)
    if idx_valid.size == 0:
        elapsed = time.perf_counter() - t0
        return out_dist, out_prob, out_sig_a, out_sig_b, out_na, out_nb, out_hit, {
            "n_total": int(pending_mask.sum()) if pending_mask is not None else n,
            "n_cached_hits": 0,
            "n_fallback": int(pending_mask.sum()) if pending_mask is not None else n,
            "hit_rate_pct": 0.0,
            "elapsed_s": round(elapsed, 3),
            "seams_per_sec": 0.0,
        }

    axes = np.argmax(diff[idx_valid], axis=1).astype(np.int32)
    ca_v = fc.cube_a[idx_valid]
    cb_v = fc.cube_b[idx_valid]
    rows_arange = np.arange(idx_valid.size)
    c_hi = np.maximum(ca_v[rows_arange, axes], cb_v[rows_arange, axes]).astype(np.int32)
    orig_arr = np.array(bbox_origin_zyx, dtype=np.int32)[axes]
    ph_arr = np.array(phase_zyx, dtype=np.int32)[axes]
    fcoords = np.where(ph_arr > 0, orig_arr + ph_arr + (c_hi - 1) * cube_size, orig_arr + c_hi * cube_size)

    # Sort idx_valid by `(axis, face_coord)` to partition into contiguous shard slices
    shard_keys_u64 = (axes.astype(np.uint64) << 32) | fcoords.astype(np.uint64)
    order = np.argsort(shard_keys_u64, kind="mergesort")
    sk_s = shard_keys_u64[order]
    idx_s = idx_valid[order]
    starts = np.concatenate(([0], np.flatnonzero(sk_s[1:] != sk_s[:-1]) + 1, [sk_s.size]))

    shard_tasks: List[Tuple[int, int, str, np.ndarray]] = []
    for k in range(len(starts) - 1):
        s0, s1 = int(starts[k]), int(starts[k + 1])
        key_u64 = int(sk_s[s0])
        ax = int(key_u64 >> 32)
        fcoord = int(key_u64 & 0xFFFFFFFF)
        meta = shards_meta.get(f"{ax}:{fcoord}")
        if meta is None:
            continue
        shard_tasks.append((ax, fcoord, str(cdir / meta["file"]), np.ascontiguousarray(idx_s[s0:s1], dtype=np.int32)))

    # Process largest shards first for optimal load balancing across threads
    shard_tasks.sort(key=lambda t: -t[3].size)

    try:
        from numcodecs import Blosc
        has_blosc = True
    except Exception:
        has_blosc = False

    # Contiguous read-only input views shared across all shard worker threads
    mid_c = np.ascontiguousarray(fc.midpoint_xyz, dtype=np.float32)
    pa_off_c = np.ascontiguousarray(fc.pts_a_off, dtype=np.int32)
    pa_xyz_c = np.ascontiguousarray(fc.pts_a_xyz, dtype=np.float32)
    pb_off_c = np.ascontiguousarray(fc.pts_b_off, dtype=np.int32)
    pb_xyz_c = np.ascontiguousarray(fc.pts_b_xyz, dtype=np.float32)

    n_workers = min(max(1, int(max_shard_workers)), max(1, len(shard_tasks)))
    inner_threads = max(1, 32 // n_workers) if len(shard_tasks) < 8 else 1

    def _run_one_shard(task: Tuple[int, int, str, np.ndarray]) -> int:
        ax, fcoord, fpath, seam_idx = task
        codec = Blosc(cname="zstd", clevel=1, shuffle=Blosc.NOSHUFFLE) if has_blosc else None
        data = Path(fpath).read_bytes()
        mv = memoryview(data)
        file_len = len(data)
        file_pos = 0

        raw_blocks: List[np.ndarray] = []
        nrecs_list: List[int] = []
        while file_pos < file_len:
            magic = bytes(mv[file_pos : file_pos + 8])
            file_pos += 8
            if magic == b"FEMB0002":
                compressed_flag, n_recs, _raw_len, comp_len = _BLK_HDR.unpack_from(mv, file_pos)
                file_pos += _BLK_HDR.size
                payload = mv[file_pos : file_pos + comp_len]
                file_pos += comp_len
            elif magic == b"FEMB0001":
                compressed_flag, n_recs, _raw_len = struct.unpack_from("<BIQ", mv, file_pos)
                file_pos += 13
                payload = mv[file_pos:]
                file_pos = file_len
            else:
                raise AssertionError(f"Invalid shard header {magic!r} in {fpath}")

            if compressed_flag:
                assert codec is not None, "numcodecs Blosc required to decode .femb"
                dec = codec.decode(payload)
                raw_arr = np.frombuffer(dec, dtype=np.uint8)
            else:
                raw_arr = np.frombuffer(payload, dtype=np.uint8)
            raw_blocks.append(raw_arr)
            nrecs_list.append(int(n_recs))

        if not raw_blocks:
            return 0

        nb = len(raw_blocks)
        c_u8p = ctypes.POINTER(ctypes.c_uint8)
        ptrs_arr = (c_u8p * nb)()
        lens_arr = np.empty(nb, dtype=np.uint64)
        nrecs_arr = np.empty(nb, dtype=np.uint32)
        for bi, blk in enumerate(raw_blocks):
            ptrs_arr[bi] = blk.ctypes.data_as(c_u8p)
            lens_arr[bi] = blk.nbytes
            nrecs_arr[bi] = nrecs_list[bi]

        hits = lib.score_femb_shard_native(
            nb,
            ptrs_arr,
            _ptr(lens_arr, ctypes.c_uint64),
            _ptr(nrecs_arr, ctypes.c_uint32),
            int(ax), int(fcoord), int(stride), int(tile_size),
            float(sigma), int(min_valid_pts), 1 if try_tangential_neighbors else 0,
            int(seam_idx.size), _ptr(seam_idx, ctypes.c_int32),
            _ptr(mid_c, ctypes.c_float),
            _ptr(pa_off_c, ctypes.c_int32), _ptr(pa_xyz_c, ctypes.c_float),
            _ptr(pb_off_c, ctypes.c_int32), _ptr(pb_xyz_c, ctypes.c_float),
            _ptr(out_dist, ctypes.c_float),
            _ptr(out_prob, ctypes.c_float),
            _ptr(out_sig_a, ctypes.c_float),
            _ptr(out_sig_b, ctypes.c_float),
            _ptr(out_na, ctypes.c_uint16),
            _ptr(out_nb, ctypes.c_uint16),
            _ptr(out_hit, ctypes.c_uint8),
            int(inner_threads),
        )
        # Drop references to decoded shard buffers immediately so peak RAM stays tiny
        raw_blocks.clear()
        return int(hits)

    if n_workers > 1:
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            total_hits = sum(ex.map(_run_one_shard, shard_tasks))
    else:
        total_hits = sum(_run_one_shard(t) for t in shard_tasks)

    n_total = int(pending_mask.sum()) if pending_mask is not None else n
    elapsed = time.perf_counter() - t0
    stats = {
        "n_total": n_total,
        "n_cached_hits": int(total_hits),
        "n_fallback": int(n_total - total_hits),
        "hit_rate_pct": round(100.0 * total_hits / max(n_total, 1), 2),
        "elapsed_s": round(elapsed, 3),
        "seams_per_sec": round(total_hits / max(elapsed, 1e-6), 1),
    }
    return out_dist, out_prob, out_sig_a, out_sig_b, out_na, out_nb, out_hit, stats


def write_scores_json_cpp(output: Path, fs: FlatScores) -> bool:
    lib = _compile_or_load_lib()
    if lib is None:
        return False
    hdr_meta = dict(fs.meta)
    # Build prefix ending with `"scores":{`
    hdr_str = json.dumps(hdr_meta, separators=(",", ":"))
    assert hdr_str.endswith("}")
    prefix = hdr_str[:-1] + ',"scores":{'
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.name + ".tmp")
    rc = lib.write_scores_json_native(
        str(tmp).encode("utf-8"),
        prefix.encode("utf-8"),
        int(fs.n),
        _ptr(np.ascontiguousarray(fs.u, dtype=np.int32), ctypes.c_int32),
        _ptr(np.ascontiguousarray(fs.v, dtype=np.int32), ctypes.c_int32),
        _ptr(np.ascontiguousarray(fs.cube_a, dtype=np.int16), ctypes.c_int16),
        _ptr(np.ascontiguousarray(fs.cube_b, dtype=np.int16), ctypes.c_int16),
        _ptr(np.ascontiguousarray(fs.frag_a, dtype=np.int32), ctypes.c_int32),
        _ptr(np.ascontiguousarray(fs.frag_b, dtype=np.int32), ctypes.c_int32),
        _ptr(np.ascontiguousarray(fs.embed_dist, dtype=np.float32), ctypes.c_float),
        _ptr(np.ascontiguousarray(fs.embed_prob, dtype=np.float32), ctypes.c_float),
        _ptr(np.ascontiguousarray(fs.sigma_a, dtype=np.float32), ctypes.c_float),
        _ptr(np.ascontiguousarray(fs.sigma_b, dtype=np.float32), ctypes.c_float),
        _ptr(np.ascontiguousarray(fs.n_valid_a, dtype=np.uint16), ctypes.c_uint16),
        _ptr(np.ascontiguousarray(fs.n_valid_b, dtype=np.uint16), ctypes.c_uint16),
        _ptr(np.ascontiguousarray(fs.status_code, dtype=np.uint8), ctypes.c_uint8),
        _ptr(np.ascontiguousarray(fs.source_code, dtype=np.uint8), ctypes.c_uint8),
    )
    if rc == 0:
        os.replace(tmp, output)
        return True
    return False
