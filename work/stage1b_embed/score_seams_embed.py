#!/usr/bin/env python3
"""Direct 128^3 Centered-Window Cross-Cube Seam Oracle for `stitch_raccords.py`.

Reads candidate cross-cube raccord edges (`seam_candidates.bin` [SEAMC001] or legacy
`seam_candidates.json` from `stitch_raccords.py --dump-candidates`), scores 93-99.5%+
of seams in <8s on CPU via multi-threaded C++17 `face_embed_cache` lookup (with
tangential stride-neighbor tile recovery), and scores any remaining fallback seams
on GPU via batched BF16 `SurfaceModel` with canonical stride-80 window deduplication.

Writes `seam_embed_scores.bin` (SEAMS001 compact binary, ~27 MB, <0.05s) when
`--output` ends with `.bin` (or `--binary`), or legacy `seam_embed_scores.json`
via fast buffered C++ serialization (<0.4s) when `--output` ends with `.json`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

STAGE1_DIR = Path(__file__).resolve().parent.parent / "stage1_infer"
if str(STAGE1_DIR) not in sys.path:
    sys.path.insert(0, str(STAGE1_DIR))

from constants import DEFAULT_AFFINITY_SIGMA
from seam_accel import (
    is_available as _seam_cpp_available,
    score_seams_from_face_cache_fast,
    write_scores_json_cpp,
)
from seam_io import (
    FlatCandidates,
    FlatScores,
    is_binary_scores_file,
    read_candidates_any,
    read_scores_binary,
    write_scores_binary,
)
from zarr_io import ZarrCTReader

SIDE = 128
HALF = SIDE // 2


class CachedCTBlockReader:
    """Thread-safe LRU-cached `128^3` chunk reader wrapping `ZarrCTReader`."""

    def __init__(self, reader: ZarrCTReader, max_cache_gb: float = 24.0) -> None:
        self.reader = reader
        self.shape = reader.shape
        self.chunks = reader.chunks
        chunk_bytes = int(np.prod(self.chunks)) * int(reader.dtype.itemsize)
        self.max_chunks = max(64, int((max_cache_gb * (1024**3)) // max(chunk_bytes, 1)))
        self._lock = threading.Lock()
        self._inflight_locks: Dict[Tuple[int, int, int], threading.Lock] = {}
        self._cache: OrderedDict[Tuple[int, int, int], Optional[np.ndarray]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def _get_chunk(self, key: Tuple[int, int, int]) -> Optional[np.ndarray]:
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                self.hits += 1
                return self._cache[key]
            klock = self._inflight_locks.get(key)
            if klock is None:
                klock = threading.Lock()
                self._inflight_locks[key] = klock

        with klock:
            with self._lock:
                if key in self._cache:
                    self._cache.move_to_end(key)
                    self.hits += 1
                    return self._cache[key]

            cz, cy, cx = key
            rel = self.reader.sep.join((str(cz), str(cy), str(cx)))
            body = self.reader._read_raw(rel)
            if body is None:
                arr = None
            else:
                buf = self.reader.codec.decode(body) if self.reader.codec is not None else body
                arr = np.frombuffer(buf, dtype=np.uint8).reshape(self.chunks, order=self.reader.order).copy()

            with self._lock:
                self.misses += 1
                self._cache[key] = arr
                if len(self._cache) > self.max_chunks:
                    self._cache.popitem(last=False)
                self._inflight_locks.pop(key, None)
            return arr

    def fetch_window_128(self, low_xyz: Tuple[int, int, int]) -> np.ndarray:
        lx, ly, lz = low_xyz
        z0, z1 = lz, min(self.shape[0], lz + SIDE)
        y0, y1 = ly, min(self.shape[1], ly + SIDE)
        x0, x1 = lx, min(self.shape[2], lx + SIDE)
        out = np.full((z1 - z0, y1 - y0, x1 - x0), self.reader.fill_value, dtype=np.uint8)
        ch_z, ch_y, ch_x = self.chunks
        cz_r = range(z0 // ch_z, (z1 - 1) // ch_z + 1)
        cy_r = range(y0 // ch_y, (y1 - 1) // ch_y + 1)
        cx_r = range(x0 // ch_x, (x1 - 1) // ch_x + 1)
        for cz, cy, cx in product(cz_r, cy_r, cx_r):
            blk = self._get_chunk((cz, cy, cx))
            if blk is None:
                continue
            sz, sy, sx = cz * ch_z, cy * ch_y, cx * ch_x
            lz0, lz1 = max(sz, z0), min(sz + ch_z, z1)
            ly0, ly1 = max(sy, y0), min(sy + ch_y, y1)
            lx0, lx1 = max(sx, x0), min(sx + ch_x, x1)
            out[lz0 - z0 : lz1 - z0, ly0 - y0 : ly1 - y0, lx0 - x0 : lx1 - x0] = blk[
                lz0 - sz : lz1 - sz, ly0 - sy : ly1 - sy, lx0 - sx : lx1 - sx
            ]
        if out.shape != (SIDE, SIDE, SIDE):
            out = np.pad(out, [(0, SIDE - s) for s in out.shape], mode="edge")
        return out


def _unique_2vx_lin(low_xyz: Tuple[int, int, int], pts_xyz: np.ndarray) -> np.ndarray:
    if pts_xyz.size == 0:
        return np.empty((0,), dtype=np.int32)
    low = np.asarray(low_xyz, dtype=np.float32)
    idx_xyz = np.floor((pts_xyz - low[None, :]) * 0.5).astype(np.int32)
    ok = ((idx_xyz >= 0) & (idx_xyz < HALF)).all(axis=1)
    if not ok.any():
        return np.empty((0,), dtype=np.int32)
    idx = idx_xyz[ok]
    lin = idx[:, 2] * (HALF * HALF) + idx[:, 1] * HALF + idx[:, 0]
    return np.unique(lin).astype(np.int32, copy=False)


def _geom_signature(low_xyz: Tuple[int, int, int], pts_a_xyz: np.ndarray, pts_b_xyz: np.ndarray) -> str:
    ua = _unique_2vx_lin(low_xyz, pts_a_xyz)
    ub = _unique_2vx_lin(low_xyz, pts_b_xyz)
    ba, bb = ua.tobytes(), ub.tobytes()
    if bb < ba:
        ba, bb = bb, ba
    h = hashlib.blake2b(digest_size=12)
    h.update(f"{low_xyz[0]},{low_xyz[1]},{low_xyz[2]}|".encode("ascii"))
    h.update(ba)
    h.update(b"|")
    h.update(bb)
    return h.hexdigest()


@torch.inference_mode()
def score_seam_from_embedding_tensor(
    emb_flat: torch.Tensor,
    ua: np.ndarray,
    ub: np.ndarray,
    *,
    sigma: float = DEFAULT_AFFINITY_SIGMA,
) -> dict:
    na, nb = int(ua.size), int(ub.size)
    if na < 2 or nb < 2:
        return {
            "embed_dist": float("nan"),
            "embed_prob": 0.5,
            "sigma_a": float("nan"),
            "sigma_b": float("nan"),
            "n_valid_a": na,
            "n_valid_b": nb,
            "status": "insufficient_points",
        }
    dev = emb_flat.device
    idx_all = torch.from_numpy(np.concatenate([ua, ub]).astype(np.int64, copy=False)).to(dev, non_blocking=True)
    e_all = emb_flat.index_select(1, idx_all)
    ea = e_all[:, :na]
    eb = e_all[:, na:]
    mu_a = ea.mean(dim=1)
    mu_b = eb.mean(dim=1)
    dist_t = torch.linalg.vector_norm(mu_a - mu_b)
    sig_a_t = torch.linalg.vector_norm(ea - mu_a[:, None], dim=0).mean()
    sig_b_t = torch.linalg.vector_norm(eb - mu_b[:, None], dim=0).mean()
    dist, sig_a, sig_b = torch.stack((dist_t, sig_a_t, sig_b_t)).cpu().tolist()
    prob = float(np.exp(-(dist * dist) / (2.0 * sigma * sigma)))
    return {
        "embed_dist": float(dist),
        "embed_prob": prob,
        "sigma_a": float(sig_a),
        "sigma_b": float(sig_b),
        "n_valid_a": na,
        "n_valid_b": nb,
        "status": "ok",
    }


def score_seam_from_embedding(
    emb_64: np.ndarray,
    low_xyz: Tuple[int, int, int],
    pts_a_xyz: np.ndarray,
    pts_b_xyz: np.ndarray,
    *,
    sigma: float = DEFAULT_AFFINITY_SIGMA,
) -> dict:
    def _gather(pts_xyz: np.ndarray) -> np.ndarray:
        uniq = _unique_2vx_lin(low_xyz, pts_xyz)
        if uniq.size == 0:
            return np.empty((0, emb_64.shape[0]), dtype=np.float32)
        z2 = uniq // (HALF * HALF)
        rem = uniq % (HALF * HALF)
        y2 = rem // HALF
        x2 = rem % HALF
        return emb_64[:, z2, y2, x2].T.astype(np.float32, copy=False)

    ea = _gather(pts_a_xyz)
    eb = _gather(pts_b_xyz)
    na, nb = int(len(ea)), int(len(eb))
    if na < 2 or nb < 2:
        return {
            "embed_dist": float("nan"),
            "embed_prob": 0.5,
            "sigma_a": float("nan"),
            "sigma_b": float("nan"),
            "n_valid_a": na,
            "n_valid_b": nb,
            "status": "insufficient_points",
        }

    mu_a = ea.mean(axis=0)
    mu_b = eb.mean(axis=0)
    dist = float(np.linalg.norm(mu_a - mu_b))
    prob = float(np.exp(-(dist * dist) / (2.0 * sigma * sigma)))
    sig_a = float(np.linalg.norm(ea - mu_a[None, :], axis=1).mean())
    sig_b = float(np.linalg.norm(eb - mu_b[None, :], axis=1).mean())
    return {
        "embed_dist": dist,
        "embed_prob": prob,
        "sigma_a": sig_a,
        "sigma_b": sig_b,
        "n_valid_a": na,
        "n_valid_b": nb,
        "status": "ok",
    }


@torch.inference_mode()
def score_batch_from_embedding_tensor(
    emb_f: torch.Tensor,
    batch_wins: List[Tuple[Tuple[int, int, int], List[Tuple[dict, np.ndarray, np.ndarray, str]]]],
    *,
    sigma: float = DEFAULT_AFFINITY_SIGMA,
) -> List[Tuple[dict, str, dict]]:
    """Batched GPU-native seam scoring (dict-API compatible): ONE H2D + ONE D2H sync per batch."""
    dev = emb_f.device
    d_dim = emb_f.shape[1]
    emb_flat_all = emb_f.reshape(emb_f.shape[0], d_dim, -1)

    results_slots: List[Optional[Tuple[dict, str, dict]]] = []
    valid_meta: List[Tuple[int, int, int, int, dict, str]] = []
    idx_chunks: List[np.ndarray] = []

    for win_i, (_low_xyz, seam_list) in enumerate(batch_wins):
        for cand, ua, ub, sig in seam_list:
            na, nb = int(ua.size), int(ub.size)
            slot_i = len(results_slots)
            if na < 2 or nb < 2:
                results_slots.append((
                    cand,
                    sig,
                    {
                        "embed_dist": float("nan"),
                        "embed_prob": 0.5,
                        "sigma_a": float("nan"),
                        "sigma_b": float("nan"),
                        "n_valid_a": na,
                        "n_valid_b": nb,
                        "status": "insufficient_points",
                    },
                ))
            else:
                results_slots.append(None)
                valid_meta.append((slot_i, win_i, na, nb, cand, sig))
                idx_chunks.append(ua)
                idx_chunks.append(ub)

    if valid_meta:
        all_idx_np = np.concatenate(idx_chunks).astype(np.int64, copy=False)
        all_idx_t = torch.from_numpy(all_idx_np).to(dev, non_blocking=True)
        triples: List[torch.Tensor] = []
        off = 0
        for _slot_i, win_i, na, nb, _cand, _sig in valid_meta:
            seg = all_idx_t[off : off + na + nb]
            off += na + nb
            e_all = emb_flat_all[win_i].index_select(1, seg)
            ea = e_all[:, :na]
            eb = e_all[:, na:]
            mu_a = ea.mean(dim=1)
            mu_b = eb.mean(dim=1)
            dist_t = torch.linalg.vector_norm(mu_a - mu_b)
            sig_a_t = torch.linalg.vector_norm(ea - mu_a[:, None], dim=0).mean()
            sig_b_t = torch.linalg.vector_norm(eb - mu_b[:, None], dim=0).mean()
            triples.append(torch.stack((dist_t, sig_a_t, sig_b_t)))

        host_vals = torch.stack(triples, dim=0).cpu().tolist()
        inv_2sig2 = 1.0 / (2.0 * sigma * sigma)
        for (slot_i, _win_i, na, nb, cand, sig), (dist, sig_a, sig_b) in zip(valid_meta, host_vals):
            dist_f = float(dist)
            prob = float(np.exp(-(dist_f * dist_f) * inv_2sig2))
            results_slots[slot_i] = (
                cand,
                sig,
                {
                    "embed_dist": dist_f,
                    "embed_prob": prob,
                    "sigma_a": float(sig_a),
                    "sigma_b": float(sig_b),
                    "n_valid_a": na,
                    "n_valid_b": nb,
                    "status": "ok",
                },
            )

    return [r for r in results_slots if r is not None]


@torch.inference_mode()
def score_batch_flat_gpu(
    emb_f: torch.Tensor,
    batch_wins: List[Tuple[Tuple[int, int, int], List[Tuple[int, np.ndarray, np.ndarray]]]],
    *,
    sigma: float = DEFAULT_AFFINITY_SIGMA,
) -> List[Tuple[int, float, float, float, float, int, int]]:
    """Batched GPU-native seam scoring: ONE H2D index transfer + ONE D2H sync per batch."""
    dev = emb_f.device
    d_dim = emb_f.shape[1]
    emb_flat_all = emb_f.reshape(emb_f.shape[0], d_dim, -1)

    valid_meta: List[Tuple[int, int, int, int]] = []  # (seam_idx, win_i, na, nb)
    idx_chunks: List[np.ndarray] = []
    for win_i, (_low_xyz, seam_list) in enumerate(batch_wins):
        for si, ua, ub in seam_list:
            na, nb = int(ua.size), int(ub.size)
            valid_meta.append((si, win_i, na, nb))
            idx_chunks.append(ua)
            idx_chunks.append(ub)

    if not valid_meta:
        return []

    all_idx_np = np.concatenate(idx_chunks).astype(np.int64, copy=False)
    all_idx_t = torch.from_numpy(all_idx_np).to(dev, non_blocking=True)
    triples: List[torch.Tensor] = []
    off = 0
    for _si, win_i, na, nb in valid_meta:
        seg = all_idx_t[off : off + na + nb]
        off += na + nb
        e_all = emb_flat_all[win_i].index_select(1, seg)
        ea = e_all[:, :na]
        eb = e_all[:, na:]
        mu_a = ea.mean(dim=1)
        mu_b = eb.mean(dim=1)
        dist_t = torch.linalg.vector_norm(mu_a - mu_b)
        sig_a_t = torch.linalg.vector_norm(ea - mu_a[:, None], dim=0).mean()
        sig_b_t = torch.linalg.vector_norm(eb - mu_b[:, None], dim=0).mean()
        triples.append(torch.stack((dist_t, sig_a_t, sig_b_t)))

    host_vals = torch.stack(triples, dim=0).cpu().tolist()
    inv_2sig2 = 1.0 / (2.0 * sigma * sigma)
    out: List[Tuple[int, float, float, float, float, int, int]] = []
    for (si, _win_i, na, nb), (dist, sig_a, sig_b) in zip(valid_meta, host_vals):
        df = float(dist)
        prob = float(np.exp(-(df * df) * inv_2sig2))
        out.append((si, df, prob, float(sig_a), float(sig_b), na, nb))
    return out


def _centered_even_low_xyz(
    midpoint_xyz: Tuple[float, float, float],
    vol_shape_zyx: Tuple[int, int, int],
) -> Tuple[int, int, int]:
    vol_xyz = (vol_shape_zyx[2], vol_shape_zyx[1], vol_shape_zyx[0])
    out = []
    for m, limit in zip(midpoint_xyz, vol_xyz):
        lo = int(round(float(m) - SIDE / 2.0))
        lo = max(0, min(max(0, limit - SIDE), lo))
        lo = (lo // 2) * 2
        out.append(lo)
    return (out[0], out[1], out[2])


def _snapped_face_low_xyz(
    midpoint_xyz: Tuple[float, float, float],
    ca: np.ndarray,
    cb: np.ndarray,
    vol_shape_zyx: Tuple[int, int, int],
    *,
    origin_zyx: Tuple[int, int, int],
    phase_zyx: Tuple[int, int, int],
    cube_size: int,
    snap_stride: int,
) -> Optional[Tuple[int, int, int]]:
    """Snap a cross-face fallback seam onto a canonical stride-aligned face tile."""
    diff = [i for i in range(3) if int(cb[i]) != int(ca[i])]
    if len(diff) != 1:
        return None
    ax_zyx = diff[0]
    ax_xyz = 2 - ax_zyx
    c_hi = max(int(ca[ax_zyx]), int(cb[ax_zyx]))
    ph = int(phase_zyx[ax_zyx]) % cube_size
    if ph > 0:
        fc = int(origin_zyx[ax_zyx]) + ph + (c_hi - 1) * cube_size
    else:
        fc = int(origin_zyx[ax_zyx]) + c_hi * cube_size

    vol_xyz = (vol_shape_zyx[2], vol_shape_zyx[1], vol_shape_zyx[0])
    lo = [0, 0, 0]
    for a_xyz in range(3):
        coord = float(fc) if a_xyz == ax_xyz else float(midpoint_xyz[a_xyz])
        v = max(0, int(round((coord - HALF) / float(snap_stride))) * snap_stride)
        v = min(max(0, vol_xyz[a_xyz] - SIDE), v)
        lo[a_xyz] = (v // 2) * 2
    return (lo[0], lo[1], lo[2])


def _write_flat_scores(
    output: Path,
    fc: FlatCandidates,
    embed_dist: np.ndarray,
    embed_prob: np.ndarray,
    sigma_a: np.ndarray,
    sigma_b: np.ndarray,
    n_valid_a: np.ndarray,
    n_valid_b: np.ndarray,
    status_code: np.ndarray,
    source_code: np.ndarray,
    *,
    head_checkpoint: str,
    sigma: float,
    face_cache_stats: Optional[dict] = None,
    force_binary: bool = False,
    legacy_json: bool = False,
) -> dict:
    ok_mask = (status_code == 0) & np.isfinite(embed_dist)
    n_ok = int(ok_mask.sum())
    med_dist = float(np.median(embed_dist[ok_mask])) if n_ok > 0 else float("nan")
    meta: dict = {
        "schema_version": 1,
        "embed_checkpoint": str(head_checkpoint),
        "sigma": float(sigma),
        "n_total": int(fc.n),
        "n_ok": n_ok,
        "median_embed_dist": med_dist,
    }
    if face_cache_stats is not None:
        meta["face_cache_stats"] = face_cache_stats

    fs = FlatScores(
        meta=meta,
        u=fc.u,
        v=fc.v,
        cube_a=fc.cube_a,
        cube_b=fc.cube_b,
        frag_a=fc.frag_a,
        frag_b=fc.frag_b,
        embed_dist=embed_dist,
        embed_prob=embed_prob,
        sigma_a=sigma_a,
        sigma_b=sigma_b,
        n_valid_a=n_valid_a,
        n_valid_b=n_valid_b,
        status_code=status_code,
        source_code=source_code,
    )

    use_bin = force_binary or (output.suffix.lower() == ".bin" and not legacy_json)
    if use_bin:
        write_scores_binary(output, fs)
    else:
        has_custom_ids = False
        if fc.seam_ids is not None and fc.n > 0:
            check_idxs = range(fc.n) if fc.n <= 5000 else list(range(16)) + list(range(fc.n - 16, fc.n))
            for i in check_idxs:
                ca = fc.cube_a[i]
                cb = fc.cube_b[i]
                canon = f"{int(ca[0])}_{int(ca[1])}_{int(ca[2])}:{int(fc.frag_a[i])}__{int(cb[0])}_{int(cb[1])}_{int(cb[2])}:{int(fc.frag_b[i])}"
                if fc.seam_ids[i] != canon:
                    has_custom_ids = True
                    break
        if _seam_cpp_available() and not has_custom_ids and write_scores_json_cpp(output, fs):
            pass
        else:
            # Pure-Python fallback
            scores_d: Dict[str, dict] = {}
            for i in range(fc.n):
                sid = fc.get_seam_id(i)
                if ok_mask[i]:
                    rec = {
                        "embed_dist": float(embed_dist[i]),
                        "embed_prob": float(embed_prob[i]),
                        "sigma_a": float(sigma_a[i]),
                        "sigma_b": float(sigma_b[i]),
                        "n_valid_a": int(n_valid_a[i]),
                        "n_valid_b": int(n_valid_b[i]),
                        "status": "ok",
                        "u": int(fc.u[i]),
                        "v": int(fc.v[i]),
                    }
                    if source_code[i] == 1:
                        rec["source"] = "face_cache"
                    scores_d[sid] = rec
                else:
                    scores_d[sid] = {
                        "embed_dist": float("nan"),
                        "embed_prob": 0.5,
                        "sigma_a": float("nan"),
                        "sigma_b": float("nan"),
                        "n_valid_a": int(n_valid_a[i]),
                        "n_valid_b": int(n_valid_b[i]),
                        "status": "insufficient_points",
                        "u": int(fc.u[i]),
                        "v": int(fc.v[i]),
                    }
            out_obj = dict(meta)
            out_obj["scores"] = scores_d
            output.parent.mkdir(parents=True, exist_ok=True)
            tmp = output.with_suffix(output.suffix + ".tmp")
            tmp.write_text(json.dumps(out_obj, separators=(",", ":")), encoding="utf-8")
            os.replace(tmp, output)
    return meta


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--candidates", type=Path, required=True, help="seam_candidates.bin or seam_candidates.json")
    p.add_argument("--head-checkpoint", default=None, help="Trained embed2vx_best.pt checkpoint (for atlas-mini-h)")
    p.add_argument("--surface-model-checkpoint", default=None, help="Optional joint surface-model checkpoint (.pt)")
    p.add_argument("--model-type", choices=("auto", "atlas_mini_h", "surface_model"), default="auto")
    p.add_argument("--output", "--out", dest="output", type=Path, required=True, help="Output seam_embed_scores.bin or .json")
    p.add_argument("--binary", action="store_true", help="Force compact SEAMS001 binary output format")
    p.add_argument("--legacy-json", action="store_true", help="Force legacy JSON output even if path ends in .bin")
    p.add_argument("--scan-url", default=None, help="Override CT Zarr URL/path (defaults to candidates meta scan_url)")
    p.add_argument(
        "--face-embed-cache",
        type=Path,
        default=None,
        help="Optional O(16)-invariant cube-face sparse embedding cache dir from infer_fused --face-embed-cache",
    )
    p.add_argument(
        "--face-cache-min-pts",
        type=int,
        default=4,
        help="Minimum valid cached 2-vx voxels per side for a face-cache hit (default: 4; else GPU fallback)",
    )
    p.add_argument(
        "--face-cache-workers",
        type=int,
        default=12,
        help="Parallel shard reader threads for C++ face_embed_cache scorer (default: 12)",
    )
    p.add_argument(
        "--no-tangential-neighbors",
        action="store_true",
        help="Disable tangential stride-neighbor recovery in face_embed_cache lookup",
    )
    p.add_argument(
        "--window-snap-stride",
        type=int,
        default=0,
        help="Optional canonical face-tile stride for GPU fallback window deduplication (default: 0=exact centered)",
    )
    p.add_argument("--atlas-repo", default="/home/ubuntu/qual-reverse-eng/repos/atlas-mini-h")
    p.add_argument("--dinovol-path", default="/home/ubuntu/qual-reverse-eng/repos/atlas-mini-h/villa/dinovol")
    p.add_argument("--weights-path", default="/home/ubuntu/qual-reverse-eng/weights/atlas-mini-h/atlas-mini-h.safetensors")
    p.add_argument("--base-checkpoint", default="/home/ubuntu/qual-reverse-eng/weights/dinovol-781k/g256_compass_qknorm_checkpoint_step_781000.pt")
    p.add_argument("--sigma", type=float, default=DEFAULT_AFFINITY_SIGMA)
    p.add_argument("--batch-size", type=int, default=24, help="GPU batch size (24 optimal on GH200 BF16)")
    p.add_argument("--workers", type=int, default=48, help="Parallel S3 chunk fetch workers")
    p.add_argument("--max-cache-gb", type=float, default=32.0, help="In-memory LRU 128^3 CT chunk cache budget (GB)")
    p.add_argument("--reuse-scores", type=Path, default=None, help="Optional prior seam_embed_scores.json/.bin to reuse")
    p.add_argument("--resume", action="store_true", help="Resume from existing --output file if present")
    p.add_argument("--checkpoint-every", type=int, default=0, help="Atomic checkpoint interval in seams (default: 0=off)")
    p.add_argument("--compile", action="store_true", help="Enable torch.compile on embedding model")
    p.add_argument(
        "--compile-mode",
        choices=("default", "max-autotune-no-cudagraphs", "reduce-overhead", "max-autotune"),
        default="max-autotune-no-cudagraphs",
        help="torch.compile mode when --compile is set (default: max-autotune-no-cudagraphs)",
    )
    p.add_argument(
        "--inductor-cache-dir",
        default=None,
        help="Optional persistent TORCHINDUCTOR_CACHE_DIR to avoid cold recompile",
    )
    p.add_argument(
        "--channels-last-3d",
        action="store_true",
        help="Convert 3D conv decoder/embed head to channels_last_3d (NDHWC) for Hopper Tensor Cores",
    )
    p.add_argument(
        "--no-hopper-fast",
        action="store_true",
        help="Disable HopperFastSurfaceModel NDHWC Triton decoder acceleration",
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no-bf16", action="store_true")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    t_total = time.perf_counter()
    args = parse_args(argv)
    if args.inductor_cache_dir:
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(args.inductor_cache_dir)
    if not args.head_checkpoint and not args.surface_model_checkpoint and not args.face_embed_cache:
        raise ValueError("Specify --head-checkpoint, --surface-model-checkpoint, or --face-embed-cache")
    ckpt_label = str(
        args.surface_model_checkpoint
        or args.head_checkpoint
        or f"face_cache:{args.face_embed_cache}"
    )

    t_load0 = time.perf_counter()
    fc = read_candidates_any(args.candidates)
    scan_url = args.scan_url or fc.meta.get("scan_url")
    n = fc.n
    print(
        f"[seam_oracle] Loaded {n:,} candidate seams from {args.candidates} in {time.perf_counter() - t_load0:.2f}s",
        flush=True,
    )

    embed_dist = np.full(n, np.nan, dtype=np.float32)
    embed_prob = np.full(n, 0.5, dtype=np.float32)
    sigma_a = np.full(n, np.nan, dtype=np.float32)
    sigma_b = np.full(n, np.nan, dtype=np.float32)
    n_valid_a = np.zeros(n, dtype=np.uint16)
    n_valid_b = np.zeros(n, dtype=np.uint16)
    status_code = np.ones(n, dtype=np.uint8)   # 1=insufficient_points/unscored, 0=ok
    source_code = np.zeros(n, dtype=np.uint8)  # 0=gpu, 1=face_cache
    scored_mask = np.zeros(n, dtype=bool)

    if n == 0:
        _write_flat_scores(
            args.output, fc, embed_dist, embed_prob, sigma_a, sigma_b,
            n_valid_a, n_valid_b, status_code, source_code,
            head_checkpoint=ckpt_label, sigma=args.sigma,
            force_binary=args.binary, legacy_json=args.legacy_json,
        )
        return 0

    # Optional resume from existing output
    if args.resume and args.output.is_file():
        if is_binary_scores_file(args.output):
            prev_fs = read_scores_binary(args.output)
            if prev_fs.n == n and np.array_equal(prev_fs.frag_a, fc.frag_a) and np.array_equal(prev_fs.frag_b, fc.frag_b):
                embed_dist[:] = prev_fs.embed_dist
                embed_prob[:] = prev_fs.embed_prob
                sigma_a[:] = prev_fs.sigma_a
                sigma_b[:] = prev_fs.sigma_b
                n_valid_a[:] = prev_fs.n_valid_a
                n_valid_b[:] = prev_fs.n_valid_b
                status_code[:] = prev_fs.status_code
                source_code[:] = prev_fs.source_code
                scored_mask[:] = True
                print(f"[seam_oracle] Resumed {n:,} scores from binary {args.output}", flush=True)
        else:
            prev = json.loads(args.output.read_text(encoding="utf-8"))
            prev_scores = prev.get("scores", {})
            n_res = 0
            for i in range(n):
                rec = prev_scores.get(fc.get_seam_id(i))
                if rec is not None:
                    scored_mask[i] = True
                    n_res += 1
                    if rec.get("status") == "ok":
                        embed_dist[i] = float(rec["embed_dist"])
                        embed_prob[i] = float(rec["embed_prob"])
                        sigma_a[i] = float(rec.get("sigma_a", float("nan")))
                        sigma_b[i] = float(rec.get("sigma_b", float("nan")))
                        n_valid_a[i] = int(rec.get("n_valid_a", 0))
                        n_valid_b[i] = int(rec.get("n_valid_b", 0))
                        status_code[i] = 0
                        source_code[i] = 1 if rec.get("source") == "face_cache" else 0
            print(f"[seam_oracle] Resumed {n_res:,} previously scored seams from {args.output}", flush=True)

    # Phase 1: Parallel C++17 FaceEmbedCache CPU scoring
    face_cache_stats: Optional[dict] = None
    pending_mask = ~scored_mask
    if args.face_embed_cache is not None and np.any(pending_mask):
        if _seam_cpp_available():
            fc_dist, fc_prob, fc_sa, fc_sb, fc_na, fc_nb, fc_hit, face_cache_stats = score_seams_from_face_cache_fast(
                fc,
                args.face_embed_cache,
                sigma=args.sigma,
                min_valid_pts=args.face_cache_min_pts,
                try_tangential_neighbors=not args.no_tangential_neighbors,
                max_shard_workers=args.face_cache_workers,
                pending_mask=pending_mask,
            )
            hit_m = fc_hit == 1
            embed_dist[hit_m] = fc_dist[hit_m]
            embed_prob[hit_m] = fc_prob[hit_m]
            sigma_a[hit_m] = fc_sa[hit_m]
            sigma_b[hit_m] = fc_sb[hit_m]
            n_valid_a[hit_m] = fc_na[hit_m]
            n_valid_b[hit_m] = fc_nb[hit_m]
            status_code[hit_m] = 0
            source_code[hit_m] = 1
            scored_mask[hit_m] = True
        else:
            # Pure-Python fallback via perf_r2
            perf_r2_dir = str(Path(__file__).resolve().parent.parent / "perf_r2")
            if perf_r2_dir not in sys.path:
                sys.path.insert(0, perf_r2_dir)
            from face_embed_cache import score_seams_from_face_cache

            pend_idx = np.flatnonzero(pending_mask)
            pend_dicts = [
                {
                    "seam_id": fc.get_seam_id(int(i)),
                    "u": int(fc.u[i]),
                    "v": int(fc.v[i]),
                    "cube_a": fc.cube_a[i].tolist(),
                    "cube_b": fc.cube_b[i].tolist(),
                    "midpoint_xyz": fc.midpoint_xyz[i].tolist(),
                    "points_a_xyz": fc.pts_a_xyz[fc.pts_a_off[i] : fc.pts_a_off[i + 1]],
                    "points_b_xyz": fc.pts_b_xyz[fc.pts_b_off[i] : fc.pts_b_off[i + 1]],
                }
                for i in pend_idx
            ]
            fc_scores, _, face_cache_stats = score_seams_from_face_cache(
                pend_dicts, args.face_embed_cache, sigma=args.sigma, min_valid_pts=args.face_cache_min_pts
            )
            for i in pend_idx:
                rec = fc_scores.get(fc.get_seam_id(int(i)))
                if rec is not None:
                    embed_dist[i] = float(rec["embed_dist"])
                    embed_prob[i] = float(rec["embed_prob"])
                    sigma_a[i] = float(rec["sigma_a"])
                    sigma_b[i] = float(rec["sigma_b"])
                    n_valid_a[i] = int(rec["n_valid_a"])
                    n_valid_b[i] = int(rec["n_valid_b"])
                    status_code[i] = 0
                    source_code[i] = 1
                    scored_mask[i] = True

        print(
            f"[seam_oracle] FaceEmbedCache: {face_cache_stats['n_cached_hits']:,}/{face_cache_stats['n_total']:,} "
            f"({face_cache_stats['hit_rate_pct']:.2f}%) scored on CPU in {face_cache_stats['elapsed_s']:.2f}s "
            f"({face_cache_stats['seams_per_sec']:.0f} seams/s) | GPU fallback={face_cache_stats['n_fallback']:,}",
            flush=True,
        )

    pending_idx = np.flatnonzero(~scored_mask)
    if pending_idx.size == 0:
        out_meta = _write_flat_scores(
            args.output, fc, embed_dist, embed_prob, sigma_a, sigma_b,
            n_valid_a, n_valid_b, status_code, source_code,
            head_checkpoint=ckpt_label, sigma=args.sigma,
            face_cache_stats=face_cache_stats,
            force_binary=args.binary, legacy_json=args.legacy_json,
        )
        print(
            f"[seam_oracle] All {out_meta['n_total']:,} seams scored (0 GPU work!) in {time.perf_counter() - t_total:.2f}s "
            f"| ok={out_meta['n_ok']:,} | median_dist={out_meta['median_embed_dist']:.3f} -> {args.output}",
            flush=True,
        )
        return 0

    if not scan_url:
        raise ValueError("Missing scan_url in candidates metadata (pass --scan-url)")

    reader = ZarrCTReader(scan_url, use_l4_mask=False)
    vol_shape = reader.shape
    cached_reader = CachedCTBlockReader(reader, max_cache_gb=args.max_cache_gb)

    origin_zyx = tuple(int(v) for v in fc.meta.get("origin_zyx", (0, 0, 0)))
    phase_zyx = tuple(int(v) for v in fc.meta.get("phase_zyx", (0, 0, 0)))
    cube_size = int(fc.meta.get("cube_size", 640))
    snap_stride = int(args.window_snap_stride)

    # Pre-filter insufficient_points BEFORE GPU and group remaining fallback seams into
    # canonical stride-aligned face windows (or centered 128^3 fallback windows)
    win_groups: Dict[Tuple[int, int, int], List[Tuple[int, np.ndarray, np.ndarray]]] = {}
    n_insuff_skipped = 0
    n_snapped = 0
    n_to_score = 0

    for si_np in pending_idx:
        si = int(si_np)
        pa = fc.pts_a_xyz[fc.pts_a_off[si] : fc.pts_a_off[si + 1]]
        pb = fc.pts_b_xyz[fc.pts_b_off[si] : fc.pts_b_off[si + 1]]
        mid = (float(fc.midpoint_xyz[si, 0]), float(fc.midpoint_xyz[si, 1]), float(fc.midpoint_xyz[si, 2]))

        chosen_low: Optional[Tuple[int, int, int]] = None
        ua: Optional[np.ndarray] = None
        ub: Optional[np.ndarray] = None

        if snap_stride > 0:
            snap_low = _snapped_face_low_xyz(
                mid, fc.cube_a[si], fc.cube_b[si], vol_shape,
                origin_zyx=origin_zyx, phase_zyx=phase_zyx, cube_size=cube_size,
                snap_stride=snap_stride,
            )
            if snap_low is not None:
                ua_s = _unique_2vx_lin(snap_low, pa)
                ub_s = _unique_2vx_lin(snap_low, pb)
                if ua_s.size >= 4 and ub_s.size >= 4:
                    chosen_low = snap_low
                    ua, ub = ua_s, ub_s
                    n_snapped += 1

        if chosen_low is None:
            chosen_low = _centered_even_low_xyz(mid, vol_shape)
            ua = _unique_2vx_lin(chosen_low, pa)
            ub = _unique_2vx_lin(chosen_low, pb)

        if ua.size < 2 or ub.size < 2:
            # Skip GPU forward & S3 fetch completely for insufficient_points (100% bit-identical!)
            n_valid_a[si] = int(ua.size)
            n_valid_b[si] = int(ub.size)
            status_code[si] = 1
            embed_prob[si] = 0.5
            scored_mask[si] = True
            n_insuff_skipped += 1
            continue

        win_groups.setdefault(chosen_low, []).append((si, ua, ub))
        n_to_score += 1

    if n_insuff_skipped:
        print(
            f"[seam_oracle] Pre-filtered {n_insuff_skipped:,} insufficient_points seams (0 GPU/S3 work!)",
            flush=True,
        )

    if n_to_score == 0:
        out_meta = _write_flat_scores(
            args.output, fc, embed_dist, embed_prob, sigma_a, sigma_b,
            n_valid_a, n_valid_b, status_code, source_code,
            head_checkpoint=ckpt_label, sigma=args.sigma,
            face_cache_stats=face_cache_stats,
            force_binary=args.binary, legacy_json=args.legacy_json,
        )
        print(f"[seam_oracle] All {n:,} seams scored (0 GPU work!) -> {args.output}", flush=True)
        return 0

    if not args.head_checkpoint and not args.surface_model_checkpoint:
        raise ValueError(
            f"{n_to_score:,} fallback seams require GPU scoring, but neither --head-checkpoint "
            "nor --surface-model-checkpoint was provided"
        )

    uniq_windows = sorted(
        win_groups.items(),
        key=lambda kv: (kv[0][2] // 128, kv[0][1] // 128, kv[0][0] // 128, kv[0][2], kv[0][1], kv[0][0]),
    )
    print(
        f"[seam_oracle] GPU fallback: {n_to_score:,} seams -> {len(uniq_windows):,} unique 128^3 windows "
        f"({100.0 * (1.0 - len(uniq_windows) / max(n_to_score, 1)):.1f}% fewer GPU forwards, snapped={n_snapped:,})",
        flush=True,
    )

    device = torch.device(args.device)
    from fused_model import load_fused_model

    # Load uncompiled first so we can cast norm weights to BF16 cleanly before compile (fixes unfused rms_norm!)
    model, model_info = load_fused_model(
        model_type=args.model_type,
        surface_model_checkpoint=args.surface_model_checkpoint,
        atlas_repo=args.atlas_repo,
        dinovol_path=args.dinovol_path,
        weights_path=args.weights_path,
        base_checkpoint=args.base_checkpoint,
        head_checkpoint=args.head_checkpoint,
        device=device,
        compile_model=False,
        compile_mode=args.compile_mode,
        channels_last_3d=args.channels_last_3d,
    )
    use_bf16 = (not args.no_bf16) and (device.type == "cuda")
    used_hopper_fast = False
    if (
        use_bf16
        and (not args.no_hopper_fast)
        and model_info.get("model_type") == "surface_model"
        and hasattr(model, "inner")
    ):
        try:
            _s1_dir = Path(__file__).resolve().parent.parent / "stage1_infer"
            if str(_s1_dir) not in sys.path:
                sys.path.insert(0, str(_s1_dir))
            from hopper_fast_decoder import HopperFastSurfaceModel
            model = HopperFastSurfaceModel(
                model.inner,
                compile_backbone=bool(args.compile),
                backbone_compile_mode="default",
            )
            used_hopper_fast = True
            model_info["hopper_fast_decoder"] = True
            model_info["compiled"] = bool(args.compile)
        except Exception as exc:
            print(f"[seam_oracle] HopperFastSurfaceModel unavailable ({exc}); falling back to standard model", flush=True)

    if not used_hopper_fast:
        if use_bf16:
            # Cast RMSNorm/LayerNorm parameters inside backbone to BF16 to dispatch Hopper fused RMSNorm kernel!
            n_cast = 0
            for mod in model.modules():
                cls_name = mod.__class__.__name__.lower()
                if "rmsnorm" in cls_name or "rms_norm" in cls_name:
                    mod.to(dtype=torch.bfloat16)
                    n_cast += 1
            if n_cast:
                model_info["rmsnorm_bf16_modules"] = n_cast

        if args.compile:
            import torch._inductor.config as inductor_cfg
            inductor_cfg.emulate_precision_casts = True
            model = torch.compile(model, mode=args.compile_mode)
            model_info["compiled"] = True
            model_info["compile_mode"] = args.compile_mode
    print(f"[seam_oracle] Loaded unified model: {model_info}", flush=True)

    bs = args.batch_size
    batches = [uniq_windows[i : i + bs] for i in range(0, len(uniq_windows), bs)]

    t0 = time.perf_counter()
    scored_now = 0
    last_ckpt = 0
    use_pin = device.type == "cuda"

    host_slots = [
        torch.empty((bs, SIDE, SIDE, SIDE), dtype=torch.uint8, pin_memory=use_pin)
        for _ in range(2)
    ]
    host_bufs = [t.numpy() for t in host_slots]
    slot_h2d_events: List[Optional[torch.cuda.Event]] = [None, None]
    ckpt_fut = None

    with ThreadPoolExecutor(max_workers=args.workers) as fetch_pool, \
         ThreadPoolExecutor(max_workers=1) as batch_prefetcher, \
         ThreadPoolExecutor(max_workers=1) as ckpt_pool:
        def _load_batch_into_slot(b_wins, slot_idx: int):
            ev = slot_h2d_events[slot_idx]
            if ev is not None:
                ev.synchronize()
                slot_h2d_events[slot_idx] = None
            ct_list = list(fetch_pool.map(lambda kv: cached_reader.fetch_window_128(kv[0]), b_wins))
            buf = host_bufs[slot_idx]
            for i_w, arr_w in enumerate(ct_list):
                buf[i_w] = arr_w
            return slot_idx, len(ct_list)

        next_fut = batch_prefetcher.submit(_load_batch_into_slot, batches[0], 0)
        for b_idx, batch_wins in enumerate(batches):
            slot_idx, cur_b = next_fut.result()
            pad_tail = bool(args.compile and cur_b < bs)
            if pad_tail:
                host_slots[slot_idx][cur_b:bs].copy_(
                    host_slots[slot_idx][0:1].expand(bs - cur_b, -1, -1, -1)
                )
                t_in = host_slots[slot_idx].to(device, non_blocking=True)
            else:
                t_in = host_slots[slot_idx][:cur_b].to(device, non_blocking=True)
            if use_pin:
                ev = torch.cuda.Event()
                ev.record()
                slot_h2d_events[slot_idx] = ev
            if b_idx + 1 < len(batches):
                next_fut = batch_prefetcher.submit(_load_batch_into_slot, batches[b_idx + 1], 1 - slot_idx)

            with torch.inference_mode():
                if use_bf16:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        _b, _n, emb = model(t_in)
                else:
                    _b, _n, emb = model(t_in)
                if pad_tail:
                    emb = emb[:cur_b]
                emb_f = emb.float()
                batch_res = score_batch_flat_gpu(emb_f, batch_wins, sigma=args.sigma)
                for si, df, prob, sa, sb, na, nb in batch_res:
                    embed_dist[si] = df
                    embed_prob[si] = prob
                    sigma_a[si] = sa
                    sigma_b[si] = sb
                    n_valid_a[si] = na
                    n_valid_b[si] = nb
                    status_code[si] = 0
                    source_code[si] = 0
                    scored_mask[si] = True
                    scored_now += 1

            if (b_idx + 1) % 25 == 0 or b_idx + 1 == len(batches):
                dt = time.perf_counter() - t0
                rate = scored_now / max(dt, 1e-6)
                eta_m = (n_to_score - scored_now) / max(rate, 1e-6) / 60.0
                hit_pct = 100.0 * cached_reader.hits / max(cached_reader.hits + cached_reader.misses, 1)
                print(
                    f"[seam_oracle] {scored_now:,}/{n_to_score:,} seams ({rate:.1f} seams/s, eta={eta_m:.1f}m, "
                    f"chunk_cache_hit={hit_pct:.1f}%, uniq_chunks={cached_reader.misses:,})",
                    flush=True,
                )
            if args.checkpoint_every > 0 and (scored_now - last_ckpt) >= args.checkpoint_every:
                if ckpt_fut is not None:
                    ckpt_fut.result()
                ckpt_fut = ckpt_pool.submit(
                    _write_flat_scores,
                    args.output, fc,
                    embed_dist.copy(), embed_prob.copy(), sigma_a.copy(), sigma_b.copy(),
                    n_valid_a.copy(), n_valid_b.copy(), status_code.copy(), source_code.copy(),
                    head_checkpoint=ckpt_label, sigma=args.sigma,
                    face_cache_stats=face_cache_stats,
                    force_binary=args.binary, legacy_json=args.legacy_json,
                )
                last_ckpt = scored_now

        if ckpt_fut is not None:
            ckpt_fut.result()

    out_meta = _write_flat_scores(
        args.output, fc, embed_dist, embed_prob, sigma_a, sigma_b,
        n_valid_a, n_valid_b, status_code, source_code,
        head_checkpoint=ckpt_label, sigma=args.sigma,
        face_cache_stats=face_cache_stats,
        force_binary=args.binary, legacy_json=args.legacy_json,
    )
    print(
        f"[seam_oracle] DONE in {time.perf_counter() - t_total:.1f}s (gpu={time.perf_counter() - t0:.1f}s) "
        f"| ok={out_meta['n_ok']:,}/{out_meta['n_total']:,} "
        f"| median_dist={out_meta['median_embed_dist']:.3f} | uniq_chunks={cached_reader.misses:,} -> {args.output}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
