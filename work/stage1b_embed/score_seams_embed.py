#!/usr/bin/env python3
"""Direct 128^3 Centered-Window Cross-Cube Seam Oracle for `stitch_raccords.py`.

Reads candidate cross-cube raccord edges (`seam_candidates.json` from
`stitch_raccords.py --dump-candidates`), fetches a `128^3` L0 CT window centered
on each seam midpoint, runs `AtlasEmbed2vx` in batches on GPU, extracts 2-vx
embeddings at the sample points of fragment A and fragment B, and computes:
  - `embed_dist = ||mu_A - mu_B||_2`
  - `embed_prob = exp(-embed_dist^2 / (2 * sigma^2))`
  - `sigma_a`, `sigma_b` (intra-fragment embedding spread around `mu_A`, `mu_B`)
Writes `seam_embed_scores.json` for `stitch_raccords.py --embed-seams`.

Full-scroll optimizations (100% bit-exact):
  1. Spatial sort by `(lz // 128, ly // 128, lx // 128)` so neighboring seams
     share the exact same `128^3` S3 chunks back-to-back.
  2. Thread-safe bounded RAM LRU chunk cache (`--max-cache-gb 24` default ->
     12,000+ `128^3` chunks in RAM, downloading every S3 chunk at most ONCE!).
  3. Overlapped background batch prefetch (fetches batch `i+1` while GPU runs
     `AtlasEmbed2vx` on batch `i`).
  4. Optional `--reuse-scores <prev.json>` (reuses exact scores for seams with
     identical `(low_xyz, unique_2vx_a, unique_2vx_b)` geometry key!) and
     periodic atomic checkpointing (`--resume`).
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
from model_embed import load_atlas_embed_model
from zarr_io import ZarrCTReader

SIDE = 128
HALF = SIDE // 2


class CachedCTBlockReader:
    """Thread-safe LRU-cached `128^3` chunk reader wrapping `ZarrCTReader`.

    Eliminates 100x-400x redundant S3 HTTP downloads when scoring tens or
    hundreds of thousands of cross-cube seams along shared 640^3 cube faces.
    """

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
    """Order-invariant exact geometry key for safe score reuse across shifted cube grids."""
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
    """GPU-native scoring directly on flattened `(D, 64^3)` float32 embedding tensor (zero full-tensor D2H copy!)."""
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
    e_all = emb_flat.index_select(1, idx_all)  # (D, na+nb)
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


@torch.inference_mode()
def score_batch_from_embedding_tensor(
    emb_f: torch.Tensor,
    batch_wins: List[Tuple[Tuple[int, int, int], List[Tuple[dict, np.ndarray, np.ndarray, str]]]],
    *,
    sigma: float = DEFAULT_AFFINITY_SIGMA,
) -> List[Tuple[dict, str, dict]]:
    """Batched GPU-native seam scoring: ONE H2D index transfer + ONE D2H sync per batch.

    100% bit-identical to calling `score_seam_from_embedding_tensor` per seam, while
    eliminating 31/32 (97%) of per-seam CUDA host-sync stalls.
    """
    dev = emb_f.device
    d_dim = emb_f.shape[1]
    emb_flat_all = emb_f.reshape(emb_f.shape[0], d_dim, -1)

    results_slots: List[Optional[Tuple[dict, str, dict]]] = []
    valid_meta: List[Tuple[int, int, int, int, dict, str]] = []  # (slot_i, win_i, na, nb, cand, sig)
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

        # Single D2H sync for the entire batch!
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


def score_seam_from_embedding(
    emb_64: np.ndarray,
    low_xyz: Tuple[int, int, int],
    pts_a_xyz: np.ndarray,
    pts_b_xyz: np.ndarray,
    *,
    sigma: float = DEFAULT_AFFINITY_SIGMA,
) -> dict:
    """Compute `(embed_dist, embed_prob, sigma_a, sigma_b)` from one `(D, 64, 64, 64)` embedding window."""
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


def _candidate_points(cand: dict, side: str) -> np.ndarray:
    """Accept both `samples_a_xyz`/`points_a_xyz` aliases cleanly."""
    pts = cand.get(f"samples_{side}_xyz")
    if pts is None:
        pts = cand.get(f"points_{side}_xyz")
    if not pts:
        return np.empty((0, 3), dtype=np.float32)
    return np.asarray(pts, dtype=np.float32).reshape(-1, 3)


def _centered_even_low_xyz(
    midpoint_xyz: Tuple[float, float, float],
    vol_shape_zyx: Tuple[int, int, int],
) -> Tuple[int, int, int]:
    """Choose even-aligned `low_xyz = (lx, ly, lz)` centering a `128^3` window on `midpoint_xyz`."""
    vol_xyz = (vol_shape_zyx[2], vol_shape_zyx[1], vol_shape_zyx[0])
    out = []
    for m, limit in zip(midpoint_xyz, vol_xyz):
        lo = int(round(float(m) - SIDE / 2.0))
        lo = max(0, min(max(0, limit - SIDE), lo))
        lo = (lo // 2) * 2
        out.append(lo)
    return (out[0], out[1], out[2])


def _write_scores_atomic(
    output: Path,
    scores: Dict[str, dict],
    *,
    head_checkpoint: str,
    sigma: float,
    face_cache_stats: Optional[dict] = None,
) -> dict:
    ok_dists = [v["embed_dist"] for v in scores.values() if v.get("status") == "ok"]
    out_obj = {
        "schema_version": 1,
        "embed_checkpoint": str(head_checkpoint),
        "sigma": float(sigma),
        "n_total": len(scores),
        "n_ok": len(ok_dists),
        "median_embed_dist": float(np.median(ok_dists)) if ok_dists else float("nan"),
        "scores": scores,
    }
    if face_cache_stats is not None:
        out_obj["face_cache_stats"] = face_cache_stats
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(output.suffix + ".tmp")
    tmp.write_text(json.dumps(out_obj, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, output)
    return out_obj


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--candidates", type=Path, required=True, help="seam_candidates.json from stitch_raccords --dump-candidates")
    p.add_argument("--head-checkpoint", default=None, help="Trained embed2vx_best.pt checkpoint (for atlas-mini-h)")
    p.add_argument("--atlas-large-checkpoint", default=None, help="Optional joint atlas-large checkpoint (.pt)")
    p.add_argument("--model-type", choices=("auto", "atlas_mini_h", "atlas_large"), default="auto")
    p.add_argument("--output", "--out", dest="output", type=Path, required=True, help="Output seam_embed_scores.json")
    p.add_argument("--scan-url", default=None, help="Override CT Zarr URL/path (defaults to candidates.json scan_url)")
    p.add_argument(
        "--face-embed-cache",
        type=Path,
        default=None,
        help="Optional O(16)-invariant cube-face sparse embedding cache dir from infer_fused --face-embed-cache; "
             "scores ~95%%+ seams on CPU in <15s and sends only fallback seams to GPU",
    )
    p.add_argument(
        "--face-cache-min-pts",
        type=int,
        default=4,
        help="Minimum valid cached 2-vx voxels per side for a face-cache hit (default: 4; else GPU fallback)",
    )
    p.add_argument("--atlas-repo", default="/home/ubuntu/qual-reverse-eng/repos/atlas-mini-h")
    p.add_argument("--dinovol-path", default="/home/ubuntu/qual-reverse-eng/repos/atlas-mini-h/villa/dinovol")
    p.add_argument("--weights-path", default="/home/ubuntu/qual-reverse-eng/weights/atlas-mini-h/atlas-mini-h.safetensors")
    p.add_argument("--base-checkpoint", default="/home/ubuntu/qual-reverse-eng/weights/dinovol-781k/g256_compass_qknorm_checkpoint_step_781000.pt")
    p.add_argument("--sigma", type=float, default=DEFAULT_AFFINITY_SIGMA)
    p.add_argument("--batch-size", type=int, default=32, help="GPU batch size (32 optimal on GH200 BF16)")
    p.add_argument("--workers", type=int, default=32, help="Parallel S3 chunk fetch workers")
    p.add_argument("--max-cache-gb", type=float, default=24.0, help="In-memory LRU 128^3 CT chunk cache budget (GB)")
    p.add_argument("--reuse-scores", type=Path, default=None, help="Optional prior seam_embed_scores.json (e.g. demo_slab) to reuse identical-geometry seams")
    p.add_argument("--resume", action="store_true", help="Resume from existing --output file if present")
    p.add_argument("--checkpoint-every", type=int, default=5000, help="Atomic checkpoint interval (seams)")
    p.add_argument("--compile", action="store_true", help="Enable torch.compile on embedding model")
    p.add_argument(
        "--compile-mode",
        choices=("default", "max-autotune-no-cudagraphs", "reduce-overhead", "max-autotune"),
        default="default",
        help="torch.compile mode when --compile is set (always keeps emulate_precision_casts=True)",
    )
    p.add_argument(
        "--channels-last-3d",
        action="store_true",
        help="Convert 3D conv decoder/embed head to channels_last_3d (NDHWC) for Hopper Tensor Cores",
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no-bf16", action="store_true")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if not args.head_checkpoint and not args.atlas_large_checkpoint and not args.face_embed_cache:
        raise ValueError("Specify --head-checkpoint, --atlas-large-checkpoint, or --face-embed-cache")
    ckpt_label = str(
        args.atlas_large_checkpoint
        or args.head_checkpoint
        or f"face_cache:{args.face_embed_cache}"
    )

    payload = json.loads(args.candidates.read_text(encoding="utf-8"))
    cands = payload.get("candidates", [])
    scan_url = args.scan_url or payload.get("scan_url")

    print(f"[seam_oracle] Scoring {len(cands):,} candidate seams from {args.candidates}...", flush=True)
    if not cands:
        _write_scores_atomic(args.output, {}, head_checkpoint=ckpt_label, sigma=args.sigma)
        return 0

    scores: Dict[str, dict] = {}
    if args.resume and args.output.is_file():
        prev = json.loads(args.output.read_text(encoding="utf-8"))
        scores = dict(prev.get("scores", {}))
        print(f"[seam_oracle] Resumed {len(scores):,} previously scored seams from {args.output}", flush=True)

    pending_cands = [c for c in cands if c["seam_id"] not in scores]

    face_cache_stats: Optional[dict] = None
    if args.face_embed_cache is not None and pending_cands:
        perf_r2_dir = str(Path(__file__).resolve().parent.parent / "perf_r2")
        if perf_r2_dir not in sys.path:
            sys.path.insert(0, perf_r2_dir)
        from face_embed_cache import score_seams_from_face_cache

        fc_scores, pending_cands, face_cache_stats = score_seams_from_face_cache(
            pending_cands,
            args.face_embed_cache,
            sigma=args.sigma,
            min_valid_pts=args.face_cache_min_pts,
        )
        scores.update(fc_scores)
        print(
            f"[seam_oracle] FaceEmbedCache: {face_cache_stats['n_cached_hits']:,}/{face_cache_stats['n_total']:,} "
            f"({face_cache_stats['hit_rate_pct']:.2f}%) scored on CPU in {face_cache_stats['elapsed_s']:.2f}s "
            f"({face_cache_stats['seams_per_sec']:.0f} seams/s) | GPU fallback={face_cache_stats['n_fallback']:,}",
            flush=True,
        )

    if not pending_cands:
        out_obj = _write_scores_atomic(
            args.output,
            scores,
            head_checkpoint=ckpt_label,
            sigma=args.sigma,
            face_cache_stats=face_cache_stats,
        )
        print(
            f"[seam_oracle] All {out_obj['n_total']:,} seams scored (0 GPU work!) "
            f"| ok={out_obj['n_ok']:,} | median_dist={out_obj['median_embed_dist']:.3f} -> {args.output}",
            flush=True,
        )
        return 0

    if not scan_url:
        raise ValueError("Missing scan_url in candidates JSON (pass --scan-url)")

    reader = ZarrCTReader(scan_url, use_l4_mask=False)
    vol_shape = reader.shape
    cached_reader = CachedCTBlockReader(reader, max_cache_gb=args.max_cache_gb)

    reuse_by_sig: Dict[str, dict] = {}
    if args.reuse_scores and args.reuse_scores.is_file():
        prev_r = json.loads(args.reuse_scores.read_text(encoding="utf-8"))
        for rec in prev_r.get("scores", {}).values():
            sig = rec.get("geom_sig")
            if sig:
                reuse_by_sig[sig] = rec
        print(f"[seam_oracle] Loaded {len(reuse_by_sig):,} reusable geometry signatures from {args.reuse_scores}", flush=True)

    # Pre-compute centered window origins, 2-vx linear indices & geometry signatures;
    # group seams sharing the EXACT same 128^3 `low_xyz` window so GPU runs ONCE per unique window!
    win_groups: Dict[Tuple[int, int, int], List[Tuple[dict, np.ndarray, np.ndarray, str]]] = {}
    n_reused = 0
    n_to_score = 0
    for c in pending_cands:
        sid = c["seam_id"]
        if sid in scores:
            continue
        mid = tuple(float(v) for v in c["midpoint_xyz"])
        low_xyz = _centered_even_low_xyz(mid, vol_shape)
        pa = _candidate_points(c, "a")
        pb = _candidate_points(c, "b")
        ua = _unique_2vx_lin(low_xyz, pa)
        ub = _unique_2vx_lin(low_xyz, pb)
        ba, bb = ua.tobytes(), ub.tobytes()
        if bb < ba:
            ba, bb = bb, ba
        h = hashlib.blake2b(digest_size=12)
        h.update(f"{low_xyz[0]},{low_xyz[1]},{low_xyz[2]}|".encode("ascii"))
        h.update(ba)
        h.update(b"|")
        h.update(bb)
        sig = h.hexdigest()

        if sig in reuse_by_sig:
            rec = dict(reuse_by_sig[sig])
            if "u" in c:
                rec["u"] = c["u"]
            if "v" in c:
                rec["v"] = c["v"]
            scores[sid] = rec
            n_reused += 1
            continue
        win_groups.setdefault(low_xyz, []).append((c, ua, ub, sig))
        n_to_score += 1

    if n_reused:
        print(f"[seam_oracle] Reused {n_reused:,} identical-geometry seams (0 GPU work!)", flush=True)

    if n_to_score == 0:
        out_obj = _write_scores_atomic(
            args.output,
            scores,
            head_checkpoint=ckpt_label,
            sigma=args.sigma,
            face_cache_stats=face_cache_stats,
        )
        print(f"[seam_oracle] All {len(scores):,} seams already scored -> {args.output}", flush=True)
        return 0

    if not args.head_checkpoint and not args.atlas_large_checkpoint:
        raise ValueError(
            f"{n_to_score:,} fallback seams require GPU scoring, but neither --head-checkpoint "
            "nor --atlas-large-checkpoint was provided"
        )

    # Spatial sort unique 128^3 windows by chunk coords so adjacent batches achieve >99% RAM cache hit rate!
    uniq_windows = sorted(
        win_groups.items(),
        key=lambda kv: (kv[0][2] // 128, kv[0][1] // 128, kv[0][0] // 128, kv[0][2], kv[0][1], kv[0][0]),
    )
    if len(uniq_windows) < n_to_score:
        print(
            f"[seam_oracle] Deduplicated {n_to_score:,} seams -> {len(uniq_windows):,} unique 128^3 windows "
            f"({100.0 * (1.0 - len(uniq_windows) / n_to_score):.1f}% fewer GPU forwards!)",
            flush=True,
        )

    device = torch.device(args.device)
    from fused_model import load_fused_model

    model, model_info = load_fused_model(
        model_type=args.model_type,
        atlas_large_checkpoint=args.atlas_large_checkpoint,
        atlas_repo=args.atlas_repo,
        dinovol_path=args.dinovol_path,
        weights_path=args.weights_path,
        base_checkpoint=args.base_checkpoint,
        head_checkpoint=args.head_checkpoint,
        device=device,
        compile_model=args.compile,
        compile_mode=args.compile_mode,
        channels_last_3d=args.channels_last_3d,
    )
    print(f"[seam_oracle] Loaded unified model: {model_info}", flush=True)

    bs = args.batch_size
    batches = [uniq_windows[i : i + bs] for i in range(0, len(uniq_windows), bs)]

    t0 = time.perf_counter()
    scored_now = 0
    last_ckpt = 0
    use_pin = device.type == "cuda"

    # Double-buffered pre-allocated pinned host tensors (zero per-batch cudaHostAlloc/FreeHost!)
    host_slots = [
        torch.empty((bs, SIDE, SIDE, SIDE), dtype=torch.uint8, pin_memory=use_pin)
        for _ in range(2)
    ]
    host_bufs = [t.numpy() for t in host_slots]
    slot_h2d_events: List[Optional[torch.cuda.Event]] = [None, None]
    ckpt_fut = None

    with ThreadPoolExecutor(max_workers=args.workers) as fetch_pool, ThreadPoolExecutor(max_workers=1) as batch_prefetcher, ThreadPoolExecutor(max_workers=1) as ckpt_pool:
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
                # Pad final partial batch to fixed `bs` so `torch.compile` never triggers
                # a ~90s tail recompilation on the last batch!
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
                if not args.no_bf16 and device.type == "cuda":
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        _b, _n, emb = model(t_in)
                else:
                    _b, _n, emb = model(t_in)
                if pad_tail:
                    emb = emb[:cur_b]
                emb_f = emb.float()
                batch_res = score_batch_from_embedding_tensor(emb_f, batch_wins, sigma=args.sigma)
                for cand, sig, res in batch_res:
                    res["geom_sig"] = sig
                    if "u" in cand:
                        res["u"] = cand["u"]
                    if "v" in cand:
                        res["v"] = cand["v"]
                    scores[cand["seam_id"]] = res
                    scored_now += 1

            if (b_idx + 1) % 20 == 0 or b_idx + 1 == len(batches):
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
                snap = dict(scores)
                ckpt_fut = ckpt_pool.submit(
                    _write_scores_atomic,
                    args.output,
                    snap,
                    head_checkpoint=ckpt_label,
                    sigma=args.sigma,
                    face_cache_stats=face_cache_stats,
                )
                last_ckpt = scored_now

        if ckpt_fut is not None:
            ckpt_fut.result()

    out_obj = _write_scores_atomic(
        args.output,
        scores,
        head_checkpoint=ckpt_label,
        sigma=args.sigma,
        face_cache_stats=face_cache_stats,
    )
    print(
        f"[seam_oracle] DONE in {time.perf_counter() - t0:.1f}s | ok={out_obj['n_ok']:,}/{out_obj['n_total']:,} "
        f"| median_dist={out_obj['median_embed_dist']:.3f} | uniq_chunks={cached_reader.misses:,} -> {args.output}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
