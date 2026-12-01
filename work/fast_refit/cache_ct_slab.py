#!/usr/bin/env python3
"""Local NVMe OME-Zarr v2 CT Cache for Instant Zero-S3 Z-Band Refits.

Mirrors selected Z-bands (or 3D bboxes) of a remote HTTP/S3 uint8 OME-Zarr v2 CT
volume (e.g. PHerc0211 L0 `19416x7948x7948`) onto local GH200 NVMe SSD while
preserving the EXACT full-scroll global coordinate system and Zarr v2 schema:

    <cache_dir>/
      .zgroup
      .zattrs
      0/
        .zarray          # exact remote shape/chunks/dtype/dimension_separator
        <cz>/<cy>/<cx>   # byte-for-byte identical raw chunks (or optional lz4)
      4/
        .zarray          # full L4 pyramid for instant foreground-mask air skipping
        ...
      cache_manifest.json

Why mirroring the exact OME-Zarr layout wins:
  1. Zero coordinate offsets: every downstream consumer (`infer_fused.py`,
     `score_seams_embed.py`, `export_and_render.py`, `run_studio_on_feuilles.py`,
     `fast_studio.py`) accepts `--ct-url <cache_dir>/0` directly with ZERO code changes!
  2. Additive & idempotent across multiple Z-bands: caching Slab A and Slab B into
     the same `runs/ct_cache_pherc0211/` directory shares L4 metadata and skips any
     already-downloaded chunks.
  3. L4 foreground filtering skips ~45-55% empty air chunks, saving disk & time.
  4. Hard disk-headroom guard (`--min-free-gb`, default 450 GB) prevents filling SSD.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import product
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi

DEFAULT_PHERC0211_CT_URL = (
    "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0211/volumes/"
    "20250821151803-9.362um-1.2m-113keV-masked.zarr/0"
)
DEFAULT_CACHE_DIR = Path("/home/ubuntu/qual-reverse-eng/runs/ct_cache_pherc0211")
BBox6 = Tuple[int, int, int, int, int, int]


def _make_http_session(max_pool: int = 32):
    try:
        import urllib3

        return urllib3.PoolManager(
            num_pools=8,
            maxsize=max(8, int(max_pool)),
            headers={"User-Agent": "qual-reverse-eng-ct-cache/1.0"},
        )
    except ImportError:
        return None


def _read_source_bytes(
    base_source: str,
    relpath: str,
    *,
    pool=None,
    retries: int = 6,
    timeout: float = 45.0,
) -> Optional[bytes]:
    """Read raw bytes from HTTP(S) URL or local filesystem path; returns None on 404/absent."""
    is_remote = base_source.startswith(("http://", "https://"))
    if not is_remote:
        p = Path(base_source) / relpath
        if not p.exists():
            return None
        return p.read_bytes()

    url = f"{base_source.rstrip('/')}/{relpath.lstrip('/')}"
    for attempt in range(retries):
        try:
            if pool is not None:
                resp = pool.request("GET", url, timeout=timeout, retries=False)
                if resp.status == 200:
                    return resp.data
                if resp.status in (403, 404):
                    return None
            else:
                with urllib.request.urlopen(url, timeout=timeout) as r:
                    return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                return None
        except Exception:
            pass
        time.sleep(min(8.0, 0.4 * (attempt + 1)))
    raise RuntimeError(f"Failed fetching {url} after {retries} retries")


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}.{threading.get_ident()}")
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    _atomic_write_bytes(path, json.dumps(payload, indent=2).encode("utf-8"))


def _chunk_relpath(key: Tuple[int, int, int], sep: str) -> str:
    return sep.join((str(key[0]), str(key[1]), str(key[2])))


def _resolve_root_and_level(source: str) -> Tuple[str, str]:
    """Split `.../foo.zarr/0` into `(root='.../foo.zarr', level='0')`."""
    s = source.rstrip("/")
    if s.endswith("/0"):
        return s[:-2], "0"
    return s, ""


def _load_or_mirror_l4(
    src_root: str,
    cache_root: Path,
    *,
    ct_threshold: int = 5,
    dilate_voxels: int = 2,
    pool=None,
    workers: int = 12,
    write_files: bool = True,
) -> Tuple[Optional[np.ndarray], Tuple[int, int, int]]:
    """Mirror OME-Zarr level `4/` locally and return `(dilated_fg_mask, l4_shape)`."""
    l4_src = f"{src_root}/4"
    zarr_raw = _read_source_bytes(l4_src, ".zarray", pool=pool)
    if zarr_raw is None:
        return None, (0, 0, 0)

    spec = json.loads(zarr_raw.decode("utf-8"))
    shape = tuple(int(v) for v in spec["shape"])
    chunks = tuple(int(v) for v in spec["chunks"])
    sep = str(spec.get("dimension_separator", "."))
    order = str(spec.get("order", "C"))
    dtype = np.dtype(spec["dtype"])
    codec = None
    if spec.get("compressor"):
        from numcodecs import get_codec

        codec = get_codec(spec["compressor"])

    l4_dst = cache_root / "4"
    if write_files:
        _atomic_write_bytes(l4_dst / ".zarray", zarr_raw)

    cz_n = (shape[0] + chunks[0] - 1) // chunks[0]
    cy_n = (shape[1] + chunks[1] - 1) // chunks[1]
    cx_n = (shape[2] + chunks[2] - 1) // chunks[2]
    all_keys = list(product(range(cz_n), range(cy_n), range(cx_n)))

    vol = np.zeros(shape, dtype=dtype)

    def _fetch_l4(k: Tuple[int, int, int]):
        rel = _chunk_relpath(k, sep)
        local_p = l4_dst / rel
        if local_p.exists() and local_p.stat().st_size > 0:
            raw = local_p.read_bytes()
        else:
            raw = _read_source_bytes(l4_src, rel, pool=pool)
            if raw is not None and write_files:
                _atomic_write_bytes(local_p, raw)
        if raw is None:
            return k, None
        dec = codec.decode(raw) if codec is not None else raw
        arr = np.frombuffer(dec, dtype=dtype).reshape(chunks, order=order)
        return k, arr

    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(all_keys)))) as ex:
        for (cz, cy, cx), blk in ex.map(_fetch_l4, all_keys):
            if blk is None:
                continue
            z0, z1 = cz * chunks[0], min(shape[0], (cz + 1) * chunks[0])
            y0, y1 = cy * chunks[1], min(shape[1], (cy + 1) * chunks[1])
            x0, x1 = cx * chunks[2], min(shape[2], (cx + 1) * chunks[2])
            vol[z0:z1, y0:y1, x0:x1] = blk[: z1 - z0, : y1 - y0, : x1 - x0]

    fg = vol > int(ct_threshold)
    if dilate_voxels > 0:
        fg = ndi.binary_dilation(fg, iterations=int(dilate_voxels))
    return fg, shape


def enumerate_fg_chunks_for_bboxes(
    l0_shape: Tuple[int, int, int],
    l0_chunks: Tuple[int, int, int],
    bboxes: Sequence[BBox6],
    *,
    l4_mask: Optional[np.ndarray] = None,
    l4_shape: Tuple[int, int, int] = (0, 0, 0),
    pad_chunks: int = 1,
) -> Tuple[List[Tuple[int, int, int]], int]:
    """Return `(sorted_fg_chunk_keys, total_bbox_chunk_count)` covering all requested bboxes.

    Adds `pad_chunks` (default 1 = 128 vx >= 32-vx halo + 16-vx Studio normal offset)
    on every axis so Stage 1+1B tiling, Stage 2 extraction halos, and Studio `±8 vx`
    surface sampling NEVER miss a boundary chunk!
    """
    D, H, W = l0_shape
    dz, dy, dx = l0_chunks
    cz_max = (D + dz - 1) // dz
    cy_max = (H + dy - 1) // dy
    cx_max = (W + dx - 1) // dx

    scale = (
        tuple(l0_shape[i] / float(l4_shape[i]) for i in range(3))
        if (l4_mask is not None and all(s > 0 for s in l4_shape))
        else (16.0, 16.0, 16.0)
    )

    candidate_set = set()
    for z0, z1, y0, y1, x0, x1 in bboxes:
        z0c = max(0, min(D - 1, int(z0)))
        z1c = max(z0c + 1, min(D, int(z1)))
        y0c = max(0, min(H - 1, int(y0)))
        y1c = max(y0c + 1, min(H, int(y1)))
        x0c = max(0, min(W - 1, int(x0)))
        x1c = max(x0c + 1, min(W, int(x1)))

        cz0 = max(0, (z0c // dz) - pad_chunks)
        cz1 = min(cz_max, ((z1c - 1) // dz) + 1 + pad_chunks)
        cy0 = max(0, (y0c // dy) - pad_chunks)
        cy1 = min(cy_max, ((y1c - 1) // dy) + 1 + pad_chunks)
        cx0 = max(0, (x0c // dx) - pad_chunks)
        cx1 = min(cx_max, ((x1c - 1) // dx) + 1 + pad_chunks)
        for k in product(range(cz0, cz1), range(cy0, cy1), range(cx0, cx1)):
            candidate_set.add(k)

    total_bbox_chunks = len(candidate_set)
    if l4_mask is None:
        return sorted(candidate_set), total_bbox_chunks

    fg_keys: List[Tuple[int, int, int]] = []
    for cz, cy, cx in sorted(candidate_set):
        cz_lo, cz_hi = cz * dz, min(D, (cz + 1) * dz)
        cy_lo, cy_hi = cy * dy, min(H, (cy + 1) * dy)
        cx_lo, cx_hi = cx * dx, min(W, (cx + 1) * dx)
        lz0 = max(0, int(np.floor(cz_lo / scale[0])) - 1)
        lz1 = min(l4_mask.shape[0], int(np.ceil(cz_hi / scale[0])) + 1)
        ly0 = max(0, int(np.floor(cy_lo / scale[1])) - 1)
        ly1 = min(l4_mask.shape[1], int(np.ceil(cy_hi / scale[1])) + 1)
        lx0 = max(0, int(np.floor(cx_lo / scale[2])) - 1)
        lx1 = min(l4_mask.shape[2], int(np.ceil(cx_hi / scale[2])) + 1)
        if bool(l4_mask[lz0:lz1, ly0:ly1, lx0:lx1].any()):
            fg_keys.append((cz, cy, cx))
    return fg_keys, total_bbox_chunks


def is_bbox_cached(cache_dir: str | Path, bbox: BBox6) -> bool:
    """Return True if `cache_dir/cache_manifest.json` certifies `bbox` is fully cached."""
    cdir = Path(cache_dir)
    mpath = cdir / "cache_manifest.json"
    if not mpath.exists() or not (cdir / "0" / ".zarray").exists():
        return False
    try:
        m = json.loads(mpath.read_text(encoding="utf-8"))
        z0, z1, y0, y1, x0, x1 = (int(v) for v in bbox)
        for cb in m.get("cached_bboxes", []):
            cz0, cz1, cy0, cy1, cx0, cx1 = (int(v) for v in cb)
            if cz0 <= z0 and cz1 >= z1 and cy0 <= y0 and cy1 >= y1 and cx0 <= x0 and cx1 >= x1:
                return True
    except Exception:
        return False
    return False


def cache_ct_bboxes(
    *,
    source_url: str,
    cache_dir: Path,
    bboxes: Sequence[BBox6],
    workers: int = 12,
    pad_chunks: int = 1,
    ct_threshold: int = 5,
    l4_dilate: int = 2,
    compress: str = "none",  # "none" (byte-for-byte copy) | "lz4" (Blosc-LZ4 clevel=1)
    min_free_gb: float = 450.0,
    dry_run: bool = False,
    verify_samples: int = 16,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Mirror foreground L0 CT chunks for `bboxes` from `source_url` into local `cache_dir`."""
    t0 = time.perf_counter()
    cache_dir = Path(cache_dir)
    src_root, level = _resolve_root_and_level(source_url)
    l0_src = f"{src_root}/0" if level == "0" else source_url.rstrip("/")

    pool = _make_http_session(max_pool=max(16, workers * 2))
    zarr_raw = _read_source_bytes(l0_src, ".zarray", pool=pool)
    if zarr_raw is None:
        raise FileNotFoundError(f"Could not read .zarray from {l0_src}")
    src_spec = json.loads(zarr_raw.decode("utf-8"))
    shape = tuple(int(v) for v in src_spec["shape"])
    chunks = tuple(int(v) for v in src_spec["chunks"])
    dtype = np.dtype(src_spec["dtype"])
    sep = str(src_spec.get("dimension_separator", "."))
    src_comp = src_spec.get("compressor")
    raw_chunk_bytes = int(np.prod(chunks)) * int(dtype.itemsize)

    # Check if destination already has a .zarray with a different compression mode
    l0_dst = cache_dir / "0"
    out_spec = dict(src_spec)
    src_codec = None
    dst_codec = None
    if src_comp is not None:
        from numcodecs import get_codec

        src_codec = get_codec(src_comp)

    if compress == "lz4":
        from numcodecs import Blosc

        dst_codec = Blosc(cname="lz4", clevel=1, shuffle=Blosc.NOSHUFFLE)
        out_spec["compressor"] = dst_codec.get_config()
    elif compress == "none":
        # Byte-for-byte copy of remote chunk payloads (exact remote compressor preserved)
        pass
    else:
        raise ValueError(f"Unsupported compress={compress!r}; expected 'none' or 'lz4'")

    if (l0_dst / ".zarray").exists():
        existing_spec = json.loads((l0_dst / ".zarray").read_text(encoding="utf-8"))
        if existing_spec.get("compressor") != out_spec.get("compressor"):
            raise RuntimeError(
                f"Existing cache at {l0_dst} uses compressor={existing_spec.get('compressor')}, "
                f"which conflicts with requested compress={compress!r}. Use a consistent mode."
            )

    # Load/mirror L4 pyramid for foreground filtering
    l4_mask, l4_shape = _load_or_mirror_l4(
        src_root,
        cache_dir,
        ct_threshold=ct_threshold,
        dilate_voxels=l4_dilate,
        pool=pool,
        workers=workers,
        write_files=(not dry_run),
    )

    fg_keys, total_bbox_chunks = enumerate_fg_chunks_for_bboxes(
        shape,
        chunks,
        bboxes,
        l4_mask=l4_mask,
        l4_shape=l4_shape,
        pad_chunks=pad_chunks,
    )

    # Count already-cached vs missing chunks
    missing_keys: List[Tuple[int, int, int]] = []
    already_cached = 0
    for k in fg_keys:
        p = l0_dst / _chunk_relpath(k, sep)
        if p.exists() and p.stat().st_size > 0:
            if compress == "none" and src_comp is None and p.stat().st_size != raw_chunk_bytes:
                missing_keys.append(k)
            else:
                already_cached += 1
        else:
            missing_keys.append(k)

    est_bytes_per_chunk = raw_chunk_bytes * (0.62 if compress == "lz4" else 1.0)
    est_download_gb = (len(missing_keys) * est_bytes_per_chunk) / (1024 ** 3)

    check_root = cache_dir if cache_dir.exists() else cache_dir.parent
    while not check_root.exists() and check_root != check_root.parent:
        check_root = check_root.parent
    du = shutil.disk_usage(str(check_root))
    free_gb = du.free / (1024 ** 3)

    if verbose:
        print(
            f"[ct-cache] source={l0_src} shape={shape} chunks={chunks} sep={sep!r} compress={compress}\n"
            f"[ct-cache] bboxes={list(bboxes)} pad_chunks={pad_chunks}\n"
            f"[ct-cache] bbox_chunks={total_bbox_chunks} fg_chunks={len(fg_keys)} "
            f"(skip_air={total_bbox_chunks - len(fg_keys)}) already_cached={already_cached} "
            f"to_fetch={len(missing_keys)} est_size={est_download_gb:.2f} GB | disk_free={free_gb:.1f} GB",
            flush=True,
        )

    if dry_run:
        return {
            "dry_run": True,
            "source_url": l0_src,
            "cache_dir": str(cache_dir),
            "shape": list(shape),
            "chunks": list(chunks),
            "total_bbox_chunks": total_bbox_chunks,
            "fg_chunks": len(fg_keys),
            "already_cached": already_cached,
            "to_fetch": len(missing_keys),
            "est_download_gb": round(est_download_gb, 3),
            "disk_free_gb": round(free_gb, 2),
        }

    if free_gb - est_download_gb < float(min_free_gb):
        raise RuntimeError(
            f"Disk headroom guard triggered! free={free_gb:.1f} GB, est_download={est_download_gb:.1f} GB, "
            f"projected_free={free_gb - est_download_gb:.1f} GB < min_free_gb={min_free_gb:.1f} GB."
        )

    # Mirror root OME-Zarr metadata (.zgroup, .zattrs) and 0/.zarray
    cache_dir.mkdir(parents=True, exist_ok=True)
    for meta_name in (".zgroup", ".zattrs"):
        mraw = _read_source_bytes(src_root, meta_name, pool=pool)
        if mraw is not None:
            _atomic_write_bytes(cache_dir / meta_name, mraw)
    if not (cache_dir / ".zgroup").exists():
        _atomic_write_json(cache_dir / ".zgroup", {"zarr_format": 2})

    _atomic_write_bytes(l0_dst / ".zarray", json.dumps(out_spec, indent=2).encode("utf-8"))

    # Download missing chunks in parallel with bounded threads
    fetched = 0
    absent = 0
    bytes_written = 0
    t_dl = time.perf_counter()

    def _download_one(k: Tuple[int, int, int]) -> Tuple[Tuple[int, int, int], int, bool]:
        rel = _chunk_relpath(k, sep)
        raw = _read_source_bytes(l0_src, rel, pool=pool)
        if raw is None:
            return k, 0, True
        if dst_codec is not None:
            decoded = src_codec.decode(raw) if src_codec is not None else raw
            payload = bytes(dst_codec.encode(decoded))
        else:
            payload = raw
        _atomic_write_bytes(l0_dst / rel, payload)
        return k, len(payload), False

    if missing_keys:
        with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
            futs = [ex.submit(_download_one, k) for k in missing_keys]
            report_every = max(250, len(missing_keys) // 20)
            for i, fut in enumerate(as_completed(futs), start=1):
                _k, nbytes, is_absent = fut.result()
                if is_absent:
                    absent += 1
                else:
                    fetched += 1
                    bytes_written += nbytes
                if verbose and (i % report_every == 0 or i == len(missing_keys)):
                    el = max(time.perf_counter() - t_dl, 1e-6)
                    mb_s = (bytes_written / (1024 ** 2)) / el
                    eta_s = (len(missing_keys) - i) * (el / i)
                    print(
                        f"[ct-cache] [{i}/{len(missing_keys)}] fetched={fetched} absent={absent} "
                        f"written={bytes_written / (1024**3):.2f} GB ({mb_s:.1f} MB/s) eta={eta_s:.0f}s",
                        flush=True,
                    )

    # Optional random-sample parity verification against source
    verified = 0
    if verify_samples > 0 and fg_keys:
        rng = np.random.default_rng(0)
        sample_idx = rng.choice(len(fg_keys), size=min(verify_samples, len(fg_keys)), replace=False)
        for idx in sample_idx:
            k = fg_keys[int(idx)]
            rel = _chunk_relpath(k, sep)
            lp = l0_dst / rel
            src_raw = _read_source_bytes(l0_src, rel, pool=pool)
            if src_raw is None:
                continue
            assert lp.exists(), f"Missing cached chunk {lp}"
            src_dec = src_codec.decode(src_raw) if src_codec is not None else src_raw
            loc_raw = lp.read_bytes()
            loc_dec = dst_codec.decode(loc_raw) if dst_codec is not None else (
                src_codec.decode(loc_raw) if src_codec is not None else loc_raw
            )
            if hashlib.sha256(src_dec).digest() != hashlib.sha256(loc_dec).digest():
                raise RuntimeError(f"SHA256 mismatch on cached chunk {rel}!")
            verified += 1

    # Merge into additive cache_manifest.json
    mpath = cache_dir / "cache_manifest.json"
    if mpath.exists():
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
    else:
        manifest = {
            "schema_version": 1,
            "source_url": l0_src,
            "shape_zyx": list(shape),
            "chunks_zyx": list(chunks),
            "compress": compress,
            "cached_bboxes": [],
        }

    existing_bboxes = [tuple(int(v) for v in b) for b in manifest.get("cached_bboxes", [])]
    for b in bboxes:
        bt = tuple(int(v) for v in b)
        if bt not in existing_bboxes:
            existing_bboxes.append(bt)
    manifest["cached_bboxes"] = [list(b) for b in existing_bboxes]
    manifest["last_updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    manifest["last_run"] = {
        "fg_chunks": len(fg_keys),
        "already_cached": already_cached,
        "fetched": fetched,
        "absent": absent,
        "bytes_written": bytes_written,
        "verified_samples": verified,
        "wall_sec": round(time.perf_counter() - t0, 2),
    }
    _atomic_write_json(mpath, manifest)

    du_after = shutil.disk_usage(str(cache_dir))
    if verbose:
        print(
            f"[ct-cache] DONE in {time.perf_counter() - t0:.1f}s | fetched={fetched} "
            f"already_cached={already_cached} absent={absent} verified={verified} "
            f"written={bytes_written / (1024**3):.2f} GB | disk_free={du_after.free / (1024**3):.1f} GB",
            flush=True,
        )
    return manifest


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source-url", default=DEFAULT_PHERC0211_CT_URL, help="Remote or local OME-Zarr L0 CT path/URL")
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR, help="Local NVMe cache root directory")
    p.add_argument(
        "--z-band",
        type=int,
        nargs=2,
        action="append",
        metavar=("Z0", "Z1"),
        default=None,
        help="Full-XY Z-band [Z0, Z1) to cache (repeatable, e.g. --z-band 11520 12800)",
    )
    p.add_argument(
        "--bbox",
        type=int,
        nargs=6,
        action="append",
        metavar=("Z0", "Z1", "Y0", "Y1", "X0", "X1"),
        default=None,
        help="Explicit 3D bbox to cache (repeatable)",
    )
    p.add_argument("--workers", type=int, default=12, help="Parallel download threads (default: 12)")
    p.add_argument("--pad-chunks", type=int, default=1, help="Halo padding in 128^3 chunks on every side (default: 1)")
    p.add_argument("--ct-threshold", type=int, default=5, help="L4 foreground mask threshold (default: 5)")
    p.add_argument("--l4-dilate", type=int, default=2, help="L4 binary dilation iterations (default: 2)")
    p.add_argument("--compress", choices=("none", "lz4"), default="none", help="Storage mode (default: none = exact raw copy)")
    p.add_argument("--min-free-gb", type=float, default=450.0, help="Hard free-disk safety floor in GB (default: 450)")
    p.add_argument("--verify-samples", type=int, default=16, help="Random chunks to SHA256-verify against source (default: 16)")
    p.add_argument("--dry-run", action="store_true", help="Estimate foreground chunks & GB without downloading")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    args = parse_args(argv)

    # Resolve full-XY shape if --z-band was provided
    bboxes: List[BBox6] = []
    if args.bbox:
        for b in args.bbox:
            bboxes.append(tuple(int(v) for v in b))  # type: ignore[arg-type]

    if args.z_band:
        src_root, level = _resolve_root_and_level(args.source_url)
        l0_src = f"{src_root}/0" if level == "0" else args.source_url.rstrip("/")
        pool = _make_http_session(max_pool=4)
        zraw = _read_source_bytes(l0_src, ".zarray", pool=pool)
        if zraw is None:
            raise FileNotFoundError(f"Missing .zarray at {l0_src}")
        D, H, W = (int(v) for v in json.loads(zraw.decode("utf-8"))["shape"])
        for z0, z1 in args.z_band:
            bboxes.append((max(0, int(z0)), min(D, int(z1)), 0, H, 0, W))

    if not bboxes:
        raise SystemExit("Specify at least one --z-band Z0 Z1 or --bbox Z0 Z1 Y0 Y1 X0 X1")

    cache_ct_bboxes(
        source_url=args.source_url,
        cache_dir=args.cache_dir,
        bboxes=bboxes,
        workers=args.workers,
        pad_chunks=args.pad_chunks,
        ct_threshold=args.ct_threshold,
        l4_dilate=args.l4_dilate,
        compress=args.compress,
        min_free_gb=args.min_free_gb,
        dry_run=args.dry_run,
        verify_samples=args.verify_samples,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
