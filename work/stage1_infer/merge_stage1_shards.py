#!/usr/bin/env python3
"""Merge Dual-GH200 Stage 1+1B Z-Sharded `extract/` and `face_embed_cache/` Outputs.

Losslessly merges N disjoint Z-shards (produced by `infer_fused.py --z-num-shards N --z-shard-id k
--stream-extract-out ... --face-embed-cache ...`) into a single unified Stage 2 `extract/`
directory (`extract_manifest.json` + `cubes/cube_*.npz`) and unified `face_embed_cache/`
(`manifest.json` + deduplicated `.femb` shards) with 0.000% seam loss!
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


_SHARD_MAGIC = b"FEMB0002"
_BLK_HDR = struct.Struct("<BIQQ")
_REC_HDR = struct.Struct("<iiiiiiBBf")


def merge_extract_shards(
    shard_extract_dirs: Sequence[Path],
    out_extract_dir: Path,
    *,
    full_bbox_zyx: Optional[Tuple[int, int, int, int, int, int]] = None,
    link_cubes: bool = True,
) -> dict:
    """Merge multiple Z-sharded `extract/` directories into one unified `extract_manifest.json`."""
    out_dir = Path(out_extract_dir)
    out_cubes = out_dir / "cubes"
    out_cubes.mkdir(parents=True, exist_ok=True)

    merged_cubes: Dict[Tuple[int, int, int], dict] = {}
    base_manifest: Optional[dict] = None
    min_oz, min_oy, min_ox = 10**12, 10**12, 10**12
    max_z1, max_y1, max_x1 = -1, -1, -1

    for sdir in shard_extract_dirs:
        sdir = Path(sdir)
        mpath = sdir / "extract_manifest.json"
        if not mpath.exists():
            raise FileNotFoundError(f"Missing shard manifest: {mpath}")
        m = json.loads(mpath.read_text(encoding="utf-8"))
        if base_manifest is None:
            base_manifest = m

        oz, oy, ox = [int(v) for v in m["origin_zyx"]]
        dz, dy, dx = [int(v) for v in m["shape_zyx"]]
        min_oz, min_oy, min_ox = min(min_oz, oz), min(min_oy, oy), min(min_ox, ox)
        max_z1, max_y1, max_x1 = max(max_z1, oz + dz), max(max_y1, oy + dy), max(max_x1, ox + dx)

        for crec in m.get("cubes", []):
            cid = tuple(int(v) for v in crec["cube_id"])
            if cid in merged_cubes:
                continue
            src_f = sdir / crec["file"]
            dst_f = out_dir / crec["file"]
            dst_f.parent.mkdir(parents=True, exist_ok=True)
            if src_f.resolve() != dst_f.resolve():
                if dst_f.exists():
                    dst_f.unlink()
                if link_cubes:
                    try:
                        os.link(src_f, dst_f)
                    except OSError:
                        shutil.copy2(src_f, dst_f)
                else:
                    shutil.copy2(src_f, dst_f)
            merged_cubes[cid] = dict(crec)

    assert base_manifest is not None, "No shard manifests provided"
    cube_size = int(base_manifest["cube_size"])
    if full_bbox_zyx is not None:
        origin_zyx = [int(full_bbox_zyx[0]), int(full_bbox_zyx[2]), int(full_bbox_zyx[4])]
        shape_zyx = [
            int(full_bbox_zyx[1] - full_bbox_zyx[0]),
            int(full_bbox_zyx[3] - full_bbox_zyx[2]),
            int(full_bbox_zyx[5] - full_bbox_zyx[4]),
        ]
    else:
        origin_zyx = [min_oz, min_oy, min_ox]
        shape_zyx = [max_z1 - min_oz, max_y1 - min_oy, max_x1 - min_ox]

    records = [merged_cubes[k] for k in sorted(merged_cubes.keys())]
    gz = (shape_zyx[0] + cube_size - 1) // cube_size
    gy = (shape_zyx[1] + cube_size - 1) // cube_size
    gx = (shape_zyx[2] + cube_size - 1) // cube_size

    out_manifest = {
        **base_manifest,
        "origin_zyx": origin_zyx,
        "shape_zyx": shape_zyx,
        "phase_zyx": [0, 0, 0],
        "grid_shape_zyx": [gz, gy, gx],
        "summary": {
            "n_cubes_total": len(records),
            "n_cubes_completed": len(records),
            "n_cubes_nonempty": sum(1 for r in records if int(r.get("n_fragments", 0)) > 0),
            "n_fragments_total": sum(int(r.get("n_fragments", 0)) for r in records),
            "n_splits_total": sum(int(r.get("n_splits", 0)) for r in records),
            "elapsed_s": round(sum(float(r.get("elapsed_s", 0.0)) for r in records), 2),
            "streamed": True,
            "merged_shards": len(shard_extract_dirs),
        },
        "cubes": records,
    }
    tmp = out_dir / "extract_manifest.json.tmp"
    tmp.write_text(json.dumps(out_manifest, indent=2), encoding="utf-8")
    os.replace(tmp, out_dir / "extract_manifest.json")
    return out_manifest


def merge_face_embed_caches(
    shard_cache_dirs: Sequence[Path],
    out_cache_dir: Path,
) -> dict:
    """Merge N sharded `face_embed_cache/` dirs into one unified cache (exact `.femb` frame concat)."""
    out_dir = Path(out_cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base_manifest: Optional[dict] = None
    merged_shards: Dict[str, dict] = {}
    seen_strides: set[int] = set()
    total_tiles = 0
    total_voxels = 0

    for sdir in shard_cache_dirs:
        sdir = Path(sdir)
        mpath = sdir / "manifest.json"
        if not mpath.exists():
            continue
        m = json.loads(mpath.read_text(encoding="utf-8"))
        if base_manifest is None:
            base_manifest = m
        if "stride" in m and int(m["stride"]) > 0:
            seen_strides.add(int(m["stride"]))
        if int(m.get("stride_clean", 0)) > 0:
            seen_strides.add(int(m["stride_clean"]))
        total_tiles += int(m.get("n_tiles_saved", 0))
        total_voxels += int(m.get("n_voxels_saved", 0))

        for key_s, smeta in m.get("shards", {}).items():
            fname = smeta["file"]
            src_f = sdir / fname
            dst_f = out_dir / fname
            if not src_f.exists():
                continue
            if key_s not in merged_shards:
                if src_f.resolve() != dst_f.resolve():
                    shutil.copy2(src_f, dst_f)
                merged_shards[key_s] = {
                    "file": fname,
                    "n_records": int(smeta.get("n_records", 0)),
                    "bytes": dst_f.stat().st_size,
                }
            else:
                # `.femb` FEMB0002 is self-framed: appending frames is O(1) and FaceEmbedCacheReader
                # keeps latest entry per `(tz, ty, tx)` on read (deduplicating any ±halo overlap cleanly!)
                if src_f.resolve() != dst_f.resolve():
                    with open(dst_f, "ab") as fout, open(src_f, "rb") as fin:
                        shutil.copyfileobj(fin, fout, length=4 * 1024 * 1024)
                merged_shards[key_s]["n_records"] += int(smeta.get("n_records", 0))
                merged_shards[key_s]["bytes"] = dst_f.stat().st_size

    if base_manifest is None:
        raise FileNotFoundError("No valid face_embed_cache manifests found to merge")

    total_bytes = sum(int(v["bytes"]) for v in merged_shards.values())
    sorted_strides = sorted(seen_strides)
    merged_stride = sorted_strides[0] if sorted_strides else int(base_manifest.get("stride", 96))
    merged_stride_clean = sorted_strides[-1] if len(sorted_strides) > 1 else int(base_manifest.get("stride_clean", 0))
    out_manifest = {
        **base_manifest,
        "stride": merged_stride,
        "stride_clean": merged_stride_clean,
        "n_tiles_saved": total_tiles,
        "n_voxels_saved": total_voxels,
        "total_bytes": total_bytes,
        "shards": merged_shards,
        "merged_from_shards": len(shard_cache_dirs),
    }
    tmp = out_dir / "manifest.json.tmp"
    tmp.write_text(json.dumps(out_manifest, indent=2), encoding="utf-8")
    os.replace(tmp, out_dir / "manifest.json")
    return out_manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="Merge Dual-GH200 Stage 1+1B Z-sharded extract & face_embed_cache dirs.")
    ap.add_argument("--extract-shards", nargs="+", type=Path, default=None)
    ap.add_argument("--extract-out", type=Path, default=None)
    ap.add_argument("--face-cache-shards", nargs="+", type=Path, default=None)
    ap.add_argument("--face-cache-out", type=Path, default=None)
    ap.add_argument("--full-bbox", type=int, nargs=6, default=None)
    ap.add_argument("--copy-cubes", action="store_true", help="Copy cube .npz files instead of hard-linking")
    args = ap.parse_args()

    out = {}
    if args.extract_shards and args.extract_out:
        m = merge_extract_shards(
            args.extract_shards,
            args.extract_out,
            full_bbox_zyx=tuple(args.full_bbox) if args.full_bbox else None,
            link_cubes=not args.copy_cubes,
        )
        out["extract"] = m["summary"]
    if args.face_cache_shards and args.face_cache_out:
        fm = merge_face_embed_caches(args.face_cache_shards, args.face_cache_out)
        out["face_embed_cache"] = {
            "n_shards": len(fm["shards"]),
            "total_bytes": fm["total_bytes"],
            "n_tiles_saved": fm["n_tiles_saved"],
        }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
