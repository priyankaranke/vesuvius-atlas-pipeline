#!/usr/bin/env python3
"""Zero-recompute, zero-extra-disk full-scroll Zarr initializer from `demo_slab`.

Creates a wider full-scroll Stage 1 (`band`, `normal`, `ct_mask`) or Stage 1B
(`affinity`) Zarr v2 store and hardlinks (`os.link`) every chunk belonging to
full-scroll macro-tiles that lie 100% inside the already-completed `demo_slab`
store, then seeds `.completed_macro_tiles.json` so `--resume` skips them.

Mathematical guarantee (verified against `tiling.py:global_tile_grid` &
`dynamic_fetch_bounds`):
- Global `128^3` tiles (`stride=96, border_crop=4`) are anchored strictly to
  global L0 coordinate `0` (NOT to `bbox`), and `dynamic_fetch_bounds` fetches
  real CT halos outside `demo_slab`'s bbox (`Z=9504..15392`, etc.).
- Therefore, every voxel inside `demo_slab` (`Z=9600..15360, Y=1280..7680,
  X=1664..7040`) is bit-identical to running full-scroll from scratch — even at
  `demo_slab`'s outer edges — provided `(z0_full, y0_full, x0_full)` are
  128-voxel aligned (so chunk grids align identically).
- Safety guarantee: chunks belonging to partial-overlap macro-tiles (which
  `--resume` will compute) are NEVER hardlinked, so Zarr v2's in-place chunk
  writes can NEVER mutate any file inside the source `demo_slab` store.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

STAGE1_DIR = Path(__file__).resolve().parent
STAGE1B_DIR = STAGE1_DIR.parent / "stage1b_embed"
for _p in (STAGE1_DIR, STAGE1B_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def _enumerate_macro_tiles(
    bbox: Tuple[int, int, int, int, int, int],
    slab_z: int,
    block_yx: int,
) -> List[Tuple[int, int, int, int, int, int]]:
    z0, z1, y0, y1, x0, x1 = bbox
    out: List[Tuple[int, int, int, int, int, int]] = []
    for mz0 in range(z0, z1, slab_z):
        mz1 = min(z1, mz0 + slab_z)
        for my0 in range(y0, y1, block_yx):
            my1 = min(y1, my0 + block_yx)
            for mx0 in range(x0, x1, block_yx):
                mx1 = min(x1, mx0 + block_yx)
                out.append((mz0, mz1, my0, my1, mx0, mx1))
    return out


def _bbox_inside(
    inner: Tuple[int, int, int, int, int, int],
    outer: Tuple[int, int, int, int, int, int],
) -> bool:
    return (
        inner[0] >= outer[0]
        and inner[1] <= outer[1]
        and inner[2] >= outer[2]
        and inner[3] <= outer[3]
        and inner[4] >= outer[4]
        and inner[5] <= outer[5]
    )


def _load_demo_completed_boxes(demo_dir: Path) -> Optional[List[Tuple[int, int, int, int, int, int]]]:
    state_p = demo_dir / ".completed_macro_tiles.json"
    if not state_p.is_file():
        return None
    data = json.loads(state_p.read_text(encoding="utf-8"))
    boxes: List[Tuple[int, int, int, int, int, int]] = []
    for key in data.get("completed", []):
        parts = [int(v) for v in key.split("_")]
        if len(parts) == 6:
            boxes.append(tuple(parts))  # type: ignore[arg-type]
    return boxes


def _chunks_in_box(
    box: Tuple[int, int, int, int, int, int],
    origin: Tuple[int, int, int],
    chunk_l0: int,
) -> List[Tuple[int, int, int]]:
    """Return all `(cz, cy, cx)` chunk indices intersecting `box` relative to `origin`."""
    z0, z1, y0, y1, x0, x1 = box
    oz, oy, ox = origin
    if (z0 - oz) % chunk_l0 != 0 or (y0 - oy) % chunk_l0 != 0 or (x0 - ox) % chunk_l0 != 0:
        raise ValueError(f"Box {box} low corner not {chunk_l0}-aligned to origin {origin}")
    cz0, cz1 = (z0 - oz) // chunk_l0, (z1 - oz + chunk_l0 - 1) // chunk_l0
    cy0, cy1 = (y0 - oy) // chunk_l0, (y1 - oy + chunk_l0 - 1) // chunk_l0
    cx0, cx1 = (x0 - ox) // chunk_l0, (x1 - ox + chunk_l0 - 1) // chunk_l0
    return [(cz, cy, cx) for cz in range(cz0, cz1) for cy in range(cy0, cy1) for cx in range(cx0, cx1)]


def _demo_covers_all_chunks(
    mt: Tuple[int, int, int, int, int, int],
    demo_bbox: Tuple[int, int, int, int, int, int],
    demo_completed: Optional[List[Tuple[int, int, int, int, int, int]]],
    chunk_l0: int,
) -> bool:
    """Confirm `mt` lies inside `demo_bbox` and every chunk of `mt` was completed in demo."""
    if not _bbox_inside(mt, demo_bbox):
        return False
    if demo_completed is None:
        return True
    origin = (demo_bbox[0], demo_bbox[2], demo_bbox[4])
    covered: Set[Tuple[int, int, int]] = set()
    for cb in demo_completed:
        covered.update(_chunks_in_box(cb, origin, chunk_l0))
    need = _chunks_in_box(mt, origin, chunk_l0)
    return all(c in covered for c in need)


def _hardlink_chunk_file(src: Path, dst: Path) -> bool:
    """Hardlink `src -> dst` if `src` exists; returns True if linked, False if absent (all-zero fill)."""
    if not src.is_file():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        os.unlink(dst)
    os.link(src, dst)
    return True


def init_full_from_demo(
    *,
    kind: str,
    demo_dir: Path,
    full_dir: Path,
    full_bbox: Tuple[int, int, int, int, int, int],
    slab_z: int,
    block_yx: int,
    margin_chunks: int = 0,
    demo_z_complete: bool = False,
    dry_run: bool = False,
    overwrite: bool = False,
    stage1_batch_size: Optional[int] = None,
    stage1b_head_checkpoint: Optional[str] = None,
    stage1b_band_gate: Optional[int] = None,
) -> Dict[str, object]:
    """Initialize `full_dir` from `demo_dir` via safe chunk hardlinking & resume seeding."""
    demo_dir = demo_dir.resolve()
    full_dir = full_dir.resolve()
    if demo_dir == full_dir:
        raise ValueError("demo_dir and full_dir must be distinct paths")

    zattrs_p = demo_dir / ".zattrs"
    if not zattrs_p.is_file():
        raise FileNotFoundError(f"Missing .zattrs in demo store: {demo_dir}")
    demo_attrs = json.loads(zattrs_p.read_text(encoding="utf-8"))

    demo_bbox = tuple(int(v) for v in demo_attrs["bbox_zyx"])
    chunk_l0 = int(demo_attrs.get("chunk_size", 128)) if kind == "stage1" else int(demo_attrs.get("chunk_2vx", 64)) * 2
    if kind == "stage1b":
        assert all(v % 2 == 0 for v in full_bbox), f"Stage 1B full_bbox must be even: {full_bbox}"

    # Verify exact chunk-grid alignment between demo_bbox and full_bbox!
    dz0, dz1, dy0, dy1, dx0, dx1 = demo_bbox
    fz0, fz1, fy0, fy1, fx0, fx1 = full_bbox
    if not _bbox_inside(demo_bbox, full_bbox):
        raise ValueError(f"demo_bbox {demo_bbox} is not contained inside full_bbox {full_bbox}")
    for axis, d_lo, f_lo in (("Z", dz0, fz0), ("Y", dy0, fy0), ("X", dx0, fx0)):
        if (d_lo - f_lo) % chunk_l0 != 0:
            raise ValueError(
                f"Axis {axis} chunk alignment mismatch: (demo {d_lo} - full {f_lo}) = {d_lo - f_lo} "
                f"is not divisible by chunk_l0={chunk_l0}! Adjust full {axis}0 so ({axis}0 % {chunk_l0} == {d_lo % chunk_l0})."
            )
    if slab_z % chunk_l0 != 0 or block_yx % chunk_l0 != 0:
        raise ValueError(f"slab_z={slab_z} and block_yx={block_yx} must be divisible by chunk_l0={chunk_l0}")

    # Optional conservative interior shrink (default 0 because global_tile_grid + dynamic_fetch_bounds is exact!)
    m_vox = int(margin_chunks) * chunk_l0
    reusable_bbox = (
        dz0 + m_vox, dz1 - m_vox,
        dy0 + m_vox, dy1 - m_vox,
        dx0 + m_vox, dx1 - m_vox,
    )

    # Verify demo arrays use directory separator "/" and matching chunk specs
    if kind == "stage1":
        arrays = [("band", False), ("normal", True), ("ct_mask", False)]
    elif kind == "stage1b":
        arrays = [("affinity", True)]
    else:
        raise ValueError(f"Unknown kind: {kind!r}")

    for arr_name, has_ch in arrays:
        zarr_meta_p = demo_dir / arr_name / ".zarray"
        if not zarr_meta_p.is_file():
            raise FileNotFoundError(f"Missing {zarr_meta_p}")
        am = json.loads(zarr_meta_p.read_text(encoding="utf-8"))
        sep = am.get("dimension_separator", ".")
        if sep != "/":
            raise ValueError(f"Expected dimension_separator='/' in {zarr_meta_p}, got {sep!r}")
        expected_spatial_ch = chunk_l0 if kind == "stage1" else (chunk_l0 // 2)
        ch = am["chunks"]
        if has_ch:
            if ch[1:] != [expected_spatial_ch] * 3:
                raise ValueError(f"Unexpected chunks {ch} in {zarr_meta_p}")
        else:
            if ch != [expected_spatial_ch] * 3:
                raise ValueError(f"Unexpected chunks {ch} in {zarr_meta_p}")

    demo_completed = _load_demo_completed_boxes(demo_dir)
    full_mts = _enumerate_macro_tiles(full_bbox, slab_z, block_yx)

    reusable_mts: List[Tuple[int, int, int, int, int, int]] = []
    partial_overlap_mts: List[Tuple[int, int, int, int, int, int]] = []
    outside_mts: List[Tuple[int, int, int, int, int, int]] = []

    for mt in full_mts:
        if demo_z_complete:
            # When L4 confirms 0 foreground voxels exist outside demo_bbox XY inside demo's Z span,
            # EVERY full-scroll macro-tile whose Z interval lies inside [reusable_z0, reusable_z1]
            # is 100% covered (demo chunks inside demo XY + empty air fill=0 outside demo XY).
            z_inside = mt[0] >= reusable_bbox[0] and mt[1] <= reusable_bbox[1]
            if z_inside:
                # Clip mt to demo_bbox XY to verify demo completed all chunks inside demo XY
                clip_xy = (
                    mt[0], mt[1],
                    max(mt[2], reusable_bbox[2]), min(mt[3], reusable_bbox[3]),
                    max(mt[4], reusable_bbox[4]), min(mt[5], reusable_bbox[5]),
                )
                has_xy = clip_xy[2] < clip_xy[3] and clip_xy[4] < clip_xy[5]
                if (not has_xy) or _demo_covers_all_chunks(clip_xy, reusable_bbox, demo_completed, chunk_l0):
                    reusable_mts.append(mt)
                    continue
        else:
            if _demo_covers_all_chunks(mt, reusable_bbox, demo_completed, chunk_l0):
                # Confirm mt is strictly chunk-aligned at its high corner (never shares an edge chunk with non-reused tile)
                hi_aligned = (
                    (mt[1] - fz0) % chunk_l0 == 0
                    and (mt[3] - fy0) % chunk_l0 == 0
                    and (mt[5] - fx0) % chunk_l0 == 0
                )
                if hi_aligned:
                    reusable_mts.append(mt)
                    continue
        # Check if it overlaps demo at all
        ov = (
            max(mt[0], dz0) < min(mt[1], dz1)
            and max(mt[2], dy0) < min(mt[3], dy1)
            and max(mt[4], dx0) < min(mt[5], dx1)
        )
        if ov:
            partial_overlap_mts.append(mt)
        else:
            outside_mts.append(mt)

    # Chunk offsets from demo chunk index -> full chunk index
    off_cz = (dz0 - fz0) // chunk_l0
    off_cy = (dy0 - fy0) // chunk_l0
    off_cx = (dx0 - fx0) // chunk_l0

    # Collect unique demo chunks inside reusable_mts ONLY (guaranteeing zero hardlinks in any uncompleted tile!)
    demo_origin = (dz0, dy0, dx0)
    chunks_to_link: Set[Tuple[int, int, int]] = set()
    for mt in reusable_mts:
        clip = (
            max(mt[0], reusable_bbox[0]), min(mt[1], reusable_bbox[1]),
            max(mt[2], reusable_bbox[2]), min(mt[3], reusable_bbox[3]),
            max(mt[4], reusable_bbox[4]), min(mt[5], reusable_bbox[5]),
        )
        if clip[0] < clip[1] and clip[2] < clip[3] and clip[4] < clip[5]:
            chunks_to_link.update(_chunks_in_box(clip, demo_origin, chunk_l0))

    summary: Dict[str, object] = {
        "kind": kind,
        "demo_dir": str(demo_dir),
        "full_dir": str(full_dir),
        "demo_bbox": list(demo_bbox),
        "full_bbox": list(full_bbox),
        "chunk_l0": chunk_l0,
        "chunk_offset_zyx": [off_cz, off_cy, off_cx],
        "slab_z": slab_z,
        "block_yx": block_yx,
        "n_full_macro_tiles": len(full_mts),
        "n_reusable_macro_tiles": len(reusable_mts),
        "n_partial_overlap_macro_tiles": len(partial_overlap_mts),
        "n_outside_macro_tiles": len(outside_mts),
        "n_reusable_chunk_coords": len(chunks_to_link),
        "dry_run": dry_run,
    }

    if dry_run:
        return summary

    if (full_dir / ".zgroup").exists() and not overwrite:
        raise FileExistsError(f"Target Zarr already exists: {full_dir} (pass --overwrite to re-seed into empty/new path)")

    # Instantiate exact writer class so .zgroup/.zarray/.zattrs/config_hash match `--resume` 100%!
    if kind == "stage1":
        from zarr_io import Stage1ZarrWriter

        meta = {
            "scroll": demo_attrs.get("scroll", "PHerc0257"),
            "scan_url": demo_attrs["scan_url"],
            "voxel_um": float(demo_attrs.get("voxel_um", 9.362)),
            "ct_mask_threshold": int(demo_attrs.get("ct_mask_threshold", 5)),
            "normal_min_band": int(demo_attrs.get("normal_min_band", 15)),
            "model_repo": demo_attrs.get("model_repo", "Qualzz20/atlas-mini-h"),
            "base_model_repo": demo_attrs.get("base_model_repo", "scrollprize/g256_compassrope_qknorm_step_781000"),
            "tile_size": int(demo_attrs.get("tile_size", 128)),
            "stride": int(demo_attrs.get("stride", 96)),
            "border_crop": int(demo_attrs.get("border_crop", 4)),
            "slab_z": int(slab_z),
            "block_yx": int(block_yx),
            "batch_size": int(stage1_batch_size if stage1_batch_size is not None else demo_attrs.get("batch_size", 16)),
            "precision": str(demo_attrs.get("precision", "bf16")),
        }
        writer = Stage1ZarrWriter(
            full_dir,
            bbox_zyx=full_bbox,
            chunk_size=chunk_l0,
            resume=overwrite,
            metadata=meta,
        )
    else:
        from infer_embed_affinity import AffinityZarrWriter

        meta = {
            "scroll": demo_attrs.get("scroll", "PHerc0257"),
            "scan_url": demo_attrs["scan_url"],
            "voxel_um": float(demo_attrs.get("voxel_um", 9.362)),
            "sigma": float(demo_attrs.get("sigma", 1.5)),
            "affinity_sigma": float(demo_attrs.get("affinity_sigma", demo_attrs.get("sigma", 1.5))),
            "embed_dim": int(demo_attrs.get("embed_dim", 16)),
            "embed_checkpoint": str(stage1b_head_checkpoint or demo_attrs.get("embed_checkpoint", "")),
            "band_gate": int(stage1b_band_gate if stage1b_band_gate is not None else demo_attrs.get("band_gate", 10)),
            "tile_size": int(demo_attrs.get("tile_size", 128)),
            "stride": int(demo_attrs.get("stride", 96)),
            "border_crop": int(demo_attrs.get("border_crop", 4)),
        }
        writer = AffinityZarrWriter(
            full_dir,
            bbox_l0=full_bbox,
            chunk_2vx=chunk_l0 // 2,
            resume=overwrite,
            metadata=meta,
        )

    linked_counts: Dict[str, int] = {name: 0 for name, _ in arrays}
    absent_counts: Dict[str, int] = {name: 0 for name, _ in arrays}

    for cz, cy, cx in sorted(chunks_to_link):
        fcz, fcy, fcx = cz + off_cz, cy + off_cy, cx + off_cx
        for arr_name, has_ch in arrays:
            if has_ch:
                src = demo_dir / arr_name / "0" / str(cz) / str(cy) / str(cx)
                dst = full_dir / arr_name / "0" / str(fcz) / str(fcy) / str(fcx)
            else:
                src = demo_dir / arr_name / str(cz) / str(cy) / str(cx)
                dst = full_dir / arr_name / str(fcz) / str(fcy) / str(fcx)
            if _hardlink_chunk_file(src, dst):
                linked_counts[arr_name] += 1
            else:
                absent_counts[arr_name] += 1

    # Seed .completed_macro_tiles.json atomically with exact writer.config_hash
    for mt in reusable_mts:
        writer.completed.add(writer.tile_key(mt))
    payload = {
        "config_hash": writer.config_hash,
        "completed": sorted(writer.completed),
    }
    tmp = writer.state_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, writer.state_path)

    summary["config_hash"] = writer.config_hash
    summary["linked_files"] = linked_counts
    summary["absent_zero_chunks"] = absent_counts
    return summary


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kind", choices=("stage1", "stage1b"), required=True, help="Zarr store kind")
    p.add_argument("--demo-zarr", type=Path, required=True, help="Existing completed demo_slab Zarr")
    p.add_argument("--full-zarr", type=Path, required=True, help="New full-scroll Zarr to initialize")
    p.add_argument(
        "--full-bbox",
        type=int,
        nargs=6,
        required=True,
        metavar=("Z0", "Z1", "Y0", "Y1", "X0", "X1"),
        help="Full-scroll global L0 bbox (low corners must match demo mod 128)",
    )
    p.add_argument("--slab-z", type=int, default=640, help="Macro-tile slab_z to use for --resume run")
    p.add_argument("--block-yx", type=int, default=1280, help="Macro-tile block_yx to use for --resume run")
    p.add_argument("--margin-chunks", type=int, default=0, help="Optional extra safety shrink in 128-vx chunks (0 = exact reuse)")
    p.add_argument(
        "--demo-z-complete",
        action="store_true",
        help="Assert demo_slab covers 100%% of non-empty XY material inside demo's Z range (e.g. verified via L4); reuses ALL macro-tiles in demo's Z span with 0%% recompute",
    )
    p.add_argument("--batch-size", type=int, default=None, help="Stage 1 batch_size override to match --resume CLI")
    p.add_argument("--head-checkpoint", type=str, default=None, help="Stage 1B head-checkpoint path to match --resume CLI")
    p.add_argument("--band-gate", type=int, default=None, help="Stage 1B band_gate to match --resume CLI")
    p.add_argument("--dry-run", action="store_true", help="Report reuse plan without writing anything")
    p.add_argument("--overwrite", action="store_true", help="Allow seeding into an already-created empty target Zarr")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    res = init_full_from_demo(
        kind=args.kind,
        demo_dir=args.demo_zarr,
        full_dir=args.full_zarr,
        full_bbox=tuple(int(v) for v in args.full_bbox),
        slab_z=args.slab_z,
        block_yx=args.block_yx,
        margin_chunks=args.margin_chunks,
        demo_z_complete=args.demo_z_complete,
        dry_run=args.dry_run,
        overwrite=args.overwrite,
        stage1_batch_size=args.batch_size,
        stage1b_head_checkpoint=args.head_checkpoint,
        stage1b_band_gate=args.band_gate,
    )
    print(json.dumps(res, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
