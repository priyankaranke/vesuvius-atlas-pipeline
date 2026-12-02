#!/usr/bin/env python3
"""Independent verifier for VC3D-native tifxyz segments (PHerc0257 schema)."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
import sys
from pathlib import Path
import numpy as np
import tifffile


REQUIRED_META_KEYS = {"uuid", "name", "type", "format", "scale", "voxel_size_um", "bbox", "area_cm2"}


def verify_one_tifxyz(seg_dir: Path, vol_shape_zyx=(18872, 8388, 8388), check_bounds=True) -> dict:
    errors = []
    warnings = []
    stats = {"dir": str(seg_dir)}

    for fn in ("meta.json", "x.tif", "y.tif", "z.tif"):
        if not (seg_dir / fn).exists():
            errors.append(f"Missing required file: {fn}")
    if errors:
        return {"ok": False, "errors": errors, "warnings": warnings, "stats": stats}

    meta = json.loads((seg_dir / "meta.json").read_text())
    missing_keys = REQUIRED_META_KEYS - set(meta.keys())
    if missing_keys:
        errors.append(f"meta.json missing keys: {sorted(missing_keys)}")
    if meta.get("type") != "seg":
        errors.append(f"meta.type={meta.get('type')!r}, expected 'seg'")
    if meta.get("format") != "tifxyz":
        errors.append(f"meta.format={meta.get('format')!r}, expected 'tifxyz'")

    x = tifffile.imread(seg_dir / "x.tif")
    y = tifffile.imread(seg_dir / "y.tif")
    z = tifffile.imread(seg_dir / "z.tif")

    for name, arr in (("x", x), ("y", y), ("z", z)):
        if arr.ndim != 2:
            errors.append(f"{name}.tif ndim={arr.ndim}, expected 2")
        if arr.dtype != np.float32:
            errors.append(f"{name}.tif dtype={arr.dtype}, expected float32")
        if not np.isfinite(arr).all():
            errors.append(f"{name}.tif contains {int((~np.isfinite(arr)).sum())} NaN/Inf values")

    if not (x.shape == y.shape == z.shape):
        errors.append(f"Shape mismatch: x={x.shape}, y={y.shape}, z={z.shape}")
        return {"ok": False, "errors": errors, "warnings": warnings, "stats": stats}

    inv_x, inv_y, inv_z = (x < 0), (y < 0), (z < 0)
    if not (np.array_equal(inv_x, inv_y) and np.array_equal(inv_x, inv_z)):
        errors.append("Invalid-voxel masks differ across x.tif, y.tif, z.tif")
    invalid = inv_x | inv_y | inv_z
    valid = ~invalid

    if invalid.any():
        for name, arr in (("x", x), ("y", y), ("z", z)):
            bad_sent = arr[invalid] != -1.0
            if bad_sent.any():
                errors.append(f"{name}.tif has {int(bad_sent.sum())} invalid entries != -1.0 (min={arr[invalid].min():.3f})")

    # Check for suspicious 0.0 sentinel
    zero_all = valid & (x == 0.0) & (y == 0.0) & (z == 0.0)
    if zero_all.any():
        errors.append(f"Found {int(zero_all.sum())} (0,0,0) voxels (possible 0.0 sentinel instead of -1.0)")

    n_valid = int(valid.sum())
    stats["shape_hw"] = list(x.shape)
    stats["n_valid"] = n_valid
    stats["fill_frac"] = round(n_valid / max(x.size, 1), 4)

    if n_valid == 0:
        errors.append("Zero valid vertices in tifxyz")
        return {"ok": False, "errors": errors, "warnings": warnings, "stats": stats}

    xv, yv, zv = x[valid], y[valid], z[valid]
    bbox_actual = [[float(xv.min()), float(yv.min()), float(zv.min())],
                   [float(xv.max()), float(yv.max()), float(zv.max())]]
    stats["bbox_actual"] = [[round(v, 2) for v in row] for row in bbox_actual]

    if check_bounds:
        Z, Y, X = vol_shape_zyx
        if xv.min() < 0 or xv.max() > X or yv.min() < 0 or yv.max() > Y or zv.min() < 0 or zv.max() > Z:
            errors.append(f"Coordinates out of L0 bounds (X<={X}, Y<={Y}, Z<={Z}): {stats['bbox_actual']}")

    if "bbox" in meta:
        mb = np.asarray(meta["bbox"], dtype=np.float64)
        ab = np.asarray(bbox_actual, dtype=np.float64)
        if mb.shape != (2, 3) or np.max(np.abs(mb - ab)) > 5.0:
            warnings.append(f"meta.bbox {meta['bbox']} differs from actual {stats['bbox_actual']} by >5 vx")

    # Check grid step sizes, tears, and normal consistency (fold detection)
    pts = np.stack([x, y, z], axis=-1)
    du_ok = valid[:-1, :] & valid[1:, :]
    dv_ok = valid[:, :-1] & valid[:, 1:]
    du = np.linalg.norm(pts[1:, :] - pts[:-1, :], axis=-1)[du_ok]
    dv = np.linalg.norm(pts[:, 1:] - pts[:, :-1], axis=-1)[dv_ok]
    if du.size:
        stats["du_med_p99"] = [round(float(np.median(du)), 2), round(float(np.percentile(du, 99)), 2)]
    if dv.size:
        stats["dv_med_p99"] = [round(float(np.median(dv)), 2), round(float(np.percentile(dv, 99)), 2)]

    # Check scale vs actual median step
    if "scale" in meta and isinstance(meta["scale"], list) and len(meta["scale"]) == 2:
        su, sv = meta["scale"]
        if su <= 0 or sv <= 0:
            errors.append(f"Invalid meta.scale={meta['scale']}")
        elif du.size and dv.size:
            expected_step = 1.0 / max(su, 1e-6)
            med_step = 0.5 * (float(np.median(du)) + float(np.median(dv)))
            if abs(med_step - expected_step) / max(expected_step, 1e-6) > 0.5:
                warnings.append(f"meta.scale implies step {expected_step:.1f} vx but median grid step is {med_step:.1f} vx")

    # Quad normals & fold check
    q_ok = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
    if q_ok.any():
        a = pts[:-1, :-1]
        b = pts[1:, :-1]
        c = pts[:-1, 1:]
        d = pts[1:, 1:]
        qn = np.cross(b - a + d - c, c - a + d - b)
        qnorm = np.linalg.norm(qn, axis=-1)
        degen = q_ok & (qnorm < 1e-3)
        if degen.sum() > 0.05 * q_ok.sum():
            warnings.append(f"High degenerate quad rate: {int(degen.sum())}/{int(q_ok.sum())}")
        qn_unit = np.zeros_like(qn)
        good = q_ok & (qnorm >= 1e-3)
        qn_unit[good] = qn[good] / qnorm[good, None]
        # Adjacent quad dot products -> negative means fold/inversion
        adj_u = good[:-1, :] & good[1:, :]
        adj_v = good[:, :-1] & good[:, 1:]
        flips = 0
        total_adj = 0
        if adj_u.any():
            dots_u = (qn_unit[:-1, :] * qn_unit[1:, :]).sum(-1)[adj_u]
            flips += int((dots_u < -0.2).sum())
            total_adj += int(adj_u.sum())
        if adj_v.any():
            dots_v = (qn_unit[:, :-1] * qn_unit[:, 1:]).sum(-1)[adj_v]
            flips += int((dots_v < -0.2).sum())
            total_adj += int(adj_v.sum())
        stats["quad_fold_frac"] = round(flips / max(total_adj, 1), 5)
        if stats["quad_fold_frac"] > 0.02:
            errors.append(f"Excessive quad normal inversions (folds): {flips}/{total_adj} ({stats['quad_fold_frac']:.3%})")

        # Compute actual area in cm^2
        voxel_um = float(meta.get("voxel_size_um", 9.362))
        tri1 = 0.5 * np.linalg.norm(np.cross(b[q_ok] - a[q_ok], c[q_ok] - a[q_ok]), axis=-1)
        tri2 = 0.5 * np.linalg.norm(np.cross(d[q_ok] - b[q_ok], c[q_ok] - b[q_ok]), axis=-1)
        area_cm2 = float((tri1 + tri2).sum()) * (voxel_um * 1e-4) ** 2
        stats["area_cm2_computed"] = round(area_cm2, 4)
        stats["area_cm2_meta"] = meta.get("area_cm2")

    return {"ok": len(errors) == 0, "errors": errors, "warnings": warnings, "stats": stats}


def _verify_worker(args):
    seg_dir_str, vol_shape_zyx, check_bounds = args
    return verify_one_tifxyz(Path(seg_dir_str), vol_shape_zyx=vol_shape_zyx, check_bounds=check_bounds)


def verify_tifxyz_dir(
    target: Path,
    vol_shape_zyx=(18872, 8388, 8388),
    check_bounds: bool = True,
    workers: int | None = None,
) -> dict:
    target = Path(target)
    dirs = [target] if (target / "meta.json").exists() else sorted(p for p in target.glob("*.tifxyz") if p.is_dir())
    if not dirs:
        dirs = sorted(p.parent for p in target.rglob("meta.json"))
    if workers is None:
        workers = min(32, os.cpu_count() or 1)
    workers = max(1, min(int(workers), max(1, len(dirs))))
    if workers <= 1 or len(dirs) <= 4:
        results = [verify_one_tifxyz(d, vol_shape_zyx=vol_shape_zyx, check_bounds=check_bounds) for d in dirs]
    else:
        tasks = [(str(d), vol_shape_zyx, check_bounds) for d in dirs]
        chunksize = max(1, min(32, len(tasks) // (workers * 4) + 1))
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_verify_worker, tasks, chunksize=chunksize))
    all_ok = all(r["ok"] for r in results)
    return {"n_checked": len(results), "all_ok": all_ok, "results": results}


def main():
    ap = argparse.ArgumentParser(description="Independent verifier for VC3D-native tifxyz segments.")
    ap.add_argument("target", help="Single .tifxyz directory or parent directory containing .tifxyz folders")
    ap.add_argument("--no-bounds", action="store_true", help="Skip L0 volume bounds check")
    ap.add_argument("--jobs", "--workers", dest="workers", type=int, default=min(32, os.cpu_count() or 1),
                    help="Parallel worker processes (default: min(32, cpu_count))")
    ap.add_argument("--compact", action="store_true", help="Emit compact JSON output")
    args = ap.parse_args()
    out = verify_tifxyz_dir(
        Path(args.target),
        check_bounds=not args.no_bounds,
        workers=args.workers,
    )
    if args.compact:
        print(json.dumps(out, separators=(",", ":")))
    else:
        print(json.dumps(out, indent=2))
    sys.exit(0 if out["all_ok"] else 1)


if __name__ == "__main__":
    main()
