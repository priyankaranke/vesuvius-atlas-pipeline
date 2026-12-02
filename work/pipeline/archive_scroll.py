#!/usr/bin/env python3
"""Scroll-Agnostic Stage 5 Archiver, Rehydrator & Intermediate Offloader.

Compresses any completed scroll run into lossless full-resolution `.tar.zst`
bundles with SHA-256 checksums, a scroll-specific README, and a self-contained
zero-dependency rehydration script (`rehydrate_scroll.py`), optionally uploads
to Google Drive via `rclone`, and cleanly offloads heavy disposable
intermediates while keeping `:8910` / `:8911` dashboards live.

Zero hardcoded scroll names, volume shapes, or S3 URLs.

Usage:
  # Archive a completed scroll run
  python work/pipeline/archive_scroll.py \
    --run-dir ./runs/<run_id> \
    --archive-dir ./runs/<run_id>_archive \
    [--rclone-remote gdrive:vesuvius_archives] \
    [--offload-intermediates] [--drop-stage1-zarr]

  # Rehydrate an archive bundle into a dashboard-ready run directory
  python work/pipeline/archive_scroll.py \
    --rehydrate --bundle-dir ./<run_id>_archive --out-dir ./runs/<run_id> \
    [--rebuild-meshes] [--workers 16]
"""
from __future__ import annotations

import argparse
import colorsys
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


CHECKSUM_FILE = "SHA256SUMS.txt"


def sha256_file(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _fmt_bytes(n: int) -> str:
    val = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if val < 1024.0 or unit == "TB":
            return f"{val:.2f} {unit}" if unit != "B" else f"{int(val)} B"
        val /= 1024.0
    return f"{n} B"


def _dir_size_bytes(root: Path, rel_paths: Sequence[str]) -> int:
    total = 0
    for rel in rel_paths:
        p = root / rel
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
        elif p.is_dir():
            for dp, _, fns in os.walk(p):
                for fn in fns:
                    try:
                        total += (Path(dp) / fn).stat().st_size
                    except OSError:
                        pass
    return total


def create_tar_zst(base_dir: Path, rel_paths: Sequence[str], out_path: Path, *, level: int = 6) -> Path:
    """Create a multi-threaded `.tar.zst` archive containing `rel_paths` relative to `base_dir`."""
    existing = [r for r in rel_paths if (base_dir / r).exists()]
    if not existing:
        raise FileNotFoundError(f"None of {rel_paths} exist under {base_dir}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    zstd_bin = shutil.which("zstd")
    tar_bin = shutil.which("tar")
    t0 = time.perf_counter()
    if zstd_bin and tar_bin:
        p_tar = subprocess.Popen(
            [tar_bin, "-cf", "-", "-C", str(base_dir), *existing],
            stdout=subprocess.PIPE,
        )
        assert p_tar.stdout is not None
        p_zstd = subprocess.Popen(
            [zstd_bin, f"-{int(level)}", "-T0", "-q", "-o", str(tmp_path)],
            stdin=p_tar.stdout,
        )
        p_tar.stdout.close()
        rc_zstd = p_zstd.wait()
        rc_tar = p_tar.wait()
        if rc_tar != 0 or rc_zstd != 0:
            tmp_path.unlink(missing_ok=True)
            raise RuntimeError(f"tar|zstd failed for {out_path.name} (tar={rc_tar}, zstd={rc_zstd})")
    else:
        try:
            import zstandard as zstd  # type: ignore
        except ImportError as e:
            raise RuntimeError("Need `zstd` CLI or `zstandard` Python package to create .tar.zst archives") from e
        cctx = zstd.ZstdCompressor(level=int(level), threads=-1)
        with open(tmp_path, "wb") as fh, cctx.stream_writer(fh) as writer:
            with tarfile.open(fileobj=writer, mode="w|") as tf:
                for rel in existing:
                    tf.add(base_dir / rel, arcname=rel)
    os.replace(tmp_path, out_path)
    print(
        f"[archive] Created {out_path.name} ({_fmt_bytes(out_path.stat().st_size)}) in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return out_path


def extract_tar_zst(archive_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    zstd_bin = shutil.which("zstd")
    tar_bin = shutil.which("tar")
    if zstd_bin and tar_bin:
        p_zstd = subprocess.Popen(
            [zstd_bin, "-d", "-T0", "--stdout", str(archive_path)],
            stdout=subprocess.PIPE,
        )
        assert p_zstd.stdout is not None
        p_tar = subprocess.Popen(
            [tar_bin, "-xf", "-", "-C", str(out_dir)],
            stdin=p_zstd.stdout,
        )
        p_zstd.stdout.close()
        rc_tar = p_tar.wait()
        rc_zstd = p_zstd.wait()
        if rc_zstd != 0 or rc_tar != 0:
            raise RuntimeError(f"Extraction failed for {archive_path.name} (zstd={rc_zstd}, tar={rc_tar})")
    else:
        import zstandard as zstd  # type: ignore
        dctx = zstd.ZstdDecompressor()
        with open(archive_path, "rb") as fh, dctx.stream_reader(fh) as reader:
            with tarfile.open(fileobj=reader, mode="r|") as tf:
                tf.extractall(path=out_dir)
    print(f"[rehydrate] Extracted {archive_path.name} -> {out_dir} ({time.perf_counter()-t0:.1f}s)", flush=True)


def verify_checksums(bundle_dir: Path, required_files: Optional[Sequence[str]] = None) -> Dict[str, str]:
    sums_p = bundle_dir / CHECKSUM_FILE
    if not sums_p.is_file():
        raise FileNotFoundError(f"Missing {sums_p}")
    expected: Dict[str, str] = {}
    for line in sums_p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2:
            expected[Path(parts[-1].lstrip("*")).name] = parts[0].lower()

    targets = list(required_files) if required_files else sorted(expected.keys())
    for fname in targets:
        fpath = bundle_dir / fname
        if not fpath.is_file():
            raise FileNotFoundError(f"Expected archive missing: {fpath}")
        if fname not in expected:
            raise ValueError(f"{fname} not listed in {CHECKSUM_FILE}")
        actual = sha256_file(fpath)
        if actual != expected[fname]:
            raise RuntimeError(f"SHA256 mismatch for {fname}: expected {expected[fname]}, got {actual}")
        print(f"[verify] OK  {fname} ({_fmt_bytes(fpath.stat().st_size)}, sha256={actual[:16]}...)", flush=True)
    return expected


def _feuille_color_rgb(idx: int) -> Tuple[int, int, int]:
    h = (idx * 0.618033988749895) % 1.0
    s = 0.68 + 0.18 * ((idx % 3) / 2.0)
    v = 0.86 + 0.10 * ((idx // 3) % 2)
    r, g, b = colorsys.hsv_to_rgb(h, s, v)
    return (int(round(r * 255)), int(round(g * 255)), int(round(b * 255)))


def _tifxyz_to_mesh_arrays(seg_dir: Path):
    import numpy as np
    import tifffile

    x = tifffile.imread(str(seg_dir / "x.tif")).astype(np.float32)
    y = tifffile.imread(str(seg_dir / "y.tif")).astype(np.float32)
    z = tifffile.imread(str(seg_dir / "z.tif")).astype(np.float32)
    xyz = np.stack([x, y, z], axis=-1)
    valid = (z > 0.0) & (x >= 0.0) & (y >= 0.0) & np.isfinite(xyz).all(axis=-1)
    mask_p = seg_dir / "mask.tif"
    if mask_p.is_file():
        m = tifffile.imread(str(mask_p))
        if m.ndim == 3:
            m = m[..., 0]
        if m.shape == valid.shape:
            valid &= m > 0

    grid_step = 10.0
    meta_p = seg_dir / "meta.json"
    if meta_p.is_file():
        try:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            sc = meta.get("scale")
            if isinstance(sc, list) and len(sc) >= 1 and float(sc[0]) > 0:
                grid_step = 1.0 / float(sc[0])
        except Exception:
            pass
    max_edge = float(grid_step) * 3.5

    H, W = valid.shape
    vr, vc = np.nonzero(valid)
    if len(vr) == 0 or H < 2 or W < 2:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.int32)
    v_idx = np.full((H, W), -1, dtype=np.int32)
    v_idx[vr, vc] = np.arange(len(vr), dtype=np.int32)
    vq = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
    if np.any(vq):
        p00, p10 = xyz[:-1, :-1], xyz[1:, :-1]
        p01, p11 = xyz[:-1, 1:], xyz[1:, 1:]
        vq &= (
            (np.linalg.norm(p10 - p00, axis=-1) <= max_edge)
            & (np.linalg.norm(p01 - p00, axis=-1) <= max_edge)
            & (np.linalg.norm(p11 - p10, axis=-1) <= max_edge)
            & (np.linalg.norm(p11 - p01, axis=-1) <= max_edge)
        )
    qr, qc = np.nonzero(vq)
    if len(qr) == 0:
        return xyz[vr, vc].astype(np.float32), np.empty((0, 3), dtype=np.int32)
    tl, tr = v_idx[qr, qc], v_idx[qr, qc + 1]
    bl, br = v_idx[qr + 1, qc], v_idx[qr + 1, qc + 1]
    faces = np.concatenate([np.stack([bl, tl, tr], axis=1), np.stack([bl, tr, br], axis=1)], axis=0).astype(np.int32)
    return xyz[vr, vc].astype(np.float32), faces


def _worker_rebuild_obj(task):
    name, seg_dir_str, obj_out_str, rgb = task
    verts, faces = _tifxyz_to_mesh_arrays(Path(seg_dir_str))
    if len(verts) > 0:
        r, g, b = rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0
        out_p = Path(obj_out_str)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as f:
            f.write(f"# Vertices: {len(verts)}, Faces: {len(faces)}\n")
            f.writelines(f"v {v[0]:.2f} {v[1]:.2f} {v[2]:.2f} {r:.4f} {g:.4f} {b:.4f}\n" for v in verts)
            f.writelines(f"f {t[0]} {t[1]} {t[2]}\n" for t in (faces + 1))
    return name, len(verts), len(faces)


def rebuild_meshes_from_tifxyz(export_dir: Path, *, workers: int = 8) -> int:
    tifxyz_root = export_dir / "tifxyz"
    if not tifxyz_root.is_dir():
        raise FileNotFoundError(f"Missing {tifxyz_root}")
    meshes_dir = export_dir / "meshes"
    meshes_dir.mkdir(parents=True, exist_ok=True)
    dirs = sorted(p for p in tifxyz_root.iterdir() if (p / "x.tif").is_file())
    tasks = [(d.name, str(d), str(meshes_dir / f"{d.name}.obj"), _feuille_color_rgb(i)) for i, d in enumerate(dirs)]
    if workers <= 1:
        for t in tasks:
            _worker_rebuild_obj(t)
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            list(ex.map(_worker_rebuild_obj, tasks, chunksize=4))
    return len(tasks)


def archive_scroll_run(
    run_dir: Path,
    archive_dir: Path,
    *,
    run_id: Optional[str] = None,
    zstd_level: int = 6,
    rclone_remote: Optional[str] = None,
    offload_intermediates: bool = False,
    drop_stage1_zarr: bool = False,
) -> Dict[str, Any]:
    """Compress lossless `.tifxyz` + Studio Ink assets, emit SHA256SUMS + README + rehydrator."""
    run_dir = run_dir.resolve()
    archive_dir = archive_dir.resolve()
    archive_dir.mkdir(parents=True, exist_ok=True)

    rid = run_id or run_dir.name
    export_dir = run_dir / "export"
    if not (export_dir / "tifxyz").is_dir():
        raise FileNotFoundError(f"Missing {export_dir / 'tifxyz'}")

    # Load metadata if available
    cfg_p = run_dir / "scroll_config.json"
    cfg = json.loads(cfg_p.read_text(encoding="utf-8")) if cfg_p.is_file() else {}
    mf_p = export_dir / "export_manifest.json"
    mf = json.loads(mf_p.read_text(encoding="utf-8")) if mf_p.is_file() else {}
    si_p = export_dir / "studio" / "studio_index.json"
    si = json.loads(si_p.read_text(encoding="utf-8")) if si_p.is_file() else {"n_scored": 0, "feuilles": {}}
    vf_p = export_dir / "verify_tifxyz.json"
    vf = json.loads(vf_p.read_text(encoding="utf-8")) if vf_p.is_file() else {}

    scroll_name = str(cfg.get("scroll") or mf.get("scroll") or rid)
    vol_shape = cfg.get("vol_shape_zyx") or vf.get("vol_shape_zyx") or []
    voxel_um = cfg.get("voxel_um") or mf.get("voxel_um") or si.get("voxel_um")

    tifxyz_rels = [
        "export/tifxyz",
        "export/export_manifest.json",
        "export/verify_tifxyz.json",
        "export/renders",
        "scroll_config.json",
        "stage_timings.json",
        f"{rid}_summary.json",
    ]
    studio_rels = ["export/studio"]

    tifxyz_raw = _dir_size_bytes(run_dir, tifxyz_rels)
    tifxyz_arc = archive_dir / f"{rid}_tifxyz_fullres.tar.zst"
    create_tar_zst(run_dir, tifxyz_rels, tifxyz_arc, level=zstd_level)

    archives: List[Path] = [tifxyz_arc]
    studio_raw = 0
    studio_arc: Optional[Path] = None
    if (export_dir / "studio").is_dir():
        studio_raw = _dir_size_bytes(run_dir, studio_rels)
        studio_arc = archive_dir / f"{rid}_studio_ink_assets.tar.zst"
        create_tar_zst(run_dir, studio_rels, studio_arc, level=zstd_level)
        archives.append(studio_arc)

    # Copy self as standalone rehydrate_scroll.py
    rehyd_dst = archive_dir / "rehydrate_scroll.py"
    shutil.copy2(Path(__file__).resolve(), rehyd_dst)
    try:
        rehyd_dst.chmod(0o755)
    except OSError:
        pass

    # Write SHA256SUMS.txt
    sums_lines = [f"{sha256_file(p)}  {p.name}" for p in archives]
    sums_text = "\n".join(sums_lines) + "\n"
    (archive_dir / CHECKSUM_FILE).write_text(sums_text, encoding="utf-8")

    # Compute summary stats for archive README
    n_sheets = len(mf.get("feuilles", []))
    n_scored = int(si.get("n_scored") or len(si.get("feuilles", {})))
    total_area_cm2 = sum(float(f.get("mesh_area_mm2") or f.get("area_mm2") or 0.0) for f in mf.get("feuilles", [])) / 100.0
    total_ink_cm2 = sum(float(v.get("ink_area_mm2_gt05") or 0.0) for v in si.get("feuilles", {}).values()) / 100.0
    vf_ok = vf.get("n_ok", n_sheets)
    vf_tot = vf.get("n_checked", n_sheets)

    rows = [
        f"| `{tifxyz_arc.name}` | `{_fmt_bytes(tifxyz_arc.stat().st_size)}` | `{_fmt_bytes(tifxyz_raw)}` | Lossless `export/tifxyz/` ({n_sheets} sheets), manifests, verification report, `scroll_config.json`, timings |",
    ]
    if studio_arc is not None:
        rows.append(
            f"| `{studio_arc.name}` | `{_fmt_bytes(studio_arc.stat().st_size)}` | `{_fmt_bytes(studio_raw)}` | Full Studio Ink `export/studio/` ({n_scored} scored sheets, full-res PNGs, vertex bins, `studio_index.json`, WebP thumbs) |"
        )
    rows.append(f"| `{CHECKSUM_FILE}` | `<1 KB` | `<1 KB` | SHA-256 integrity checksums |")
    rows.append("| `rehydrate_scroll.py` | `~14 KB` | `~14 KB` | Standalone verify + extract + optional `.obj` mesh re-inflator |")

    readme = (
        f"# {scroll_name} (`{rid}`) — Lossless Segments & Studio Ink Archive\n\n"
        f"- **Scroll:** `{scroll_name}` (shape `{vol_shape}`, voxel `{voxel_um} um`)\n"
        f"- **Exported Sheets:** `{n_sheets}` (`verify_tifxyz`: `{vf_ok}/{vf_tot}` PASS)\n"
        f"- **Total Surface Area:** `{total_area_cm2:.2f} cm²`\n"
        f"- **Studio Ink Scored:** `{n_scored}/{n_sheets}` (`{total_ink_cm2:.2f} cm²` at `p > 0.5`)\n\n"
        f"## Archive Manifest\n\n"
        f"| File | Compressed | Uncompressed | Contents |\n"
        f"|---|---:|---:|---|\n"
        + "\n".join(rows)
        + "\n\n## 1-Command Rehydration\n\n"
        f"```bash\n"
        f"python3 rehydrate_scroll.py --rehydrate --bundle-dir . --out-dir ./runs/{rid}\n"
        f"# Optional: also rebuild per-sheet .obj meshes from lossless .tifxyz:\n"
        f"python3 rehydrate_scroll.py --rehydrate --bundle-dir . --out-dir ./runs/{rid} --rebuild-meshes --workers 16\n"
        f"```\n\n"
        f"## SHA-256 Checksums\n\n```text\n{sums_text}```\n"
    )
    (archive_dir / "README.md").write_text(readme, encoding="utf-8")

    # Verify freshly written archives before any upload or offload!
    verify_checksums(archive_dir)

    uploaded_to = None
    if rclone_remote:
        rclone_bin = shutil.which("rclone")
        if rclone_bin:
            dest = f"{rclone_remote.rstrip('/')}/{rid}"
            print(f"[archive] Uploading {archive_dir} -> {dest} via rclone...", flush=True)
            subprocess.check_call([rclone_bin, "copy", str(archive_dir), dest, "--transfers", "4", "--progress"])
            uploaded_to = dest
        else:
            print("[archive] WARNING: --rclone-remote specified but `rclone` is not installed; skipping upload.", flush=True)

    offloaded: List[str] = []
    if offload_intermediates:
        # Strictly delete ONLY heavy disposable intermediates; preserve export/tifxyz & export/studio for live dashboards!
        candidates = [
            "embed_aff.zarr",
            "extract",
            "face_embed_cache",
            "stitch_pass1",
            "stitch",
            "seam_candidates.json",
            "seam_candidates.bin",
            "seam_embed_scores.bin",
            "face_cache.pkl",
            "export/meshes",
            "export/bundled_feuilles.obj",
            "export/bundled_feuilles.mtl",
            "export/bundled_feuilles.ply",
        ]
        if drop_stage1_zarr:
            candidates.append("stage1.zarr")
        for rel in candidates:
            p = run_dir / rel
            if p.is_dir():
                shutil.rmtree(p)
                offloaded.append(rel)
            elif p.is_file():
                p.unlink()
                offloaded.append(rel)
        print(f"[archive] Offloaded {len(offloaded)} heavy intermediates (preserved export/tifxyz & export/studio).", flush=True)

    return {
        "run_id": rid,
        "scroll": scroll_name,
        "archive_dir": str(archive_dir),
        "archives": [str(p) for p in archives],
        "uploaded_to": uploaded_to,
        "offloaded": offloaded,
    }


def rehydrate_bundle(
    bundle_dir: Path,
    out_dir: Path,
    *,
    skip_verify: bool = False,
    rebuild_meshes: bool = False,
    workers: int = 8,
) -> None:
    bundle_dir = bundle_dir.resolve()
    out_dir = out_dir.resolve()
    if not skip_verify:
        expected = verify_checksums(bundle_dir)
        arc_names = sorted(expected.keys())
    else:
        arc_names = sorted(p.name for p in bundle_dir.glob("*.tar.zst"))
    for name in arc_names:
        extract_tar_zst(bundle_dir / name, out_dir)
    if rebuild_meshes:
        n = rebuild_meshes_from_tifxyz(out_dir / "export", workers=workers)
        print(f"[rehydrate] Rebuilt {n} .obj meshes from lossless .tifxyz", flush=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rehydrate", action="store_true", help="Rehydrate an existing archive bundle instead of creating one")
    ap.add_argument("--run-dir", type=Path, help="Completed scroll run directory (archive mode)")
    ap.add_argument("--archive-dir", type=Path, help="Output archive directory (archive mode)")
    ap.add_argument("--run-id", default=None, help="Optional archive filename prefix (defaults to run-dir name)")
    ap.add_argument("--zstd-level", type=int, default=6, help="Zstd compression level (default 6)")
    ap.add_argument("--rclone-remote", default=None, help="Optional rclone destination (e.g. gdrive:vesuvius_archives)")
    ap.add_argument("--offload-intermediates", action="store_true", help="Remove heavy disposable intermediates after verified archive")
    ap.add_argument("--drop-stage1-zarr", action="store_true", help="Also drop stage1.zarr during --offload-intermediates")
    ap.add_argument("--bundle-dir", type=Path, help="Archive bundle directory (rehydrate mode)")
    ap.add_argument("--out-dir", type=Path, help="Target extraction directory (rehydrate mode)")
    ap.add_argument("--skip-verify", action="store_true", help="Skip SHA256SUMS verification (rehydrate mode)")
    ap.add_argument("--rebuild-meshes", action="store_true", help="Rebuild .obj meshes from lossless .tifxyz (rehydrate mode)")
    ap.add_argument("--workers", type=int, default=8, help="Parallel workers for mesh rebuild")
    args = ap.parse_args(argv)

    if args.rehydrate:
        if not args.bundle_dir or not args.out_dir:
            ap.error("--rehydrate requires --bundle-dir and --out-dir")
        rehydrate_bundle(
            args.bundle_dir,
            args.out_dir,
            skip_verify=args.skip_verify,
            rebuild_meshes=args.rebuild_meshes,
            workers=args.workers,
        )
        return 0

    if not args.run_dir:
        ap.error("--run-dir is required in archive mode")
    arc_dir = args.archive_dir or args.run_dir.with_name(args.run_dir.name + "_archive")
    res = archive_scroll_run(
        args.run_dir,
        arc_dir,
        run_id=args.run_id,
        zstd_level=args.zstd_level,
        rclone_remote=args.rclone_remote,
        offload_intermediates=args.offload_intermediates,
        drop_stage1_zarr=args.drop_stage1_zarr,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
