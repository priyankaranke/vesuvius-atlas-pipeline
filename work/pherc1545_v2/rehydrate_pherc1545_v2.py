#!/usr/bin/env python3
"""Self-contained Rehydration & Mesh Re-Inflation Tool for PHerc1545 Baseline v2 Google Drive Archive.

Verifies SHA256SUMS.txt, extracts the lossless `.tifxyz` and Studio Ink `.tar.zst` archives
into the standard `runs/pherc1545_v2/` layout (ready for both the `:8910` 3D Dashboard and
`:8911` Fast Ink Gallery), and optionally regenerates:
  - Full-resolution per-sheet Wavefront `.obj` meshes (`export/meshes/<feuille>.obj`)
  - Bundled multi-sheet colored `export/bundled_feuilles.{obj,mtl}` and binary `bundled_feuilles.ply`
  - Pre-baked WebP/JPEG thumbnails (`export/studio/thumbs/`) if missing or requested

Zero repository dependencies required! Needs only Python 3.9+, `zstd` (or `pip install zstandard`),
and for `--rebuild-meshes` / `--rebuild-thumbs`: `numpy`, `tifffile`, `Pillow`.

Examples:
  # 1. Verify checksums & extract both archives into ./runs/pherc1545_v2/
  python rehydrate_pherc1545_v2.py --bundle-dir . --out-dir ./runs/pherc1545_v2

  # 2. Extract AND re-inflate full-res .obj/.ply meshes directly from lossless .tifxyz
  python rehydrate_pherc1545_v2.py --bundle-dir . --out-dir ./runs/pherc1545_v2 --rebuild-meshes --workers 16

  # 3. Extract AND also force-regenerate :8911 gallery WebP thumbnails
  python rehydrate_pherc1545_v2.py --bundle-dir . --out-dir ./runs/pherc1545_v2 --rebuild-thumbs --workers 16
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
from typing import Any, Dict, List, Optional, Tuple

TIFXYZ_ARCHIVE = "pherc1545_v2_tifxyz_fullres.tar.zst"
STUDIO_ARCHIVE = "pherc1545_v2_studio_ink_assets.tar.zst"
CHECKSUM_FILE = "SHA256SUMS.txt"


# ---------------------------------------------------------------------------
# 1. Checksum Verification & Zstd Archive Extraction
# ---------------------------------------------------------------------------

def sha256_file(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def verify_checksums(bundle_dir: Path, required_files: List[str]) -> None:
    sums_p = bundle_dir / CHECKSUM_FILE
    if not sums_p.is_file():
        raise FileNotFoundError(f"Missing {sums_p}; pass --skip-verify if intentional.")
    expected: Dict[str, str] = {}
    for line in sums_p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2:
            digest = parts[0].lower()
            fname = Path(parts[-1].lstrip("*")).name
            expected[fname] = digest

    for fname in required_files:
        fpath = bundle_dir / fname
        if not fpath.is_file():
            raise FileNotFoundError(f"Expected archive not found: {fpath}")
        if fname not in expected:
            raise ValueError(f"{fname} not listed in {CHECKSUM_FILE}")
        t0 = time.perf_counter()
        actual = sha256_file(fpath)
        if actual != expected[fname]:
            raise RuntimeError(
                f"SHA256 MISMATCH for {fname}!\n  expected: {expected[fname]}\n  actual:   {actual}"
            )
        print(f"[verify] OK  {fname} ({fpath.stat().st_size / 1e9:.2f} GB, sha256={actual[:16]}..., {time.perf_counter()-t0:.1f}s)", flush=True)


def extract_tar_zst(archive_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    zstd_bin = shutil.which("zstd")
    tar_bin = shutil.which("tar")
    if zstd_bin and tar_bin:
        # Fast multi-threaded native zstd -> tar pipeline (works identically on macOS BSD tar & GNU tar)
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
        try:
            import zstandard as zstd  # type: ignore
        except ImportError as e:
            raise RuntimeError(
                "Neither `zstd` CLI nor Python `zstandard` package found. "
                "Install via `brew install zstd` / `apt install zstd` or `pip install zstandard`."
            ) from e
        dctx = zstd.ZstdDecompressor()
        with open(archive_path, "rb") as fh, dctx.stream_reader(fh) as reader:
            with tarfile.open(fileobj=reader, mode="r|") as tf:
                tf.extractall(path=out_dir)
    print(f"[extract] Done {archive_path.name} -> {out_dir} ({time.perf_counter()-t0:.1f}s)", flush=True)


# ---------------------------------------------------------------------------
# 2. Lossless `.tifxyz` -> Full-Res `.obj` / `.mtl` / Binary `.ply` Re-Inflation
# ---------------------------------------------------------------------------

def _feuille_color_rgb(idx: int) -> Tuple[int, int, int]:
    """Deterministic high-contrast golden-ratio RGB palette for feuille index."""
    h = (idx * 0.618033988749895) % 1.0
    s = 0.68 + 0.18 * ((idx % 3) / 2.0)
    v = 0.86 + 0.10 * (((idx // 3) % 2))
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
    dr = np.zeros_like(xyz)
    dc = np.zeros_like(xyz)
    if H >= 2:
        both_r = valid[:-2, :] & valid[2:, :]
        dr[1:-1] = np.where(both_r[..., None], xyz[2:] - xyz[:-2], 0.0)
        fwd_r = valid[:-1, :] & valid[1:, :]
        need_fwd = (np.linalg.norm(dr[:-1], axis=-1) < 1e-6) & fwd_r
        dr[:-1] = np.where(need_fwd[..., None], xyz[1:] - xyz[:-1], dr[:-1])
        need_bwd = (np.linalg.norm(dr[1:], axis=-1) < 1e-6) & fwd_r
        dr[1:] = np.where(need_bwd[..., None], xyz[1:] - xyz[:-1], dr[1:])
    if W >= 2:
        both_c = valid[:, :-2] & valid[:, 2:]
        dc[:, 1:-1] = np.where(both_c[..., None], xyz[:, 2:] - xyz[:, :-2], 0.0)
        fwd_c = valid[:, :-1] & valid[:, 1:]
        need_fwd = (np.linalg.norm(dc[:, :-1], axis=-1) < 1e-6) & fwd_c
        dc[:, :-1] = np.where(need_fwd[..., None], xyz[:, 1:] - xyz[:, :-1], dc[:, :-1])
        need_bwd = (np.linalg.norm(dc[:, 1:], axis=-1) < 1e-6) & fwd_c
        dc[:, 1:] = np.where(need_bwd[..., None], xyz[:, 1:] - xyz[:, :-1], dc[:, 1:])

    nrm = np.cross(dr, dc)
    mag = np.linalg.norm(nrm, axis=-1, keepdims=True)
    nrm = np.where(mag > 1e-6, nrm / np.maximum(mag, 1e-6), np.array([0.0, 0.0, 1.0], dtype=np.float32))

    vr, vc = np.nonzero(valid)
    if len(vr) == 0 or H < 2 or W < 2:
        return (
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.int32),
        )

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
        return (
            xyz[vr, vc].astype(np.float32),
            nrm[vr, vc].astype(np.float32),
            np.empty((0, 3), dtype=np.int32),
        )
    tl, tr = v_idx[qr, qc], v_idx[qr, qc + 1]
    bl, br = v_idx[qr + 1, qc], v_idx[qr + 1, qc + 1]
    faces = np.concatenate([np.stack([bl, tl, tr], axis=1), np.stack([bl, tr, br], axis=1)], axis=0).astype(np.int32)
    return xyz[vr, vc].astype(np.float32), nrm[vr, vc].astype(np.float32), faces


def _worker_rebuild_one_obj(task):
    name, seg_dir_str, obj_out_str, color_rgb, write_single = task
    verts, nrms, faces = _tifxyz_to_mesh_arrays(Path(seg_dir_str))
    if write_single and len(verts) > 0:
        r, g, b = color_rgb[0] / 255.0, color_rgb[1] / 255.0, color_rgb[2] / 255.0
        out_p = Path(obj_out_str)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as f:
            f.write(f"# Vertices: {len(verts)}, Faces: {len(faces)}\n")
            f.writelines(f"v {v[0]:.2f} {v[1]:.2f} {v[2]:.2f} {r:.4f} {g:.4f} {b:.4f}\n" for v in verts)
            f.writelines(f"vn {n[0]:.4f} {n[1]:.4f} {n[2]:.4f}\n" for n in nrms)
            f.writelines(f"f {t[0]}//{t[0]} {t[1]}//{t[1]} {t[2]}//{t[2]}\n" for t in (faces + 1))
    return (name, len(verts), len(faces))


def rebuild_meshes_from_tifxyz(
    export_dir: Path,
    *,
    write_single_objs: bool = True,
    write_bundled_obj: bool = True,
    write_bundled_ply: bool = True,
    workers: int = 8,
) -> None:
    import numpy as np

    tifxyz_root = export_dir / "tifxyz"
    if not tifxyz_root.is_dir():
        raise FileNotFoundError(f"Missing {tifxyz_root}")

    # Preserve manifest order & colors when export_manifest.json is available
    manifest_p = export_dir / "export_manifest.json"
    entries: List[Tuple[str, Path, Tuple[int, int, int]]] = []
    if manifest_p.is_file():
        mf = json.loads(manifest_p.read_text(encoding="utf-8"))
        for idx, rec in enumerate(mf.get("feuilles", [])):
            name = str(rec["name"])
            sdir = tifxyz_root / name
            if not (sdir / "x.tif").is_file():
                continue
            col = rec.get("color_rgb")
            rgb = (int(col[0]), int(col[1]), int(col[2])) if isinstance(col, list) and len(col) == 3 else _feuille_color_rgb(idx)
            entries.append((name, sdir, rgb))
    if not entries:
        for idx, sdir in enumerate(sorted(p for p in tifxyz_root.iterdir() if (p / "x.tif").is_file())):
            entries.append((sdir.name, sdir, _feuille_color_rgb(idx)))

    t0 = time.perf_counter()
    meshes_dir = export_dir / "meshes"
    if write_single_objs:
        meshes_dir.mkdir(parents=True, exist_ok=True)
        tasks = [(name, str(sdir), str(meshes_dir / f"{name}.obj"), rgb, True) for name, sdir, rgb in entries]
        total_v = total_f = 0
        if workers <= 1:
            for t in tasks:
                _, nv, nf = _worker_rebuild_one_obj(t)
                total_v += nv
                total_f += nf
        else:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                for _, nv, nf in ex.map(_worker_rebuild_one_obj, tasks, chunksize=4):
                    total_v += nv
                    total_f += nf
        print(
            f"[meshes] Rebuilt {len(entries)} per-sheet .obj meshes "
            f"({total_v:,} verts, {total_f:,} tris) in {time.perf_counter()-t0:.1f}s",
            flush=True,
        )

    if write_bundled_obj or write_bundled_ply:
        t_b = time.perf_counter()
        all_v, all_n, all_c, all_f = [], [], [], []
        v_off_0 = 0
        obj_p = export_dir / "bundled_feuilles.obj"
        mtl_p = export_dir / "bundled_feuilles.mtl"

        of = open(obj_p, "w", encoding="utf-8") if write_bundled_obj else None
        mf_out = open(mtl_p, "w", encoding="utf-8") if write_bundled_obj else None
        if of:
            of.write(f"mtllib {mtl_p.name}\n")
        try:
            for name, sdir, rgb in entries:
                verts, nrms, faces = _tifxyz_to_mesh_arrays(sdir)
                if len(verts) == 0:
                    continue
                r, g, b = rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0
                if mf_out and of:
                    mf_out.write(f"newmtl {name}\nKd {r:.4f} {g:.4f} {b:.4f}\nKa {0.25*r:.4f} {0.25*g:.4f} {0.25*b:.4f}\nKs 0.08 0.08 0.08\nNs 16.0\nd 1.0\n\n")
                    of.write(f"g {name}\nusemtl {name}\n")
                    of.writelines(f"v {v[0]:.2f} {v[1]:.2f} {v[2]:.2f} {r:.4f} {g:.4f} {b:.4f}\n" for v in verts)
                    of.writelines(f"vn {n[0]:.4f} {n[1]:.4f} {n[2]:.4f}\n" for n in nrms)
                    f_off = faces + (v_off_0 + 1)
                    of.writelines(f"f {t[0]}//{t[0]} {t[1]}//{t[1]} {t[2]}//{t[2]}\n" for t in f_off)
                if write_bundled_ply:
                    all_v.append(verts)
                    all_n.append(nrms)
                    all_c.append(np.broadcast_to(np.array(rgb, dtype=np.uint8), (len(verts), 3)).copy())
                    all_f.append(faces + v_off_0)
                v_off_0 += len(verts)
        finally:
            if of:
                of.close()
            if mf_out:
                mf_out.close()

        if write_bundled_ply and all_v:
            V = np.concatenate(all_v, axis=0)
            N = np.concatenate(all_n, axis=0)
            C = np.concatenate(all_c, axis=0)
            F = np.concatenate(all_f, axis=0)
            ply_p = export_dir / "bundled_feuilles.ply"
            header = (
                "ply\nformat binary_little_endian 1.0\n"
                f"element vertex {len(V)}\n"
                "property float x\nproperty float y\nproperty float z\n"
                "property float nx\nproperty float ny\nproperty float nz\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\n"
                f"element face {len(F)}\n"
                "property list uchar int vertex_indices\nend_header\n"
            )
            v_dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
            v_buf = np.empty(len(V), dtype=v_dt)
            v_buf["x"], v_buf["y"], v_buf["z"] = V[:, 0], V[:, 1], V[:, 2]
            v_buf["nx"], v_buf["ny"], v_buf["nz"] = N[:, 0], N[:, 1], N[:, 2]
            v_buf["r"], v_buf["g"], v_buf["b"] = C[:, 0], C[:, 1], C[:, 2]
            f_dt = np.dtype([("cnt", "u1"), ("i0", "<i4"), ("i1", "<i4"), ("i2", "<i4")])
            f_buf = np.empty(len(F), dtype=f_dt)
            f_buf["cnt"] = 3
            f_buf["i0"], f_buf["i1"], f_buf["i2"] = F[:, 0], F[:, 1], F[:, 2]
            with open(ply_p, "wb") as pf:
                pf.write(header.encode("ascii"))
                v_buf.tofile(pf)
                f_buf.tofile(pf)
        print(f"[meshes] Rebuilt bundled_feuilles.{{obj,mtl,ply}} ({v_off_0:,} verts) in {time.perf_counter()-t_b:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# 3. Standalone Fast Ink Gallery Thumbnail Re-Baker (Zero Repo Deps)
# ---------------------------------------------------------------------------

def _make_turbo_lut():
    import numpy as np
    t = np.linspace(0.0, 1.0, 256, dtype=np.float64)
    r = np.clip(0.13572138 + t * (4.61539260 + t * (-42.66032258 + t * (132.13108234 + t * (-152.94239396 + t * 59.28637943)))), 0.0, 1.0)
    g = np.clip(0.09140261 + t * (2.19418839 + t * (4.84296658 + t * (-14.18503333 + t * (4.27729857 + t * 2.82956604)))), 0.0, 1.0)
    b = np.clip(0.10667330 + t * (12.64194608 + t * (-60.58204836 + t * (110.36276771 + t * (-89.90310912 + t * 27.34824973)))), 0.0, 1.0)
    return np.stack([np.rint(r * 255.0), np.rint(g * 255.0), np.rint(b * 255.0)], axis=1).astype(np.uint8)


def _worker_thumb_one(task):
    import numpy as np
    from PIL import Image, features as pil_features

    ct_s, st_s, thumbs_s, fid, max_size, force = task
    ext = "webp" if pil_features.check("webp") else "jpg"
    thumbs_dir = Path(thumbs_s)
    out_ov = thumbs_dir / f"{fid}_overlay.{ext}"
    out_ct = thumbs_dir / f"{fid}_ct.{ext}"
    out_ink = thumbs_dir / f"{fid}_ink.{ext}"
    if not force and out_ov.is_file() and out_ct.is_file() and out_ink.is_file():
        return "skipped"

    ct_p = Path(ct_s) if ct_s else None
    st_p = Path(st_s) if st_s else None
    ct_img = Image.open(ct_p).convert("L") if ct_p and ct_p.is_file() else None
    st_img = Image.open(st_p).convert("L") if st_p and st_p.is_file() else None
    ref = ct_img or st_img
    if ref is None:
        return "missing"

    w0, h0 = ref.size
    sc = min(1.0, float(max_size) / float(max(w0, h0, 1)))
    tw, th = max(1, int(round(w0 * sc))), max(1, int(round(h0 * sc)))
    lut = _make_turbo_lut()

    ct_u8 = np.asarray(ct_img.resize((tw, th), Image.Resampling.BILINEAR), dtype=np.uint8) if ct_img else None
    st_u8 = None
    if st_img is not None:
        raw = np.asarray(st_img, dtype=np.uint8)
        if max(raw.shape) > max(tw, th) * 1.5:
            sr, sc_ = max(1, raw.shape[0] // th), max(1, raw.shape[1] // tw)
            hr, hc = (raw.shape[0] // sr) * sr, (raw.shape[1] // sc_) * sc_
            pooled = raw[:hr, :hc].reshape(hr // sr, sr, hc // sc_, sc_).max(axis=(1, 3))
            st_u8 = np.asarray(Image.fromarray(pooled).resize((tw, th), Image.Resampling.BILINEAR), dtype=np.uint8)
        else:
            st_u8 = np.asarray(st_img.resize((tw, th), Image.Resampling.BILINEAR), dtype=np.uint8)

    rgb = np.stack([ct_u8, ct_u8, ct_u8], axis=-1).astype(np.float32) if ct_u8 is not None else np.full((th, tw, 3), 12.0, dtype=np.float32)
    thr_u8 = 71  # 0.28 * 255
    if st_u8 is not None:
        m = st_u8 >= thr_u8
        if np.any(m):
            vals = st_u8[m]
            ink = lut[vals].astype(np.float32)
            ramp = np.clip((vals.astype(np.float32) - thr_u8) / max(255.0 - thr_u8, 1.0), 0.0, 1.0)
            a = (0.86 * (0.45 + 0.55 * ramp))[:, None]
            rgb[m] = rgb[m] * (1.0 - a) + ink * a

    ink_rgb = np.full((th, tw, 3), 10, dtype=np.uint8)
    if st_u8 is not None:
        m2 = st_u8 >= 13
        if np.any(m2):
            vals = st_u8[m2]
            fade = np.clip((vals.astype(np.float32) - 13.0) / 64.0, 0.25, 1.0)[:, None]
            ink_rgb[m2] = np.clip(np.rint(10.0 * (1.0 - fade) + lut[vals].astype(np.float32) * fade), 0, 255).astype(np.uint8)

    fmt = "WEBP" if ext == "webp" else "JPEG"
    kw = {"quality": 84, "method": 4} if fmt == "WEBP" else {"quality": 84, "optimize": True}
    Image.fromarray(np.clip(np.rint(rgb), 0, 255).astype(np.uint8)).save(out_ov, format=fmt, **kw)
    Image.fromarray(ct_u8, mode="L").convert("RGB").save(out_ct, format=fmt, **kw) if ct_u8 is not None else Image.fromarray(np.clip(np.rint(rgb), 0, 255).astype(np.uint8)).save(out_ct, format=fmt, **kw)
    Image.fromarray(ink_rgb).save(out_ink, format=fmt, **kw)
    return "baked"


def rebuild_gallery_thumbs(export_dir: Path, *, workers: int = 8, max_size: int = 576, force: bool = False) -> None:
    studio_dir = export_dir / "studio"
    if not studio_dir.is_dir():
        print(f"[thumbs] Skipping (no {studio_dir})", flush=True)
        return
    thumbs_dir = studio_dir / "thumbs"
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    fids = sorted({p.name[: -len("_studio.png")] for p in studio_dir.glob("*_studio.png")})
    tasks = [
        (
            str(studio_dir / f"{fid}_ct.png") if (studio_dir / f"{fid}_ct.png").is_file() else "",
            str(studio_dir / f"{fid}_studio.png"),
            str(thumbs_dir),
            fid,
            max_size,
            force,
        )
        for fid in fids
    ]
    t0 = time.perf_counter()
    baked = skipped = 0
    if workers <= 1 or len(tasks) <= 4:
        for t in tasks:
            r = _worker_thumb_one(t)
            baked += int(r == "baked")
            skipped += int(r == "skipped")
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for r in ex.map(_worker_thumb_one, tasks, chunksize=4):
                baked += int(r == "baked")
                skipped += int(r == "skipped")
    print(f"[thumbs] total={len(tasks)} baked={baked} skipped={skipped} in {time.perf_counter()-t0:.1f}s", flush=True)


def main() -> int:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bundle-dir", type=Path, default=Path("."), help="Directory containing the .tar.zst archives + SHA256SUMS.txt")
    p.add_argument("--out-dir", type=Path, default=Path("./runs/pherc1545_v2"), help="Target directory matching runs/pherc1545_v2/")
    p.add_argument("--tifxyz-only", action="store_true", help="Extract only pherc1545_v2_tifxyz_fullres.tar.zst")
    p.add_argument("--studio-only", action="store_true", help="Extract only pherc1545_v2_studio_ink_assets.tar.zst")
    p.add_argument("--skip-verify", action="store_true", help="Skip SHA256SUMS.txt verification")
    p.add_argument("--skip-extract", action="store_true", help="Skip extraction (only run --rebuild-meshes / --rebuild-thumbs)")
    p.add_argument("--rebuild-meshes", action="store_true", help="Re-inflate export/meshes/*.obj + bundled_feuilles.{obj,mtl,ply} from lossless .tifxyz")
    p.add_argument("--no-single-objs", action="store_true", help="With --rebuild-meshes, skip individual meshes/*.obj (only build bundled .obj/.ply)")
    p.add_argument("--rebuild-thumbs", action="store_true", help="Regenerate :8911 Fast Ink Gallery WebP thumbnails under export/studio/thumbs/")
    p.add_argument("--force-thumbs", action="store_true", help="Overwrite existing thumbnails when running --rebuild-thumbs")
    p.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 4), help="Parallel CPU workers for mesh/thumbnail rebuild")
    args = p.parse_args()

    archives: List[str] = []
    if not args.studio_only:
        archives.append(TIFXYZ_ARCHIVE)
    if not args.tifxyz_only:
        archives.append(STUDIO_ARCHIVE)

    if not args.skip_extract:
        if not args.skip_verify:
            verify_checksums(args.bundle_dir, archives)
        for arc in archives:
            extract_tar_zst(args.bundle_dir / arc, args.out_dir)

    export_dir = args.out_dir / "export"
    if args.rebuild_meshes:
        rebuild_meshes_from_tifxyz(
            export_dir,
            write_single_objs=not args.no_single_objs,
            write_bundled_obj=True,
            write_bundled_ply=True,
            workers=args.workers,
        )

    thumbs_dir = export_dir / "studio" / "thumbs"
    if args.rebuild_thumbs or (
        (export_dir / "studio").is_dir()
        and (not thumbs_dir.is_dir() or not any(thumbs_dir.iterdir()))
    ):
        rebuild_gallery_thumbs(export_dir, workers=args.workers, force=args.force_thumbs)

    # Quick summary
    n_tif = len(list((export_dir / "tifxyz").iterdir())) if (export_dir / "tifxyz").is_dir() else 0
    n_st = len(list((export_dir / "studio").glob("*_studio.png"))) if (export_dir / "studio").is_dir() else 0
    print(f"\n[rehydrate] COMPLETE -> {args.out_dir.resolve()}")
    print(f"  tifxyz segments: {n_tif} | studio-scored sheets: {n_st}")
    print(f"  Ready for :8910 3D Dashboard & :8911 Fast Ink Gallery (--runs-dir {args.out_dir.resolve().parent})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
