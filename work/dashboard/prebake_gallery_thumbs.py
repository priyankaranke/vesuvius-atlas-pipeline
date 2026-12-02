#!/usr/bin/env python3
"""Pre-bake ultra-fast WebP/JPEG preview thumbnails for the Fast Ink Gallery (:8911).

Generates compact downsampled preview thumbnails (~20-60 KB each, max 768 px) under
`<export_dir>/studio/thumbs/` for every sheet scored by Studio Ink:
  - `<fid>_overlay.webp`  CT + exact 48% Google Turbo Submission Studio Ink overlay
                          (per-sheet [q01, q995] window, full-res composite + LANCZOS)
  - `<fid>_ct.webp`       Grayscale CT unwrap preview
  - `<fid>_ink.webp`      Exact [q01, q995] Google Turbo Studio Ink heatmap
  - `.thumb_version`      Version marker (`subturbo_v2`) for automatic stale-thumb invalidation

Usage:
  # Single export dir (e.g. on 51.17 right before offload, using idle CPUs):
  python prebake_gallery_thumbs.py --export-dir /home/ubuntu/qual-reverse-eng/runs/pherc1545_v2/export --workers 32

  # All tracks under --runs-dir (e.g. polite --workers 8 on 59.124):
  python prebake_gallery_thumbs.py --runs-dir /home/ubuntu/qual-reverse-eng/runs --workers 8
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, features as pil_features

THUMB_VERSION = "subturbo_v2"
THUMB_VERSION_FILE = ".thumb_version"
DEFAULT_MAX_SIZE = 768
DEFAULT_THRESH = 0.0
DEFAULT_OPACITY = 0.48

# Exact 256-entry Google Anton Mikhailov Turbo RGB LUT
# Matches turbo_render.py (submission_composite) byte-for-byte.
_TURBO_COEF = np.array(
    [
        [0.13572138, 4.6153926, -42.66032258, 132.13108234, -152.94239396, 59.28637943],
        [0.09140261, 2.19418839, 4.84296658, -14.18503333, 4.27729857, 2.82956604],
        [0.1066733, 12.64194608, -60.58204836, 110.36276771, -89.90310912, 27.34824973],
    ],
    dtype=np.float64,
)


def _make_turbo_lut() -> np.ndarray:
    x = np.arange(256, dtype=np.float64) / 255.0
    v = np.stack([x**i for i in range(6)], axis=1) @ _TURBO_COEF.T
    return np.floor(255.0 * np.clip(v, 0.0, 1.0) + 0.5).astype(np.uint8)


TURBO_LUT = _make_turbo_lut()
HAS_WEBP = bool(pil_features.check("webp"))
THUMB_EXT = "webp" if HAS_WEBP else "jpg"
THUMB_MIME = "image/webp" if HAS_WEBP else "image/jpeg"


def read_thumbs_version(thumbs_dir: Path) -> Tuple[str, int]:
    """Return `(version_str, mtime_ns)` for `thumbs_dir/.thumb_version`, or `("", 0)` if absent."""
    vp = thumbs_dir / THUMB_VERSION_FILE
    if not vp.is_file():
        return "", 0
    try:
        st = vp.stat()
        return vp.read_text(encoding="utf-8").strip(), int(st.st_mtime_ns)
    except Exception:
        return "", 0


def ensure_thumbs_version(thumbs_dir: Path) -> int:
    """Ensure `thumbs_dir/.thumb_version` equals `THUMB_VERSION` and return its `mtime_ns`.

    When migrating from an older thumb version (or unversioned legacy `gallery_v1` thumbs),
    stale cached `*.webp` / `*.jpg` files inside `thumbs_dir` are purged before writing the
    new `.thumb_version` marker so legacy thumbnails are never served or skipped.
    """
    ver, mt_ns = read_thumbs_version(thumbs_dir)
    if ver == THUMB_VERSION and mt_ns > 0:
        return mt_ns
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    # Purge legacy cached thumbnails in this thumbs cache dir before stamping new version
    try:
        with os.scandir(thumbs_dir) as it:
            for entry in it:
                fn = entry.name
                if fn.endswith((".webp", ".jpg", ".jpeg")) and entry.is_file():
                    try:
                        os.unlink(entry.path)
                    except OSError:
                        pass
    except OSError:
        pass
    vp = thumbs_dir / THUMB_VERSION_FILE
    tmp = vp.with_name(f".{vp.name}.{os.getpid()}.tmp")
    tmp.write_text(f"{THUMB_VERSION}\n", encoding="utf-8")
    os.replace(tmp, vp)
    return int(vp.stat().st_mtime_ns)


def compute_prob_window(p: np.ndarray, cov: np.ndarray) -> List[float]:
    """Exact per-sheet [q01, q995] probability window matching `turbo_render.window_of`."""
    values = np.nan_to_num(np.asarray(p, dtype=np.float64))[np.asarray(cov, dtype=bool)]
    if values.size:
        step = max(1, len(values) // 1_000_000)
        low, high = np.quantile(values[::step], [0.01, 0.995])
    else:
        low, high = 0.0, 1.0
    return [float(low), float(high)] if high > low else [0.0, 1.0]


def quantize_turbo_index(p: np.ndarray, win: Tuple[float, float]) -> np.ndarray:
    """Exact 16-bit pre-quantized Turbo LUT index matching `turbo_render._quantize_index`."""
    q = (
        np.rint(np.clip(np.nan_to_num(np.asarray(p, dtype=np.float64)), 0.0, 1.0) * 65535.0)
        .astype(np.uint16)
        .astype(np.float64)
        / 65535.0
    )
    span = max(1e-6, float(win[1]) - float(win[0]))
    return np.floor(255.0 * np.clip((q - float(win[0])) / span, 0.0, 1.0) + 0.5).astype(np.uint8)


def compose_submission_turbo_rgb(
    ct_u8: Optional[np.ndarray],
    st_u8: Optional[np.ndarray],
    *,
    opacity: float = DEFAULT_OPACITY,
    window: Optional[Tuple[float, float]] = None,
    cov: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Exact 48% Google Turbo submission composite matching `turbo_render.submission_composite` byte-for-byte."""
    if ct_u8 is None and st_u8 is None:
        return np.zeros((4, 4, 3), dtype=np.uint8)
    if ct_u8 is None:
        ct_u8 = np.zeros_like(st_u8, dtype=np.uint8)
    if st_u8 is None:
        return np.repeat(ct_u8[..., None], 3, axis=-1)
    if ct_u8.shape != st_u8.shape:
        st_u8 = np.asarray(
            Image.fromarray(st_u8).resize((ct_u8.shape[1], ct_u8.shape[0]), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )

    ct_rgb = np.repeat(ct_u8[..., None], 3, axis=-1)
    op = float(np.clip(opacity, 0.0, 1.0))
    if op <= 0.0:
        return ct_rgb

    p = st_u8.astype(np.float64) / 255.0
    cov_mask = np.asarray(cov, dtype=bool) if cov is not None else ((ct_u8 > 0) | (st_u8 > 0))
    win = (float(window[0]), float(window[1])) if window is not None else tuple(compute_prob_window(p, cov_mask))
    idx = quantize_turbo_index(p, win)
    blended = np.floor((1.0 - op) * ct_rgb.astype(np.float64) + op * TURBO_LUT[idx].astype(np.float64) + 0.5).astype(np.uint8)
    return np.where(cov_mask[..., None], blended, ct_rgb)


def _compose_overlay_rgb(
    ct_u8: Optional[np.ndarray],
    st_u8: Optional[np.ndarray],
    *,
    thresh: float = DEFAULT_THRESH,
    opacity: float = DEFAULT_OPACITY,
) -> np.ndarray:
    """Blend grayscale CT (H,W) uint8 with exact Submission Turbo Studio Ink (H,W) uint8 -> (H,W,3) uint8."""
    del thresh  # Submission Turbo uses exact per-sheet [q01, q995] windowing without a hard cutoff
    return compose_submission_turbo_rgb(ct_u8, st_u8, opacity=opacity)


def _compose_ink_heatmap_rgb(
    st_u8: Optional[np.ndarray],
    *,
    ct_u8: Optional[np.ndarray] = None,
    window: Optional[Tuple[float, float]] = None,
    thresh: float = 0.0,
) -> np.ndarray:
    """Render standalone Studio Ink Turbo heatmap using the exact per-sheet [q01, q995] window -> (H,W,3) uint8."""
    del thresh
    if st_u8 is None:
        return np.zeros((4, 4, 3), dtype=np.uint8)
    if ct_u8 is not None and ct_u8.shape == st_u8.shape:
        cov_mask = (ct_u8 > 0) | (st_u8 > 0)
    else:
        cov_mask = st_u8 > 0
    p = st_u8.astype(np.float64) / 255.0
    win = (float(window[0]), float(window[1])) if window is not None else tuple(compute_prob_window(p, cov_mask))
    idx = quantize_turbo_index(p, win)
    turbo_rgb = TURBO_LUT[idx]
    bg = np.zeros_like(turbo_rgb)
    return np.where(cov_mask[..., None], turbo_rgb, bg)


def _save_image_atomic(img: Image.Image, dst: Path, *, quality: int = 84) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    fmt = "WEBP" if dst.suffix.lower() == ".webp" else "JPEG"
    save_kw = {"quality": quality}
    if fmt == "WEBP":
        save_kw["method"] = 4
    else:
        save_kw["optimize"] = True
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")
    img.save(tmp, format=fmt, **save_kw)
    os.replace(tmp, dst)


def _src_mtime_ns(ct_path: Optional[Path], studio_path: Optional[Path]) -> int:
    return max(
        int(ct_path.stat().st_mtime_ns) if ct_path and ct_path.is_file() else 0,
        int(studio_path.stat().st_mtime_ns) if studio_path and studio_path.is_file() else 0,
    )


def render_sheet_thumbs(
    ct_path: Optional[Path],
    studio_path: Optional[Path],
    thumbs_dir: Path,
    fid: str,
    *,
    max_size: int = DEFAULT_MAX_SIZE,
    thresh: float = DEFAULT_THRESH,
    opacity: float = DEFAULT_OPACITY,
    force: bool = False,
    ver_mtime_ns: Optional[int] = None,
) -> Dict[str, Path]:
    """Generate/update `<fid>_{overlay,ct,ink}.{webp|jpg}` atomically under `thumbs_dir`."""
    del thresh
    ext = THUMB_EXT
    out_paths = {
        "overlay": thumbs_dir / f"{fid}_overlay.{ext}",
        "ct": thumbs_dir / f"{fid}_ct.{ext}",
        "ink": thumbs_dir / f"{fid}_ink.{ext}",
    }
    v_ns = ver_mtime_ns if ver_mtime_ns is not None else ensure_thumbs_version(thumbs_dir)
    min_mt_ns = max(_src_mtime_ns(ct_path, studio_path), v_ns)
    if not force and min_mt_ns > 0:
        if all(p.is_file() and int(p.stat().st_mtime_ns) >= min_mt_ns for p in out_paths.values()):
            return out_paths

    ct_img = Image.open(ct_path).convert("L") if ct_path and ct_path.is_file() else None
    st_img = Image.open(studio_path).convert("L") if studio_path and studio_path.is_file() else None
    ref = ct_img or st_img
    if ref is None:
        return {}

    ct_u8 = np.asarray(ct_img, dtype=np.uint8) if ct_img is not None else None
    st_u8 = np.asarray(st_img, dtype=np.uint8) if st_img is not None else None
    if ct_u8 is not None and st_u8 is not None and ct_u8.shape != st_u8.shape:
        st_u8 = np.asarray(
            Image.fromarray(st_u8).resize((ct_u8.shape[1], ct_u8.shape[0]), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )

    h0, w0 = (ct_u8 if ct_u8 is not None else st_u8).shape[:2]
    scale = min(1.0, float(max_size) / float(max(w0, h0, 1)))
    tw = max(1, int(round(w0 * scale)))
    th = max(1, int(round(h0 * scale)))

    # Compute exact per-sheet [q01, q995] window once on full-res data
    win: Optional[Tuple[float, float]] = None
    if st_u8 is not None:
        cov_mask = ((ct_u8 > 0) | (st_u8 > 0)) if ct_u8 is not None else (st_u8 > 0)
        p_full = st_u8.astype(np.float64) / 255.0
        w_list = compute_prob_window(p_full, cov_mask)
        win = (w_list[0], w_list[1])

    # Composite at full resolution then LANCZOS downsample to preserve exact 48% Turbo colors & thin strokes
    ov_full = compose_submission_turbo_rgb(ct_u8, st_u8, opacity=opacity, window=win)
    ov_img = Image.fromarray(ov_full)
    if (w0, h0) != (tw, th):
        ov_img = ov_img.resize((tw, th), Image.Resampling.LANCZOS)
    _save_image_atomic(ov_img, out_paths["overlay"], quality=86)

    if ct_u8 is not None:
        ct_out = Image.fromarray(ct_u8, mode="L").convert("RGB")
        if (w0, h0) != (tw, th):
            ct_out = ct_out.resize((tw, th), Image.Resampling.LANCZOS)
        _save_image_atomic(ct_out, out_paths["ct"], quality=84)
    else:
        _save_image_atomic(ov_img, out_paths["ct"], quality=84)

    ink_full = _compose_ink_heatmap_rgb(st_u8, ct_u8=ct_u8, window=win)
    ink_img = Image.fromarray(ink_full)
    if (w0, h0) != (tw, th):
        ink_img = ink_img.resize((tw, th), Image.Resampling.LANCZOS)
    _save_image_atomic(ink_img, out_paths["ink"], quality=86)
    return out_paths


def render_full_image_bytes(
    ct_path: Optional[Path],
    studio_path: Optional[Path],
    mode: str,
    *,
    thresh: float = DEFAULT_THRESH,
    opacity: float = DEFAULT_OPACITY,
) -> Optional[Tuple[bytes, str]]:
    """Render full-res PNG bytes for `mode` in (`ct`, `studio`, `ink`, `overlay`)."""
    del thresh
    if mode == "ct":
        if ct_path and ct_path.is_file():
            return ct_path.read_bytes(), "image/png"
        return None
    if mode == "studio":
        if studio_path and studio_path.is_file():
            return studio_path.read_bytes(), "image/png"
        return None
    if mode == "ink":
        if not studio_path or not studio_path.is_file():
            return None
        ct_u8 = np.asarray(Image.open(ct_path).convert("L"), dtype=np.uint8) if ct_path and ct_path.is_file() else None
        st_u8 = np.asarray(Image.open(studio_path).convert("L"), dtype=np.uint8)
        if ct_u8 is not None and ct_u8.shape != st_u8.shape:
            st_u8 = np.asarray(
                Image.fromarray(st_u8).resize((ct_u8.shape[1], ct_u8.shape[0]), Image.Resampling.BILINEAR),
                dtype=np.uint8,
            )
        rgb = _compose_ink_heatmap_rgb(st_u8, ct_u8=ct_u8)
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="PNG", compress_level=1)
        return buf.getvalue(), "image/png"
    if mode == "overlay":
        ct_u8 = np.asarray(Image.open(ct_path).convert("L"), dtype=np.uint8) if ct_path and ct_path.is_file() else None
        st_u8 = np.asarray(Image.open(studio_path).convert("L"), dtype=np.uint8) if studio_path and studio_path.is_file() else None
        if ct_u8 is None and st_u8 is None:
            return None
        if ct_u8 is not None and st_u8 is not None and ct_u8.shape != st_u8.shape:
            st_u8 = np.asarray(
                Image.fromarray(st_u8).resize((ct_u8.shape[1], ct_u8.shape[0]), Image.Resampling.BILINEAR),
                dtype=np.uint8,
            )
        rgb = compose_submission_turbo_rgb(ct_u8, st_u8, opacity=opacity)
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="PNG", compress_level=1)
        return buf.getvalue(), "image/png"
    return None


def _worker_bake_one(task):
    ct_str, st_str, thumbs_str, fid, max_size, thresh, opacity, force, ver_mt_ns = task
    ct_p = Path(ct_str) if ct_str else None
    st_p = Path(st_str) if st_str else None
    thumbs_dir = Path(thumbs_str)
    ext = THUMB_EXT
    targets = [thumbs_dir / f"{fid}_{m}.{ext}" for m in ("overlay", "ct", "ink")]
    min_mt_ns = max(_src_mtime_ns(ct_p, st_p), int(ver_mt_ns))
    if not force and min_mt_ns > 0 and all(t.is_file() and int(t.stat().st_mtime_ns) >= min_mt_ns for t in targets):
        return ("skipped", fid)
    res = render_sheet_thumbs(
        ct_p,
        st_p,
        thumbs_dir,
        fid,
        max_size=max_size,
        thresh=thresh,
        opacity=opacity,
        force=force,
        ver_mtime_ns=int(ver_mt_ns),
    )
    return ("baked" if res else "missing", fid)


def prebake_export_dir(
    export_dir: Path,
    *,
    workers: int = 8,
    max_size: int = DEFAULT_MAX_SIZE,
    thresh: float = DEFAULT_THRESH,
    opacity: float = DEFAULT_OPACITY,
    force: bool = False,
) -> Dict[str, object]:
    studio_dir = export_dir / "studio"
    idx_path = studio_dir / "studio_index.json"
    if not studio_dir.is_dir():
        return {"export_dir": str(export_dir), "status": "no_studio_dir", "baked": 0, "skipped": 0}

    # Discover sheets from studio_index.json plus any *_ct.png / *_studio.png present on disk
    fids_map: Dict[str, Tuple[Optional[Path], Optional[Path]]] = {}
    if idx_path.is_file():
        try:
            data = json.loads(idx_path.read_text(encoding="utf-8"))
            feuilles = data.get("feuilles", {})
            if isinstance(feuilles, dict):
                for fid, rec in feuilles.items():
                    ct_name = rec.get("ct_png") or f"{fid}_ct.png"
                    st_name = rec.get("studio_png") or f"{fid}_studio.png"
                    ct_p = studio_dir / ct_name
                    st_p = studio_dir / st_name
                    fids_map[fid] = (ct_p if ct_p.is_file() else None, st_p if st_p.is_file() else None)
        except Exception as e:
            print(f"[prebake] Warning reading {idx_path}: {e}", flush=True)

    # Also catch any sheets written to disk whose studio_index.json wasn't flushed yet
    for p in studio_dir.glob("*_studio.png"):
        fid = p.name[: -len("_studio.png")]
        if fid not in fids_map:
            ct_p = studio_dir / f"{fid}_ct.png"
            fids_map[fid] = (ct_p if ct_p.is_file() else None, p)

    thumbs_dir = studio_dir / "thumbs"
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    ver_mt_ns = ensure_thumbs_version(thumbs_dir)

    tasks = [
        (
            str(ct_p) if ct_p else "",
            str(st_p) if st_p else "",
            str(thumbs_dir),
            fid,
            int(max_size),
            float(thresh),
            float(opacity),
            bool(force),
            int(ver_mt_ns),
        )
        for fid, (ct_p, st_p) in sorted(fids_map.items())
        if ct_p is not None or st_p is not None
    ]

    t0 = time.perf_counter()
    baked = skipped = missing = 0
    if workers <= 1 or len(tasks) <= 4:
        for t in tasks:
            st, _ = _worker_bake_one(t)
            if st == "baked":
                baked += 1
            elif st == "skipped":
                skipped += 1
            else:
                missing += 1
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for st, _ in ex.map(_worker_bake_one, tasks, chunksize=4):
                if st == "baked":
                    baked += 1
                elif st == "skipped":
                    skipped += 1
                else:
                    missing += 1

    dt = time.perf_counter() - t0
    rep = {
        "export_dir": str(export_dir),
        "thumb_version": THUMB_VERSION,
        "n_total": len(tasks),
        "baked": baked,
        "skipped": skipped,
        "missing": missing,
        "ext": THUMB_EXT,
        "max_size": max_size,
        "elapsed_sec": round(dt, 2),
    }
    print(
        f"[prebake] {export_dir.parent.name}: total={len(tasks)} baked={baked} skipped={skipped} "
        f"({THUMB_VERSION}, {THUMB_EXT}, max={max_size}px) in {dt:.2f}s",
        flush=True,
    )
    return rep


def main() -> int:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--export-dir", type=Path, action="append", default=[], help="Specific <run>/export dir(s) to pre-bake")
    p.add_argument("--runs-dir", type=Path, default=None, help="Walk all */export/studio dirs under this runs dir")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max-size", type=int, default=DEFAULT_MAX_SIZE)
    p.add_argument("--thresh", type=float, default=DEFAULT_THRESH)
    p.add_argument("--opacity", type=float, default=DEFAULT_OPACITY)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    targets: List[Path] = []
    seen = set()
    for d in args.export_dir:
        r = d.resolve()
        if r not in seen:
            seen.add(r)
            targets.append(r)
    if args.runs_dir is not None and args.runs_dir.is_dir():
        for st_dir in sorted(args.runs_dir.glob("*/export/studio")):
            exp = st_dir.parent.resolve()
            if exp not in seen:
                seen.add(exp)
                targets.append(exp)

    if not targets:
        print("[prebake] No export dirs found.", file=sys.stderr)
        return 1

    reports = []
    for exp in targets:
        reports.append(
            prebake_export_dir(
                exp,
                workers=args.workers,
                max_size=args.max_size,
                thresh=args.thresh,
                opacity=args.opacity,
                force=args.force,
            )
        )
    print(json.dumps(reports, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
