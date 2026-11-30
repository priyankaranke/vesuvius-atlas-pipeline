#!/usr/bin/env python3
"""Visual & quantitative diagnostics for Stage 1 `atlas-mini-h` Zarr outputs.

Saves 4-panel XY and XZ diagnostic PNGs (CT | CT + Band red overlay | Band | Normal RGB | Zoom x3)
and prints quantitative sanity stats (band distribution, normal unit-norm fidelity, seam checks).
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import numpy as np

from zarr_io import ZarrCTReader


def render_slice_panel(
    ct_2d: np.ndarray,
    band_u8: np.ndarray,
    normal_i8: np.ndarray,
    title: str,
    out_png: Path,
    *,
    zoom_size: int = 256,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    band = band_u8.astype(np.float32) / 255.0
    n_xyz = normal_i8.astype(np.float32) / 127.0  # (3, H, W) = (nx, ny, nz)

    # Normalize CT display contrast on foreground
    fg = ct_2d[ct_2d > 5]
    if fg.size > 100:
        lo, hi = np.percentile(fg, [2, 99])
    else:
        lo, hi = 0.0, 255.0
    ct_norm = np.clip((ct_2d.astype(np.float32) - lo) / max(hi - lo, 1.0), 0.0, 1.0)

    # Red band overlay (matching Qual's comparison_pherc0358.png style)
    overlay = np.stack([ct_norm, ct_norm, ct_norm], axis=-1)
    alpha = np.clip((band - 0.25) / 0.55, 0.0, 1.0) * 0.85
    overlay[..., 0] = overlay[..., 0] * (1.0 - alpha) + 1.0 * alpha
    overlay[..., 1] = overlay[..., 1] * (1.0 - alpha) + 0.12 * alpha
    overlay[..., 2] = overlay[..., 2] * (1.0 - alpha) + 0.12 * alpha

    # Normal RGB: |nx|->R, |ny|->G, |nz|->B masked by band >= 0.30
    norm_rgb = np.abs(np.moveaxis(n_xyz, 0, -1))
    norm_rgb = np.clip(norm_rgb, 0.0, 1.0) * (band[..., None] >= 0.30)

    # Pick zoom center near highest band density
    h, w = band.shape
    zs = min(zoom_size, h, w)
    if band.max() > 0:
        ys, xs = np.nonzero(band >= 0.5)
        cy = int(np.median(ys)) if ys.size else h // 2
        cx = int(np.median(xs)) if xs.size else w // 2
    else:
        cy, cx = h // 2, w // 2
    y0 = max(0, min(h - zs, cy - zs // 2))
    x0 = max(0, min(w - zs, cx - zs // 2))
    sl = (slice(y0, y0 + zs), slice(x0, x0 + zs))

    fig, axes = plt.subplots(2, 4, figsize=(20, 10), dpi=130)
    panels_top = [
        (ct_norm, "CT", "gray"),
        (overlay, "CT + atlas-mini-h band (red)", None),
        (band, "Band probability [0..1]", "inferno"),
        (norm_rgb, "Normal |nx,ny,nz| (R=X, G=Y, B=Z)", None),
    ]
    panels_bot = [
        (ct_norm[sl], f"Zoom CT [{y0}:{y0+zs}, {x0}:{x0+zs}]", "gray"),
        (overlay[sl], "Zoom CT + band", None),
        (band[sl], "Zoom Band", "inferno"),
        (norm_rgb[sl], "Zoom Normal RGB", None),
    ]
    for col, (img, ttl, cmap) in enumerate(panels_top):
        axes[0, col].imshow(img, cmap=cmap, interpolation="nearest")
        axes[0, col].set_title(ttl, fontsize=11)
        axes[0, col].axis("off")
    for col, (img, ttl, cmap) in enumerate(panels_bot):
        axes[1, col].imshow(img, cmap=cmap, interpolation="nearest")
        axes[1, col].set_title(ttl, fontsize=11)
        axes[1, col].axis("off")

    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--zarr", required=True, help="Stage 1 output Zarr directory")
    p.add_argument("--out-dir", required=True, help="Directory to write diagnostic PNGs & JSON stats")
    p.add_argument("--scan-url", default=None, help="Override CT URL/path (defaults to .zattrs scan_url)")
    p.add_argument("--z-local", type=int, default=None, help="Local Z index for XY slice (default: mid)")
    p.add_argument("--y-local", type=int, default=None, help="Local Y index for XZ slice (default: mid)")
    p.add_argument("--no-ct", action="store_true", help="Skip fetching raw CT (use zeros)")
    args = p.parse_args()

    import zarr

    g = zarr.open_group(args.zarr, mode="r")
    attrs = dict(g.attrs)
    band_arr = g["band"]
    norm_arr = g["normal"]
    mask_arr = g["ct_mask"]

    sz, sy, sx = band_arr.shape
    z0, y0, x0 = int(attrs["z0"]), int(attrs["y0"]), int(attrs["x0"])
    z_idx = args.z_local if args.z_local is not None else sz // 2
    y_idx = args.y_local if args.y_local is not None else sy // 2

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Read XY and XZ slices
    band_xy = np.asarray(band_arr[z_idx, :, :])
    norm_xy = np.asarray(norm_arr[:, z_idx, :, :])
    mask_xy = np.asarray(mask_arr[z_idx, :, :])

    band_xz = np.asarray(band_arr[:, y_idx, :])
    norm_xz = np.asarray(norm_arr[:, :, y_idx, :])

    scan_url = args.scan_url or attrs.get("scan_url") or attrs.get("ct_url")
    if not args.no_ct and scan_url:
        ct_reader = ZarrCTReader(scan_url, use_l4_mask=False)
        ct_xy = ct_reader.fetch_block(z0 + z_idx, z0 + z_idx + 1, y0, y0 + sy, x0, x0 + sx, workers=16)[0]
        ct_xz = ct_reader.fetch_block(z0, z0 + sz, y0 + y_idx, y0 + y_idx + 1, x0, x0 + sx, workers=16)[:, 0, :]
    else:
        ct_xy = np.zeros_like(band_xy)
        ct_xz = np.zeros_like(band_xz)

    # Quantitative checks on XY slice
    fg = mask_xy > 0
    on_band = band_xy >= 128
    n_f = norm_xy.astype(np.float32) / 127.0
    n_mag = np.linalg.norm(n_f, axis=0)

    print("=== Stage 1 Diagnostics ===")
    print(f"Store: {args.zarr} | shape={band_arr.shape} | origin=(z={z0}, y={y0}, x={x0})")
    print(f"normal_axis_order={attrs.get('normal_axis_order')} | stride={attrs.get('stride')} | border_crop={attrs.get('border_crop')}")
    print(f"XY slice z_local={z_idx} (z_global={z0+z_idx}):")
    print(f"  CT foreground frac: {fg.mean():.4f}")
    print(f"  band >= 0.5 frac (of fg): {on_band[fg].mean() if fg.any() else 0.0:.4f}")
    print(f"  band > 0 outside CT mask: {int(((band_xy > 0) & ~fg).sum())} (must be 0!)")
    if on_band.any():
        mags = n_mag[on_band]
        print(
            f"  ||normal|| on band>=0.5: min={mags.min():.3f} p05={np.percentile(mags, 5):.3f} "
            f"median={np.median(mags):.3f} max={mags.max():.3f}"
        )
        # On a vertical scroll cross-section (XY), papyrus sheets run roughly along Z,
        # so |nz| is typically smaller than sqrt(nx^2 + ny^2) — sanity-check channel alignment!
        mean_abs = np.abs(n_f[:, on_band]).mean(axis=1)
        print(f"  mean |nx|, |ny|, |nz| on band>=0.5: ({mean_abs[0]:.3f}, {mean_abs[1]:.3f}, {mean_abs[2]:.3f})")

    xy_png = out_dir / f"diag_xy_z{z0 + z_idx}.png"
    xz_png = out_dir / f"diag_xz_y{y0 + y_idx}.png"
    render_slice_panel(
        ct_xy, band_xy, norm_xy,
        f"{attrs.get('scroll', 'scroll')} XY slice z={z0+z_idx} (local {z_idx})",
        xy_png,
    )
    render_slice_panel(
        ct_xz, band_xz, norm_xz,
        f"{attrs.get('scroll', 'scroll')} XZ slice y={y0+y_idx} (local {y_idx})",
        xz_png,
    )
    print(f"Saved: {xy_png}")
    print(f"Saved: {xz_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
