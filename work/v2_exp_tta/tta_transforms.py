#!/usr/bin/env python3
"""Exact 3D Dihedral Symmetry Transforms for SurfaceModel TTA (H4).

All transforms preserve the scroll Z-axis (and optionally flip Z) and act cleanly on:
  - CT input:       `(B, Z, Y, X)`
  - Band prob:      `(B, Z, Y, X)`
  - Normal (XYZ):   `(B, 3, Z, Y, X)` with channels `(0, 1, 2) = (nx, ny, nz)`
  - 2-vx Embedding: `(B, D, Z2, Y2, X2)` (un-transformed BEFORE `compute_13dir_affinities`
                    so 13-dir affinities are computed in exact original coordinates!)

Presets:
  - `none`:     ["id"]
  - `mirror_x`: ["id", "flip_x"]
  - `mirror_xy`: ["id", "flip_x", "flip_y"]
  - `rot90_4`:  ["id", "rot90_xy", "flip_xy", "rot270_xy"]
  - `d4_xy`:    ["id", "flip_x", "flip_y", "flip_xy", "rot90_xy", "rot270_xy", "transpose_xy", "antitranspose_xy"]
"""
from __future__ import annotations

from typing import List, Tuple

import torch


TTA_PRESETS = {
    "none": ("id",),
    "mirror_x": ("id", "flip_x"),
    "mirror_xy": ("id", "flip_x", "flip_y"),
    "mirror_xyz": ("id", "flip_x", "flip_y", "flip_z"),
    "rot90_4": ("id", "rot90_xy", "flip_xy", "rot270_xy"),
    "mirror_rot90": ("id", "flip_x", "flip_y", "rot90_xy"),
}


def apply_tta_input(x: torch.Tensor, mode: str) -> torch.Tensor:
    """Apply forward spatial transform to `(B, Z, Y, X)` input."""
    if mode == "id":
        return x
    if mode == "flip_x":
        return x.flip(-1).contiguous()
    if mode == "flip_y":
        return x.flip(-2).contiguous()
    if mode == "flip_z":
        return x.flip(-3).contiguous()
    if mode == "flip_xy":
        return x.flip(-2, -1).contiguous()
    if mode == "rot90_xy":
        # torch.rot90(dims=(-2,-1), k=1): out[..., y', x'] = in[..., x', W-1-y']
        return torch.rot90(x, k=1, dims=(-2, -1)).contiguous()
    if mode == "rot270_xy":
        return torch.rot90(x, k=3, dims=(-2, -1)).contiguous()
    raise ValueError(f"Unknown TTA mode: {mode!r}")


def invert_tta_scalar(t: torch.Tensor, mode: str) -> torch.Tensor:
    """Apply inverse spatial transform to `(B, ..., Z, Y, X)` scalar/embedding tensor."""
    if mode == "id":
        return t
    if mode == "flip_x":
        return t.flip(-1)
    if mode == "flip_y":
        return t.flip(-2)
    if mode == "flip_z":
        return t.flip(-3)
    if mode == "flip_xy":
        return t.flip(-2, -1)
    if mode == "rot90_xy":
        return torch.rot90(t, k=-1, dims=(-2, -1))
    if mode == "rot270_xy":
        return torch.rot90(t, k=-3, dims=(-2, -1))
    raise ValueError(f"Unknown TTA mode: {mode!r}")


def invert_tta_normal_xyz(n: torch.Tensor, mode: str) -> torch.Tensor:
    """Apply inverse spatial + vector-component transform to `(B, 3, Z, Y, X)` XYZ normals."""
    if mode == "id":
        return n
    ns = invert_tta_scalar(n, mode)
    nx, ny, nz = ns[:, 0], ns[:, 1], ns[:, 2]
    if mode == "flip_x":
        return torch.stack((-nx, ny, nz), dim=1)
    if mode == "flip_y":
        return torch.stack((nx, -ny, nz), dim=1)
    if mode == "flip_z":
        return torch.stack((nx, ny, -nz), dim=1)
    if mode == "flip_xy":
        return torch.stack((-nx, -ny, nz), dim=1)
    if mode == "rot90_xy":
        # Forward: out(y', x') = in(y=x', x=W-1-y')
        # Chain rule: d/dy' = -d/dx, d/dx' = +d/dy => (nx', ny') = (ny, -nx)
        # Inverse: (nx, ny) = (-ny', nx')
        return torch.stack((-ny, nx, nz), dim=1)
    if mode == "rot270_xy":
        # Forward: out(y', x') = in(y=H-1-x', x=y')
        # Chain rule: d/dy' = +d/dx, d/dx' = -d/dy => (nx', ny') = (-ny, nx)
        # Inverse: (nx, ny) = (ny', -nx')
        return torch.stack((ny, -nx, nz), dim=1)
    raise ValueError(f"Unknown TTA mode: {mode!r}")


def resolve_tta_modes(tta: str) -> List[str]:
    if tta in TTA_PRESETS:
        return list(TTA_PRESETS[tta])
    modes = [m.strip() for m in tta.split(",") if m.strip()]
    for m in modes:
        if m not in ("id", "flip_x", "flip_y", "flip_z", "flip_xy", "rot90_xy", "rot270_xy"):
            raise ValueError(f"Unsupported TTA mode: {m!r}")
    return modes
