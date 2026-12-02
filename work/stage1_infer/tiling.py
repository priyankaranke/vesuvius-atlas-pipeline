"""Exact partition-of-unity 3D tiling and sign-invariant structure-tensor normal blending.

Coordinate conventions (verified against Qualzz/atlas-mini-h/model.py & train.py):
- Spatial arrays are indexed (Z, Y, X): axis 0 = Z, axis 1 = Y, axis 2 = X.
- Surface normals have 3 channels (0, 1, 2) = (nx, ny, nz) in (X, Y, Z) order:
    normal[0] = nx (along X / axis 2)
    normal[1] = ny (along Y / axis 1)
    normal[2] = nz (along Z / axis 0)
- Normals are sign-invariant (n == -n), so overlapping tiles MUST be blended via
  the weighted symmetric 3x3 outer-product structure tensor S = sum(w * n n^T)
  and its leading eigenvector (largest eigenvalue).
"""
from __future__ import annotations

from typing import Callable, List, Sequence, Tuple

import numpy as np
import torch


def make_1d_blend_weight(
    tile_size: int = 128,
    stride: int = 96,
    border_crop: int = 4,
    *,
    touch_low: bool = False,
    touch_high: bool = False,
) -> np.ndarray:
    """Build a 1D raised-cosine blending weight of length `tile_size`.

    For interior tiles (`touch_low=False, touch_high=False`):
    - Strictly 0.0 on the outer `border_crop` voxels at each end to eliminate
      3D Conv/ViT border artifacts.
    - Smooth raised-cosine ramp over the `ramp = tile_size - stride - 2*border_crop`
      voxels of overlap, summing identically to 1.0 across adjacent stride-shifted tiles.
    - Flat 1.0 across the tile core.

    For tiles clamped at the global volume boundary (`touch_low` / `touch_high`),
    the touched edge is kept at 1.0 all the way to the volume boundary so no
    boundary voxel is left with zero weight.
    """
    if not (0 <= 2 * border_crop < tile_size - stride):
        raise ValueError(
            f"Need 0 <= 2*border_crop < tile_size - stride, got "
            f"tile_size={tile_size}, stride={stride}, border_crop={border_crop}"
        )
    ramp = tile_size - stride - 2 * border_crop
    w = np.ones(tile_size, dtype=np.float32)

    t = (np.arange(ramp, dtype=np.float32) + 0.5) / float(ramp)
    rise = 0.5 * (1.0 - np.cos(np.pi * t))

    if not touch_low:
        if border_crop > 0:
            w[:border_crop] = 0.0
        w[border_crop : border_crop + ramp] = rise

    if not touch_high:
        if border_crop > 0:
            w[tile_size - border_crop :] = 0.0
        w[tile_size - border_crop - ramp : tile_size - border_crop] = rise[::-1]

    return w


def make_3d_blend_weight(
    tile_size: int = 128,
    stride: int = 96,
    border_crop: int = 4,
    *,
    touch_flags: Tuple[bool, bool, bool, bool, bool, bool] = (
        False, False, False, False, False, False
    ),
) -> np.ndarray:
    """Separable 3D weight `(Z, Y, X)` for a tile with boundary touch flags `(z0, z1, y0, y1, x0, x1)`."""
    tz0, tz1, ty0, ty1, tx0, tx1 = touch_flags
    wz = make_1d_blend_weight(tile_size, stride, border_crop, touch_low=tz0, touch_high=tz1)
    wy = make_1d_blend_weight(tile_size, stride, border_crop, touch_low=ty0, touch_high=ty1)
    wx = make_1d_blend_weight(tile_size, stride, border_crop, touch_low=tx0, touch_high=tx1)
    return (wz[:, None, None] * wy[None, :, None] * wx[None, None, :]).astype(np.float32)


def global_tile_grid(vol_size: int, tile_size: int = 128, stride: int = 96) -> List[int]:
    """Deterministic global tile start coordinates covering `[0, vol_size)`."""
    if vol_size <= 0:
        raise ValueError(f"vol_size must be positive, got {vol_size}")
    if vol_size <= tile_size:
        return [0]
    starts = list(range(0, vol_size - tile_size + 1, stride))
    last = vol_size - tile_size
    if starts[-1] != last:
        starts.append(last)
    return starts


def intersecting_tile_origins(
    core_lo: int,
    core_hi: int,
    vol_size: int,
    tile_size: int = 128,
    stride: int = 96,
    border_crop: int = 4,
) -> List[int]:
    """Return every global-grid tile whose nonzero-weight support intersects `[core_lo, core_hi)`.

    Because two adjacent macro-tiles `[a, b)` and `[b, c)` select the exact same
    global tiles for every voxel near `b`, their accumulated predictions along
    the seam `b` are mathematically identical (zero macro-tile seam discontinuity).
    """
    if not (0 <= core_lo < core_hi <= vol_size):
        raise ValueError(f"Invalid core range [{core_lo}, {core_hi}) for vol_size={vol_size}")
    grid = global_tile_grid(vol_size, tile_size, stride)
    out: List[int] = []
    for t in grid:
        eff_lo = 0 if t == 0 else t + border_crop
        eff_hi = vol_size if (t + tile_size >= vol_size) else (t + tile_size - border_crop)
        if eff_hi > core_lo and eff_lo < core_hi:
            out.append(t)
    if not out:
        raise RuntimeError(
            f"No tiles intersect [{core_lo}, {core_hi}) for vol_size={vol_size}, "
            f"tile_size={tile_size}, stride={stride}, border_crop={border_crop}"
        )
    return out


def dynamic_fetch_bounds(
    core_bbox: Tuple[int, int, int, int, int, int],
    vol_shape: Tuple[int, int, int],
    tile_size: int = 128,
    stride: int = 96,
    border_crop: int = 4,
) -> Tuple[Tuple[int, int, int, int, int, int], Tuple[List[int], List[int], List[int]]]:
    """Compute exact global tile origins and minimal CT fetch bbox covering a macro-tile."""
    z0, z1, y0, y1, x0, x1 = core_bbox
    zs = intersecting_tile_origins(z0, z1, vol_shape[0], tile_size, stride, border_crop)
    ys = intersecting_tile_origins(y0, y1, vol_shape[1], tile_size, stride, border_crop)
    xs = intersecting_tile_origins(x0, x1, vol_shape[2], tile_size, stride, border_crop)
    fetch_bbox = (
        zs[0], min(vol_shape[0], zs[-1] + tile_size),
        ys[0], min(vol_shape[1], ys[-1] + tile_size),
        xs[0], min(vol_shape[2], xs[-1] + tile_size),
    )
    return fetch_bbox, (zs, ys, xs)


def extract_principal_normal_tensor(
    s6: torch.Tensor,
    *,
    chunk_voxels: int = 2_000_000,
) -> torch.Tensor:
    """Compute unit leading eigenvector of symmetric 3x3 structure tensors `s6` on `s6.device`.

    Uses a vectorized closed-form Cardano 3x3 symmetric eigensolver in float64
    (avoids CUDA 12.8 cuSOLVER `cusolverDnXsyevBatched_bufferSize` bugs on
    GH200 aarch64 and runs at >1B voxels/s on GPU).

    Args:
        s6: tensor of shape `(6, N)` with entries `[s_xx, s_xy, s_xz, s_yy, s_yz, s_zz]` in XYZ order.
        chunk_voxels: batch size to cap peak GPU/CPU memory.

    Returns:
        float32 tensor of shape `(3, N)` on `s6.device` containing unit normals `(nx, ny, nz)`,
        deterministically sign-canonicalized (`nz >= 0`, tie-breaking on `ny`, `nx`).
        Zero/isotropic/multiplicity-2 degenerate tensors return `(0, 0, 0)`.
    """
    if s6.ndim != 2 or s6.shape[0] != 6:
        raise ValueError(f"Expected s6 shape (6, N), got {tuple(s6.shape)}")
    n = s6.shape[1]
    dev = s6.device
    out = torch.zeros((3, n), dtype=torch.float32, device=dev)
    if n == 0:
        return out

    two_pi_over_3 = 2.0 * np.pi / 3.0
    for start in range(0, n, chunk_voxels):
        end = min(start + chunk_voxels, n)
        c = s6[:, start:end].to(dtype=torch.float64)
        a, d, e, b, f, g = c[0], c[1], c[2], c[3], c[4], c[5]

        # Shift by mean trace q = tr(A)/3 and scale by p = sqrt(||A - qI||_F^2 / 6)
        q = (a + b + g) / 3.0
        b00 = a - q
        b11 = b - q
        b22 = g - q
        p2 = (b00 * b00 + b11 * b11 + b22 * b22 + 2.0 * (d * d + e * e + f * f)) / 6.0
        p = torch.sqrt(torch.clamp(p2, min=0.0))
        non_iso = p > 1e-12
        inv_p = torch.where(non_iso, 1.0 / torch.clamp(p, min=1e-12), torch.zeros_like(p))

        # Scaled traceless matrix C = (A - qI) / p; det(C)/2 in [-1, 1]
        c00, c11, c22 = b00 * inv_p, b11 * inv_p, b22 * inv_p
        c01, c02, c12 = d * inv_p, e * inv_p, f * inv_p
        det_c = (
            c00 * (c11 * c22 - c12 * c12)
            - c01 * (c01 * c22 - c12 * c02)
            + c02 * (c01 * c12 - c11 * c02)
        )
        r = torch.clamp(0.5 * det_c, -1.0, 1.0)
        phi = torch.acos(r) / 3.0
        lam_max = q + 2.0 * p * torch.cos(phi)
        lam_mid = q + 2.0 * p * torch.cos(phi - two_pi_over_3)
        unique_max = non_iso & ((lam_max - lam_mid) > 1e-5 * p)

        # Rows of M = A - lam_max * I
        m00, m11, m22 = a - lam_max, b - lam_max, g - lam_max
        r0 = torch.stack((m00, d, e), dim=1)
        r1 = torch.stack((d, m11, f), dim=1)
        r2 = torch.stack((e, f, m22), dim=1)

        # Pairwise cross products (each orthogonal to rows of M -> nullspace = principal eigenvector)
        u0 = torch.linalg.cross(r0, r1, dim=1)
        u1 = torch.linalg.cross(r1, r2, dim=1)
        u2 = torch.linalg.cross(r2, r0, dim=1)

        n0 = (u0 * u0).sum(dim=1)
        n1 = (u1 * u1).sum(dim=1)
        n2 = (u2 * u2).sum(dim=1)

        # Pick max-norm cross product per voxel (handles axis-aligned & arbitrary orientations)
        use1 = n1 > n0
        best_u = torch.where(use1[:, None], u1, u0)
        best_n = torch.where(use1, n1, n0)
        use2 = n2 > best_n
        best_u = torch.where(use2[:, None], u2, best_u)
        best_n = torch.where(use2, n2, best_n)

        valid = unique_max & (best_n > 1e-24 * (p2 * p2 + 1e-24))
        inv_norm = torch.where(valid, torch.rsqrt(torch.clamp(best_n, min=1e-36)), torch.zeros_like(best_n))
        v = best_u * inv_norm[:, None]

        # Deterministic sign canonicalization (cosmetic only; normals are sign-invariant)
        eps = 1e-6
        flip = (
            (v[:, 2] < -eps)
            | ((v[:, 2].abs() <= eps) & (v[:, 1] < -eps))
            | ((v[:, 2].abs() <= eps) & (v[:, 1].abs() <= eps) & (v[:, 0] < 0.0))
        )
        v = torch.where(flip[:, None], -v, v)
        v = torch.where(valid[:, None], v, torch.zeros_like(v))
        out[:, start:end] = v.to(torch.float32).transpose(0, 1)

    return out


def extract_principal_normal(
    s6: np.ndarray,
    *,
    device: str | torch.device | None = None,
    chunk_voxels: int = 2_000_000,
) -> np.ndarray:
    """NumPy wrapper around `extract_principal_normal_tensor`."""
    if s6.ndim != 2 or s6.shape[0] != 6:
        raise ValueError(f"Expected s6 shape (6, N), got {s6.shape}")
    if s6.shape[1] == 0:
        return np.zeros((3, 0), dtype=np.float32)
    dev = torch.device(device) if device is not None else torch.device("cpu")
    t = torch.from_numpy(np.ascontiguousarray(s6, dtype=np.float32)).to(dev)
    return extract_principal_normal_tensor(t, chunk_voxels=chunk_voxels).cpu().numpy()


class RollingSlabAccumulator:
    """Bounded-memory (GPU or CPU) ring-buffer accumulator for seamless 3D tiled band + normal blending.

    Processes tiles in ascending `tz` order over a macro-tile core `(z0:z1, y0:y1, x0:x1)`.
    When `accum_device="cuda"`, tile outputs stay on GPU with ZERO per-tile GPU->CPU copy,
    Cardano normal extraction runs natively on GPU, and only compact `uint8`/`int8` finalized
    strips are transferred to host memory.

    Memory for `chunk_z=128, tile_size=128` (`z_buf=256`):
      - `Y=1280, X=1280`: 256 * 1280 * 1280 * 8 * 4 bytes = 13.4 GB (constant for any Z height!)
      - `Y=1920, X=1920`: 256 * 1920 * 1920 * 8 * 4 bytes = 30.2 GB
    """

    def __init__(
        self,
        core_bbox: Tuple[int, int, int, int, int, int],
        vol_shape: Tuple[int, int, int],
        *,
        tile_size: int = 128,
        stride: int = 96,
        border_crop: int = 4,
        chunk_z: int = 128,
        ct_threshold: int = 5,
        normal_min_band: int = 0,
        accum_device: str | torch.device | None = None,
        eigh_device: str | torch.device | None = None,
    ) -> None:
        self.z0, self.z1, self.y0, self.y1, self.x0, self.x1 = core_bbox
        self.vol_shape = tuple(int(v) for v in vol_shape)
        self.tile_size = int(tile_size)
        self.stride = int(stride)
        self.border_crop = int(border_crop)
        self.chunk_z = int(chunk_z)
        self.ct_threshold = int(ct_threshold)
        self.normal_min_band = int(normal_min_band)
        self.accum_device = torch.device(accum_device) if accum_device is not None else torch.device("cpu")
        self.eigh_device = (
            torch.device(eigh_device) if eigh_device is not None else self.accum_device
        )

        self.sy = self.y1 - self.y0
        self.sx = self.x1 - self.x0
        self.z_buf = self.chunk_z + self.tile_size  # mathematically guaranteed >= max live Z span

        # Ring-buffer accumulators indexed by (z_global % z_buf, y_local, x_local)
        self.band_sum = torch.zeros((self.z_buf, self.sy, self.sx), dtype=torch.float32, device=self.accum_device)
        self.w_sum = torch.zeros((self.z_buf, self.sy, self.sx), dtype=torch.float32, device=self.accum_device)
        self.s6 = torch.zeros((6, self.z_buf, self.sy, self.sx), dtype=torch.float32, device=self.accum_device)
        self.slot_z = np.full(self.z_buf, -1, dtype=np.int64)

        self.next_flush_z = self.z0
        self.last_tz = -1
        self._weight_cache: dict[Tuple[bool, bool, bool, bool, bool, bool], Tuple[torch.Tensor, int, int]] = {}
        self._weight_1d_cache: dict[Tuple[bool, bool], Tuple[torch.Tensor, int, int]] = {}
        self._use_triton_accum = False
        if self.accum_device.type == "cuda":
            try:
                from gpu_tile_postproc import _HAS_TRITON, triton_accumulate_s1_tile  # noqa: F401

                self._use_triton_accum = bool(_HAS_TRITON)
            except Exception:
                self._use_triton_accum = False

    def reset(self, core_bbox: Tuple[int, int, int, int, int, int]) -> None:
        """Reuse existing GPU/CPU ring-buffer tensors for a new macro-tile of identical `(sy, sx)`."""
        z0, z1, y0, y1, x0, x1 = core_bbox
        if (y1 - y0) != self.sy or (x1 - x0) != self.sx:
            raise ValueError(
                f"Cannot reset RollingSlabAccumulator from ({self.sy}, {self.sx}) "
                f"to ({y1 - y0}, {x1 - x0})"
            )
        dirty = np.flatnonzero(self.slot_z >= 0)
        if dirty.size > 0:
            if dirty.size == self.z_buf:
                self.band_sum.zero_()
                self.w_sum.zero_()
                self.s6.zero_()
            else:
                idx_t = torch.from_numpy(dirty).to(self.accum_device)
                self.band_sum.index_fill_(0, idx_t, 0.0)
                self.w_sum.index_fill_(0, idx_t, 0.0)
                self.s6.index_fill_(1, idx_t, 0.0)
            self.slot_z[:] = -1
        self.z0, self.z1, self.y0, self.y1, self.x0, self.x1 = z0, z1, y0, y1, x0, x1
        self.next_flush_z = self.z0
        self.last_tz = -1

    def _get_weight(self, tz: int, ty: int, tx: int) -> Tuple[torch.Tensor, int, int]:
        flags = (
            tz == 0,
            tz + self.tile_size >= self.vol_shape[0],
            ty == 0,
            ty + self.tile_size >= self.vol_shape[1],
            tx == 0,
            tx + self.tile_size >= self.vol_shape[2],
        )
        cached = self._weight_cache.get(flags)
        if cached is None:
            w_np = make_3d_blend_weight(
                self.tile_size, self.stride, self.border_crop, touch_flags=flags
            )
            nz_rows = np.flatnonzero(w_np.reshape(w_np.shape[0], -1).any(axis=1))
            r0, r1 = int(nz_rows[0]), int(nz_rows[-1]) + 1
            w_t = torch.from_numpy(w_np).to(device=self.accum_device, dtype=torch.float32)
            cached = (w_t, r0, r1)
            self._weight_cache[flags] = cached
        return cached

    def _get_1d_weight(self, touch_low: bool, touch_high: bool) -> Tuple[torch.Tensor, int, int]:
        key = (touch_low, touch_high)
        cached = self._weight_1d_cache.get(key)
        if cached is None:
            w_np = make_1d_blend_weight(
                self.tile_size, self.stride, self.border_crop, touch_low=touch_low, touch_high=touch_high
            )
            nz = np.flatnonzero(w_np > 0)
            r0, r1 = int(nz[0]), int(nz[-1]) + 1
            w_t = torch.from_numpy(w_np).to(device=self.accum_device, dtype=torch.float32).contiguous()
            cached = (w_t, r0, r1)
            self._weight_1d_cache[key] = cached
        return cached

    @torch.inference_mode()
    def add_tile(
        self,
        tz: int,
        ty: int,
        tx: int,
        band_prob: np.ndarray | torch.Tensor,
        normal_xyz: np.ndarray | torch.Tensor,
    ) -> None:
        """Accumulate one predicted tile (`band_prob`: (T,T,T), `normal_xyz`: (3,T,T,T) XYZ)."""
        if tz < self.last_tz:
            raise ValueError(f"Tiles must arrive in non-decreasing tz order ({tz} < {self.last_tz})")
        self.last_tz = tz

        # Fast Triton GPU fused scatter-add path (1 kernel launch instead of 10, zero 3D weight reads!)
        if (
            self._use_triton_accum
            and isinstance(band_prob, torch.Tensor)
            and isinstance(normal_xyz, torch.Tensor)
            and band_prob.device == self.accum_device
            and normal_xyz.device == self.accum_device
        ):
            wz_t, wz_lo, wz_hi = self._get_1d_weight(tz == 0, tz + self.tile_size >= self.vol_shape[0])
            wy_t, _, _ = self._get_1d_weight(ty == 0, ty + self.tile_size >= self.vol_shape[1])
            wx_t, _, _ = self._get_1d_weight(tx == 0, tx + self.tile_size >= self.vol_shape[2])

            gz0 = max(tz + wz_lo, self.z0)
            gz1 = min(tz + wz_hi, self.z1)
            gy0 = max(ty, self.y0)
            gy1 = min(ty + self.tile_size, self.y1)
            gx0 = max(tx, self.x0)
            gx1 = min(tx + self.tile_size, self.x1)
            if gz0 >= gz1 or gy0 >= gy1 or gx0 >= gx1:
                return

            z_indices = np.arange(gz0, gz1, dtype=np.int64)
            slots = z_indices % self.z_buf
            existing = self.slot_z[slots]
            bad = (existing != -1) & (existing != z_indices)
            if bad.any():
                raise RuntimeError(
                    f"Ring-buffer overwrite detected at global Z={z_indices[bad][0]} "
                    f"(held Z={existing[bad][0]}). Flush completed chunks earlier."
                )
            self.slot_z[slots] = z_indices

            from gpu_tile_postproc import triton_accumulate_s1_tile

            triton_accumulate_s1_tile(
                band_prob.float(),
                normal_xyz.float(),
                wz_t, wy_t, wx_t,
                self.w_sum, self.band_sum, self.s6,
                lz0=gz0 - tz, ly0=gy0 - ty, lx0=gx0 - tx,
                gz0=gz0, dy0=gy0 - self.y0, dx0=gx0 - self.x0,
                nz=gz1 - gz0, ny=gy1 - gy0, nx=gx1 - gx0,
            )
            return

        w_full, wz_lo, wz_hi = self._get_weight(tz, ty, tx)

        # Intersect active Z-support [tz+wz_lo, tz+wz_hi) and Y/X tile with macro-tile core
        gz0 = max(tz + wz_lo, self.z0)
        gz1 = min(tz + wz_hi, self.z1)
        gy0 = max(ty, self.y0)
        gy1 = min(ty + self.tile_size, self.y1)
        gx0 = max(tx, self.x0)
        gx1 = min(tx + self.tile_size, self.x1)
        if gz0 >= gz1 or gy0 >= gy1 or gx0 >= gx1:
            return

        lz0, lz1 = gz0 - tz, gz1 - tz
        ly0, ly1 = gy0 - ty, gy1 - ty
        lx0, lx1 = gx0 - tx, gx1 - tx

        w = w_full[lz0:lz1, ly0:ly1, lx0:lx1]
        if isinstance(band_prob, np.ndarray):
            b = torch.from_numpy(np.ascontiguousarray(band_prob[lz0:lz1, ly0:ly1, lx0:lx1])).to(
                device=self.accum_device, dtype=torch.float32
            )
        else:
            b = band_prob[lz0:lz1, ly0:ly1, lx0:lx1].to(device=self.accum_device, dtype=torch.float32)

        if isinstance(normal_xyz, np.ndarray):
            n_sub = torch.from_numpy(np.ascontiguousarray(normal_xyz[:, lz0:lz1, ly0:ly1, lx0:lx1])).to(
                device=self.accum_device, dtype=torch.float32
            )
        else:
            n_sub = normal_xyz[:, lz0:lz1, ly0:ly1, lx0:lx1].to(device=self.accum_device, dtype=torch.float32)

        nx, ny, nz = n_sub[0], n_sub[1], n_sub[2]
        dy0, dy1 = gy0 - self.y0, gy1 - self.y0
        dx0, dx1 = gx0 - self.x0, gx1 - self.x0

        # Verify ring-buffer slots belong to these exact global Z slices (zero collision guard)
        z_indices = np.arange(gz0, gz1, dtype=np.int64)
        slots = z_indices % self.z_buf
        existing = self.slot_z[slots]
        bad = (existing != -1) & (existing != z_indices)
        if bad.any():
            raise RuntimeError(
                f"Ring-buffer overwrite detected at global Z={z_indices[bad][0]} "
                f"(held Z={existing[bad][0]}). Flush completed chunks earlier."
            )
        self.slot_z[slots] = z_indices

        # Accumulate into contiguous slice(s) (at most 2 slices if wrapping around ring end)
        wb = w * b
        wnx = w * nx
        wny = w * ny
        wnz = w * nz

        s_start = int(slots[0])
        length = len(slots)
        first_len = min(length, self.z_buf - s_start)
        segs = [(slice(s_start, s_start + first_len), slice(0, first_len))]
        if first_len < length:
            segs.append((slice(0, length - first_len), slice(first_len, length)))

        for dst_s, src_s in segs:
            self.w_sum[dst_s, dy0:dy1, dx0:dx1].add_(w[src_s])
            self.band_sum[dst_s, dy0:dy1, dx0:dx1].add_(wb[src_s])
            self.s6[0, dst_s, dy0:dy1, dx0:dx1].addcmul_(wnx[src_s], nx[src_s])
            self.s6[1, dst_s, dy0:dy1, dx0:dx1].addcmul_(wnx[src_s], ny[src_s])
            self.s6[2, dst_s, dy0:dy1, dx0:dx1].addcmul_(wnx[src_s], nz[src_s])
            self.s6[3, dst_s, dy0:dy1, dx0:dx1].addcmul_(wny[src_s], ny[src_s])
            self.s6[4, dst_s, dy0:dy1, dx0:dx1].addcmul_(wny[src_s], nz[src_s])
            self.s6[5, dst_s, dy0:dy1, dx0:dx1].addcmul_(wnz[src_s], nz[src_s])

    @torch.inference_mode()
    def _finalize_strip(
        self,
        cz0: int,
        cz1: int,
        ct_strip: np.ndarray,
        gpu_strip_hook: Callable[[int, int, torch.Tensor | None, torch.Tensor | None], None] | None = None,
        *,
        skip_empty_d2h: bool = False,
        gpu_write_callback: Callable[[int, int, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None], None] | None = None,
    ) -> Tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        """Finalize `[cz0, cz1)` into `(band_u8, normal_i8, mask_u8)` and clear its ring slots."""
        z_indices = np.arange(cz0, cz1, dtype=np.int64)
        slots_np = z_indices % self.z_buf
        dz = cz1 - cz0

        # Gather strip slices (usually contiguous; handle ring wrap cleanly)
        s_start = int(slots_np[0])
        if s_start + dz <= self.z_buf:
            sl = slice(s_start, s_start + dz)
            w = self.w_sum[sl]
            bsum = self.band_sum[sl]
            s6_strip = self.s6[:, sl]
            clear_slices = [sl]
        else:
            slots_t = torch.from_numpy(slots_np).to(self.accum_device)
            w = self.w_sum.index_select(0, slots_t)
            bsum = self.band_sum.index_select(0, slots_t)
            s6_strip = self.s6.index_select(1, slots_t)
            first_len = self.z_buf - s_start
            clear_slices = [slice(s_start, self.z_buf), slice(0, dz - first_len)]

        # Fast empty-strip shortcut: if CT has no foreground > ct_threshold in this strip,
        # band, normal, and ct_mask are all mathematically 0 -> skip GPU alloc + D2H + Blosc!
        if skip_empty_d2h and not bool((ct_strip > self.ct_threshold).any()):
            for cs in clear_slices:
                self.w_sum[cs].zero_()
                self.band_sum[cs].zero_()
                self.s6[:, cs].zero_()
            self.slot_z[slots_np] = -1
            if gpu_strip_hook is not None:
                gpu_strip_hook(cz0, cz1, None, None)
            if gpu_write_callback is not None:
                gpu_write_callback(cz0, cz1, None, None, None)
            return None, None, None

        ct_contig = ct_strip if ct_strip.flags.c_contiguous else np.ascontiguousarray(ct_strip)
        ct_strip_t = torch.from_numpy(ct_contig).to(self.accum_device, non_blocking=True)
        mask_bool_t = ct_strip_t > self.ct_threshold
        valid_t = mask_bool_t & (w > 1e-8)

        band_u8_t = torch.zeros((dz, self.sy, self.sx), dtype=torch.uint8, device=self.accum_device)
        normal_i8_t = torch.zeros((3, dz, self.sy, self.sx), dtype=torch.int8, device=self.accum_device)

        if bool(valid_t.any().item()):
            prob = bsum[valid_t] / w[valid_t]
            band_u8_t[valid_t] = torch.round(prob * 255.0).clamp(0.0, 255.0).to(torch.uint8)

            norm_mask_t = (
                valid_t & (band_u8_t >= self.normal_min_band)
                if self.normal_min_band > 0
                else valid_t
            )
            if bool(norm_mask_t.any().item()):
                s6_valid = s6_strip[:, norm_mask_t]  # (6, N_norm)
                if s6_valid.device != self.eigh_device:
                    s6_valid = s6_valid.to(self.eigh_device)
                n_unit = extract_principal_normal_tensor(s6_valid)
                if n_unit.device != self.accum_device:
                    n_unit = n_unit.to(self.accum_device)
                n_q = torch.round(n_unit * 127.0).clamp(-127.0, 127.0).to(torch.int8)
                normal_i8_t[0][norm_mask_t] = n_q[0]
                normal_i8_t[1][norm_mask_t] = n_q[1]
                normal_i8_t[2][norm_mask_t] = n_q[2]

        # Clear ring-buffer slots for reuse
        for cs in clear_slices:
            self.w_sum[cs].zero_()
            self.band_sum[cs].zero_()
            self.s6[:, cs].zero_()
        self.slot_z[slots_np] = -1

        if gpu_strip_hook is not None:
            gpu_strip_hook(cz0, cz1, band_u8_t, ct_strip_t)

        mask_u8_t = mask_bool_t.to(torch.uint8)
        if gpu_write_callback is not None:
            gpu_write_callback(cz0, cz1, band_u8_t, normal_i8_t, mask_u8_t)
            return None, None, None

        return (
            band_u8_t.cpu().numpy(),
            normal_i8_t.cpu().numpy(),
            mask_u8_t.cpu().numpy(),
        )

    def flush_ready(
        self,
        next_tz: int | None,
        ct_core_provider: Callable[[int, int], np.ndarray],
        write_callback: Callable[[int, int, np.ndarray | None, np.ndarray | None, np.ndarray | None], None] | None,
        gpu_strip_hook: Callable[[int, int, torch.Tensor | None, torch.Tensor | None], None] | None = None,
        *,
        skip_empty_d2h: bool = False,
        gpu_write_callback: Callable[[int, int, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None], None] | None = None,
    ) -> int:
        """Flush all Z-strips that cannot receive weight from `next_tz` (or all if `next_tz is None`).

        Returns number of Z-slices flushed.
        """
        flushed = 0
        while self.next_flush_z < self.z1:
            cz0 = self.next_flush_z
            # Align to local Zarr chunk boundary (z0 + k * chunk_z) so Zarr writes are chunk-aligned
            next_boundary = self.z0 + (((cz0 - self.z0) // self.chunk_z) + 1) * self.chunk_z
            cz1 = min(self.z1, next_boundary)
            if next_tz is not None:
                eff_next_lo = 0 if next_tz == 0 else (next_tz + self.border_crop)
                if eff_next_lo < cz1:
                    break
            ct_strip = ct_core_provider(cz0, cz1)
            band_u8, normal_i8, mask_u8 = self._finalize_strip(
                cz0,
                cz1,
                ct_strip,
                gpu_strip_hook=gpu_strip_hook,
                skip_empty_d2h=skip_empty_d2h,
                gpu_write_callback=gpu_write_callback,
            )
            if gpu_write_callback is None and write_callback is not None:
                write_callback(cz0, cz1, band_u8, normal_i8, mask_u8)
            self.next_flush_z = cz1
            flushed += cz1 - cz0
        return flushed
