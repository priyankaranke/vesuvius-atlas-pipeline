#!/usr/bin/env python3
"""Independent adversarial verification of Stage 1 (work/stage1_infer/)."""
import sys
from pathlib import Path
import numpy as np

STAGE1_DIR = Path("/Users/priyank/.gemini/antigravity/scratch/qual-reverse-eng/work/stage1_infer")
sys.path.insert(0, str(STAGE1_DIR))

from tiling import (
    RollingSlabAccumulator,
    dynamic_fetch_bounds,
    extract_principal_normal,
    make_1d_blend_weight,
)


def test_oblique_offdiagonal_eigenvector_fidelity():
    """Verify every off-diagonal slot (xy, xz, yz) and axis ordering (nx, ny, nz)."""
    rng = np.random.default_rng(2026)
    # Distinct nonzero components in all 3 axes, all sign combinations
    vecs = rng.normal(size=(1000, 3)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)

    # Blend 4 overlapping tiles with random signs and random weights + tiny noise
    s6 = np.zeros((6, len(vecs)), dtype=np.float32)
    for _ in range(4):
        w = rng.uniform(0.1, 1.0, size=len(vecs)).astype(np.float32)
        signs = rng.choice([-1.0, 1.0], size=len(vecs)).astype(np.float32)
        n = vecs.T * signs[None, :]
        s6[0] += w * n[0] * n[0]
        s6[1] += w * n[0] * n[1]
        s6[2] += w * n[0] * n[2]
        s6[3] += w * n[1] * n[1]
        s6[4] += w * n[1] * n[2]
        s6[5] += w * n[2] * n[2]

    rec = extract_principal_normal(s6)  # (3, N)
    assert np.isfinite(rec).all(), "NaN/Inf in extracted normals"
    mags = np.linalg.norm(rec, axis=0)
    assert np.allclose(mags, 1.0, atol=1e-5), f"Non-unit normals: min={mags.min()}, max={mags.max()}"
    cos = np.abs((rec.T * vecs).sum(axis=1))
    assert cos.min() > 0.99999, f"Axis/off-diagonal mismatch! min |cos|={cos.min()}"
    print(f"[PASS] oblique off-diagonal eigh fidelity: min |cos|={cos.min():.7f}")


def test_zero_tensor_no_nan():
    s6 = np.zeros((6, 16), dtype=np.float32)
    rec = extract_principal_normal(s6)
    assert np.isfinite(rec).all(), "NaN/Inf on zero structure tensor"
    print("[PASS] zero structure tensor produces finite output (no NaNs)")


def test_pherc0257_nonmultiple_boundaries_and_ring_buffer():
    """Verify PHerc0257 exact dimensions (18872, 8388, 8388) coverage & ring buffer safety."""
    vol_shape = (18872, 8388, 8388)
    for stride in (96, 80, 64):
        # Check demo_slab macro-tiles AND high-boundary macro-tile
        test_boxes = [
            (9600, 10240, 1280, 2560, 1664, 2944),
            (10240, 10880, 1280, 2560, 1664, 2944),
            (18232, 18872, 8000, 8388, 8000, 8388),  # high boundary (non-multiple of 128 & 96!)
            (0, 640, 0, 512, 0, 512),                # low boundary
        ]
        for box in test_boxes:
            z0, z1, y0, y1, x0, x1 = box
            fb, (zs, ys, xs) = dynamic_fetch_bounds(box, vol_shape, 128, stride, 4)
            # Every axis in core must be covered with strictly positive weight
            for lo, hi, vs, ts in (
                (z0, z1, vol_shape[0], zs),
                (y0, y1, vol_shape[1], ys),
                (x0, x1, vol_shape[2], xs),
            ):
                wsum = np.zeros(hi - lo, dtype=np.float64)
                for t in ts:
                    w = make_1d_blend_weight(128, stride, 4, touch_low=(t == 0), touch_high=(t + 128 >= vs))
                    glo, ghi = max(t, lo), min(t + 128, hi)
                    if glo < ghi:
                        wsum[glo - lo : ghi - lo] += w[glo - t : ghi - t]
                assert wsum.min() > 0.5, f"Uncovered voxel at box={box}, stride={stride}, min_w={wsum.min()}"
                # Fetch bounds must enclose every tile
                assert ts[0] >= 0 and ts[-1] + 128 <= vs

    # Simulate ring buffer flush cadence on a 640-Z slab at Z=12160..12800 (stride=96 and stride=80)
    for stride in (96, 80):
        box = (12160, 12800, 3200, 3264, 3200, 3264)
        _, (zs, ys, xs) = dynamic_fetch_bounds(box, vol_shape, 128, stride, 4)
        acc = RollingSlabAccumulator(box, vol_shape, tile_size=128, stride=stride, border_crop=4, chunk_z=128)
        flushed_z = []
        ct_const = np.full((128, 64, 64), 100, dtype=np.uint8)
        b_tile = np.full((128, 128, 128), 0.75, dtype=np.float32)
        n_tile = np.zeros((3, 128, 128, 128), dtype=np.float32)
        n_tile[0], n_tile[1], n_tile[2] = 0.26726124, -0.5345225, 0.80178374

        def _write(cz0, cz1, bu, ni, mu):
            flushed_z.append((cz0, cz1))
            assert np.all(bu == np.rint(0.75 * 255)), f"Band mismatch at {cz0}:{cz1}"
            rec = ni.astype(np.float32) / 127.0
            cos = np.abs(rec[0] * n_tile[0, 0, 0, 0] + rec[1] * n_tile[1, 0, 0, 0] + rec[2] * n_tile[2, 0, 0, 0])
            assert cos.min() > 0.998, f"Normal drift at {cz0}:{cz1}: min cos={cos.min()}"

        for i, tz in enumerate(zs):
            acc.flush_ready(tz, lambda a, b: ct_const[: b - a], _write)
            sign = 1.0 if (i % 2 == 0) else -1.0
            for ty in ys:
                for tx in xs:
                    acc.add_tile(tz, ty, tx, b_tile, sign * n_tile)
        acc.flush_ready(None, lambda a, b: ct_const[: b - a], _write)
        assert flushed_z == [(12160, 12288), (12288, 12416), (12416, 12544), (12544, 12672), (12672, 12800)], flushed_z
    print("[PASS] PHerc0257 exact boundaries & 640-Z ring-buffer flush cadence (stride 96 & 80)")


def test_skipped_air_neighbor_invariance():
    """Skipping an air-only neighbor tile must NOT attenuate band or distort normals in overlap."""
    vol_shape = (192, 192, 192)
    box = (0, 192, 0, 192, 0, 192)
    _, (zs, ys, xs) = dynamic_fetch_bounds(box, vol_shape, 128, 96, 4)
    acc = RollingSlabAccumulator(box, vol_shape, tile_size=128, stride=96, border_crop=4, chunk_z=64)
    ct = np.full(vol_shape, 100, dtype=np.uint8)
    b_tile = np.full((128, 128, 128), 0.6, dtype=np.float32)
    n_tile = np.zeros((3, 128, 128, 128), dtype=np.float32)
    n_tile[0], n_tile[1], n_tile[2] = 0.0, 0.6, 0.8

    out_b = np.zeros(vol_shape, dtype=np.uint8)
    out_n = np.zeros((3, *vol_shape), dtype=np.int8)

    def _w(a, b, bu, ni, mu):
        out_b[a:b] = bu
        out_n[:, a:b] = ni

    # Deliberately skip tx > 0 (simulating empty air on the right half)
    for tz in zs:
        acc.flush_ready(tz, lambda a, b: ct[a:b], _w)
        for ty in ys:
            for tx in xs:
                if tx > 0:
                    continue
                acc.add_tile(tz, ty, tx, b_tile, n_tile)
    acc.flush_ready(None, lambda a, b: ct[a:b], _w)

    # Inside the overlap ramp [100..124) of tx=0 (where tx=96 was skipped!), band must still be exact 0.6!
    ramp_band = out_b[:, :, 100:124]
    expected = int(np.rint(0.6 * 255))
    assert np.all(ramp_band == expected), f"Ramp attenuation bug! unique={np.unique(ramp_band)}"
    ramp_n = out_n[:, :, :, 100:124].astype(np.float32) / 127.0
    mags = np.linalg.norm(ramp_n, axis=0)
    assert mags.min() > 0.98, f"Normal magnitude dropped in partial-overlap ramp: {mags.min()}"
    print("[PASS] skipped air-tile overlap invariance (no band/normal attenuation)")


if __name__ == "__main__":
    test_oblique_offdiagonal_eigenvector_fidelity()
    test_zero_tensor_no_nan()
    test_pherc0257_nonmultiple_boundaries_and_ring_buffer()
    test_skipped_air_neighbor_invariance()
    print("ALL STAGE 1 ADVERSARIAL CHECKS PASSED.")
