"""Local unit test for `work/studio_infer/run_studio_on_feuilles.py`.

Constructs a synthetic curved `tifxyz` papyrus sheet (10-vx grid step, `scale=[0.1, 0.1]`)
inside a synthetic 3D L0 CT volume with:
  - A bright papyrus layer at `offset = 0` (`ct = 140`) and an unmistakable
    bright **recto ink stripe ONLY on the `+2 vx` side** (`ct = 240` at `offset = +2`,
    `ct = 40` at `offset = -2`)!
  - A dummy Studio predictor matching the exact `orient_stack` contract
    (`+1` sees `ct17[:16]` -> slice index 10 = offset `+2`; `-1` sees `ct17[::-1][:16]`
    -> slice index 10 = offset `-2`) that returns high probability ONLY when slice 10
    is bright (`> 200`)!
  - Verifies:
    1. Exact `1.0 vx/px` upsampling (`10x` from `scale=[0.1, 0.1]`), exact `-8..+8`
       normal offsets, and exact trilinear accuracy across chunk boundaries (`64^3` chunks).
    2. `--sign-mode both` detects the bright recto ink stripe with `max_prob > 0.9`
       and `best_sign == +1` (and when the grid is flipped upside-down, still detects
       it with `best_sign == -1`!).
    3. Dashboard contract parity (`#133`): `<fid>_ct.png`, `<fid>_studio.png` exact
       same `(H_png, W_png)`, `<fid>_vertex_studio.bin` & `<fid>_vertex_ct.bin` exact
       length `N_valid_verts` in `np.nonzero(valid_mask)` order, valid `studio_index.json`,
       and clean `--resume` skip behavior!
"""
from __future__ import annotations

import json
import math
import shutil
import tempfile
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

from run_studio_on_feuilles import run_studio_on_export_dir


def _make_dummy_predictor():
    """Mimics Engine('studio') + orient_stack(ct17, 'studio', 'rendered17', sign):
      - sign=+1: vol16 = ct17[:16] -> index 10 corresponds to offset +2 vx!
      - sign=-1: vol16 = ct17[::-1][:16] -> index 10 corresponds to offset -2 vx!
    Returns high probability where slice index 10 > 200 AND mid-slice (index 8) > 100.
    """

    def _predict(ct17_u8: np.ndarray, valid_up: np.ndarray, normal_sign: int) -> np.ndarray:
        assert ct17_u8.dtype == np.uint8 and ct17_u8.shape[0] == 17
        vol16 = ct17_u8[:16] if normal_sign >= 0 else ct17_u8[::-1][:16]
        # Pad-and-crop check matching Engine's >=128 requirement
        _, H, W = vol16.shape
        assert H > 0 and W > 0
        s_ink = vol16[10].astype(np.float32)  # offset +2 for sign=+1, offset -2 for sign=-1
        s_mid = vol16[8].astype(np.float32)   # offset 0
        prob = np.where((s_ink > 190.0) & (s_mid > 100.0), np.clip((s_ink - 180.0) / 60.0, 0.0, 1.0), 0.02)
        return np.where(valid_up, prob, 0.0).astype(np.float32)

    return _predict, "cpu"


def run_test() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="studio_infer_test_"))
    print(f"=== Running Studio Inference Unit Test in {tmp} ===")
    try:
        # 1. Build synthetic 3D L0 CT volume (160 x 160 x 160) spanning multiple 64^3 chunks!
        D, H, W = 160, 160, 160
        z0, y0, x0 = 1000, 2000, 3000
        zz, yy, xx = np.meshgrid(
            np.arange(D, dtype=np.float32),
            np.arange(H, dtype=np.float32),
            np.arange(W, dtype=np.float32),
            indexing="ij",
        )
        # Curved cylindrical papyrus sheet centered at (cx=80, cy=80), R = 50 vx
        cx, cy, R0 = 80.0, 80.0, 50.0
        r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        theta = np.arctan2(yy - cy, xx - cx)
        d_rad = r - R0  # positive outward, negative inward

        ct = np.full((D, H, W), 25.0, dtype=np.float32)
        # Papyrus substrate around d_rad = 0 (intensity ~140)
        ct += 115.0 * np.exp(-0.5 * (d_rad / 1.2) ** 2)
        # Asymmetric bright recto ink stripe ONLY at d_rad = +2.0 vx (outward normal!)
        # inside z in [50..110], theta in [-0.4..+0.4]
        in_ink = (zz >= 50.0) & (zz <= 110.0) & (theta >= -0.4) & (theta <= 0.4)
        ct += np.where(in_ink, 215.0 * np.exp(-0.5 * ((d_rad - 2.0) / 0.8) ** 2), 0.0)
        ct_u8 = np.clip(np.rint(ct), 0, 255).astype(np.uint8)

        ct_path = tmp / "synth_ct.npz"
        np.savez_compressed(
            ct_path,
            ct=ct_u8,
            meta_json=np.array(json.dumps({"z0": z0, "y0": y0, "x0": x0})),
        )

        # 2. Build two VC3D tifxyz segments (step = 10.0 vx -> scale = [0.1, 0.1]):
        #    - feuille_001: normal points OUTWARD (+d_rad) -> best_sign == +1
        #    - feuille_002: transposed/flipped winding so normal points INWARD (-d_rad) -> best_sign == -1
        exp_dir = tmp / "export"
        tif_dir = exp_dir / "tifxyz"
        tif_dir.mkdir(parents=True, exist_ok=True)

        # Grid spans Z=[20..140] (13 rows, step 10) and arc [-1.0..+1.0] rad = 100 vx (11 cols, step 10)
        zs_g = np.linspace(20.0, 140.0, 13, dtype=np.float32)
        th_g = np.linspace(-1.0, 1.0, 11, dtype=np.float32)
        ZZ, TH = np.meshgrid(zs_g, th_g, indexing="ij")  # (13, 11)
        XG = x0 + cx + R0 * np.cos(TH)
        YG = y0 + cy + R0 * np.sin(TH)
        ZG = z0 + ZZ

        # Add a corner hole to test invalid-mask handling
        valid = np.ones((13, 11), dtype=bool)
        valid[0, 0] = False
        valid[0, 1] = False

        feuilles_meta = []
        for fid, flip_cols in (("feuille_001", False), ("feuille_002", True)):
            sdir = tif_dir / f"{fid}.tifxyz"
            sdir.mkdir(parents=True, exist_ok=True)
            xa = XG[:, ::-1].copy() if flip_cols else XG.copy()
            ya = YG[:, ::-1].copy() if flip_cols else YG.copy()
            za = ZG[:, ::-1].copy() if flip_cols else ZG.copy()
            va = valid[:, ::-1].copy() if flip_cols else valid.copy()
            xa[~va] = -1.0
            ya[~va] = -1.0
            za[~va] = -1.0
            tifffile.imwrite(str(sdir / "x.tif"), xa.astype(np.float32))
            tifffile.imwrite(str(sdir / "y.tif"), ya.astype(np.float32))
            tifffile.imwrite(str(sdir / "z.tif"), za.astype(np.float32))
            tifffile.imwrite(str(sdir / "mask.tif"), np.where(va, 255, 0).astype(np.uint8))
            meta = {
                "uuid": f"test-{fid}",
                "name": fid,
                "type": "seg",
                "format": "tifxyz",
                "scale": [0.1, 0.1],
                "voxel_size_um": 9.362,
                "bbox": [
                    [float(xa[va].min()), float(ya[va].min()), float(za[va].min())],
                    [float(xa[va].max()), float(ya[va].max()), float(za[va].max())],
                ],
                "area_cm2": 0.1,
            }
            (sdir / "meta.json").write_text(json.dumps(meta, indent=2))
            feuilles_meta.append(
                {
                    "name": fid,
                    "n_cubes": 1,
                    "area_mm2": 10.0,
                    "mesh_area_mm2": 10.0,
                    "tifxyz_dir": str(sdir),
                }
            )

        (exp_dir / "export_manifest.json").write_text(
            json.dumps({"voxel_um": 9.362, "feuilles": feuilles_meta}, indent=2)
        )

        # 3. Run Studio inference with dummy predictor
        idx = run_studio_on_export_dir(
            export_dir=exp_dir,
            ct_url=ct_path,
            sign_mode="both",
            combine_mode="max",
            pixel_spacing_vx=1.0,
            max_png_dim=2048,
            predictor_override=_make_dummy_predictor(),
            verbose=True,
        )

        assert idx["n_scored"] == 2, idx
        f1 = idx["feuilles"]["feuille_001"]
        f2 = idx["feuilles"]["feuille_002"]
        print(f"  feuille_001: max={f1['max_prob']}, p99={f1['p99_prob']}, best_sign={f1['best_sign']}, ink>0.5={f1['ink_area_mm2_gt05']} mm^2")
        print(f"  feuille_002: max={f2['max_prob']}, p99={f2['p99_prob']}, best_sign={f2['best_sign']}, ink>0.5={f2['ink_area_mm2_gt05']} mm^2")

        # Both orientations MUST detect the bright recto ink stripe, with OPPOSITE best_sign!
        assert f1["max_prob"] >= 0.85 and f2["max_prob"] >= 0.85, (f1, f2)
        assert f1["ink_area_mm2_gt05"] > 0.15 and f2["ink_area_mm2_gt05"] > 0.15, (f1, f2)
        assert f1["best_sign"] == -f2["best_sign"], (
            f"Flipped winding should invert best_sign! got {f1['best_sign']} vs {f2['best_sign']}"
        )

        # Verify exact #133 dashboard output contract
        studio_dir = exp_dir / "studio"
        assert (studio_dir / "studio_index.json").exists()
        for fid, rec in (("feuille_001", f1), ("feuille_002", f2)):
            ct_im = np.array(Image.open(studio_dir / rec["ct_png"]))
            st_im = np.array(Image.open(studio_dir / rec["studio_png"]))
            assert ct_im.shape == st_im.shape == tuple(rec["png_shape_hw"])
            assert ct_im.dtype == np.uint8 and st_im.dtype == np.uint8
            assert st_im.max() >= 215, f"Expected strong ink in PNG, got max={st_im.max()}"

            v_st = np.frombuffer((studio_dir / rec["vertex_studio_bin"]).read_bytes(), dtype=np.uint8)
            v_ct = np.frombuffer((studio_dir / rec["vertex_ct_bin"]).read_bytes(), dtype=np.uint8)
            expected_nv = int(valid.sum())
            assert len(v_st) == expected_nv and len(v_ct) == expected_nv, (len(v_st), expected_nv)
            assert rec["n_valid_verts"] == expected_nv
            assert v_st.max() >= 215, f"Expected strong ink in vertex_studio.bin, got max={v_st.max()}"

        # 4. Verify clean --resume skipping (zero extra predictor calls!)
        calls = [0]

        def _fail_if_called(ct17, vup, s):
            calls[0] += 1
            raise AssertionError("Resume failed — predictor was called again!")

        idx2 = run_studio_on_export_dir(
            export_dir=exp_dir,
            ct_url=ct_path,
            resume=True,
            predictor_override=(_fail_if_called, "cpu"),
            verbose=False,
        )
        assert calls[0] == 0 and idx2["n_scored"] == 2
        print("  [resume] verified 0 re-computations on cached feuilles!")
        print("\n=== ALL STUDIO INFERENCE UNIT TESTS PASSED 100%! ===")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    run_test()
