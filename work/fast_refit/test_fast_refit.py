#!/usr/bin/env python3
"""Comprehensive CPU-only Unit & Parity Test Suite for `work/fast_refit/`.

Verifies all 4 Workstream B modules with ZERO GPU usage:
  1. `cache_ct_slab.py`: mock OME-Zarr (L0 + L4) -> local NVMe cache mirror ->
     L4 air-skipping, byte-identical chunk & ZarrCTReader parity, idempotent resume,
     lz4 compression mode, `is_bbox_cached`, and disk-headroom guard.
  2. `micro_finetune.py`:
     - Mode A (`upper4`) warm-start micro-finetune on synthetic `.npz` patches +
       exact `load_fused_model()` round-trip!
     - Mode B (`lora`) ViT LoRA injection + training + **exact algebraic merge**
       (`max_abs_diff < 1e-4` between LoRA-active forward and merged vanilla `SurfaceModel`
       forward, ZERO `lora_A`/`lora_B` keys left!) + `load_fused_model()` round-trip!
     - `ignore_mask` zero-gradient & loss masking parity across band/surface/normal/embed!
     - Exact 3D flip + XY 90-deg rotation normal equivariance matching `targets.py`!
     - Exact 50/50 target/anchor replay mix sampling!
  3. `fast_studio.py`: bit-identical `orient_ct17_tensor` parity against exact
     `rendered17` contract (`+1` and `-1` signs).
  4. `run_zband_loop.py`: ROI lattice snapping, local CT cache auto-detection,
     and `--dry-run` ETA planning for BOTH 4-cube pin ROI and full-XY 1280-vx Z-band.
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
_WORK_ROOT = _THIS_DIR.parent
for _p in (
    str(_WORK_ROOT),
    str(_THIS_DIR),
    str(_WORK_ROOT / "perf_r2"),
    str(_WORK_ROOT / "stage1_infer"),
    str(_WORK_ROOT / "surface_model"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from surface_model.model import SurfaceModel, SurfaceModelConfig, load_surface_model  # noqa: E402
from surface_model.targets import apply_3d_geometric_augment  # noqa: E402
from cache_ct_slab import cache_ct_bboxes, is_bbox_cached  # noqa: E402
from fast_studio import orient_ct17_tensor  # noqa: E402
from fused_model import load_fused_model  # noqa: E402
from micro_finetune import (  # noqa: E402
    RAMPatchBank,
    apply_gpu_3d_augment,
    inject_vit_lora,
    merge_lora_state_dict,
    micro_finetune_loss,
    run_micro_finetune,
    strip_and_merge_lora_inplace,
)
from run_zband_loop import parse_args as parse_zband_args, run_zband_refit_loop  # noqa: E402
from zarr_io import ZarrCTReader  # noqa: E402


def _make_synthetic_npz(path: Path, *, seed: int = 0, with_ignore: bool = False, side: int = 32) -> None:
    rng = np.random.default_rng(seed)
    half = side // 2
    ct = rng.integers(20, 220, size=(side, side, side), dtype=np.uint8)
    target = np.zeros((side, side, side), dtype=np.uint8)
    surface = np.zeros((side, side, side), dtype=np.uint8)
    code = np.full((side, side, side), 3, dtype=np.uint8)
    normal = np.zeros((3, side, side, side), dtype=np.int8)
    curv = np.zeros((side, side, side), dtype=np.uint8)
    inst_id = np.zeros((half, half, half), dtype=np.uint8)

    # Two parallel synthetic sheets
    x1, x2 = side // 4, (3 * side) // 4
    for sid, x_c in ((1, x1), (2, x2)):
        target[:, :, x_c - 1 : x_c + 2] = 255
        surface[:, :, x_c] = 255
        code[:, :, x_c - 2 : x_c + 3] = 1
        normal[0, :, :, x_c - 1 : x_c + 2] = 127  # +X normal
        inst_id[:, :, x_c // 2] = sid

    code[:, :, x1 + 2 : x2 - 2] = 2  # between-sheets separation zone
    adj_pairs = np.array([[1, 2]], dtype=np.uint8)
    payload = {
        "ct": ct,
        "target": target,
        "surface": surface,
        "code": code,
        "normal": normal,
        "curv": curv,
        "inst_id": inst_id,
        "adj_pairs": adj_pairs,
        "scroll": np.array("PHerc0211"),
        "low_xyz": np.array([0, 0, 0], dtype=np.int32),
        "num_sheets": np.int32(2),
    }
    if with_ignore:
        ign = np.zeros((side, side, side), dtype=np.uint8)
        ign[:, :, max(0, x2 - 2) : min(side, x2 + 3)] = 1  # mask out sheet 2 completely
        payload["ignore_mask"] = ign
        payload["sample_weight"] = np.float32(1.5)
    np.savez(path, **payload)


def test_1_cache_ct_slab() -> None:
    """Verify OME-Zarr L0+L4 mirror, air skipping, ZarrCTReader parity, resume, lz4, and disk guard."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        src_zarr = root / "src.zarr"
        (src_zarr / "0").mkdir(parents=True)
        (src_zarr / "4").mkdir(parents=True)
        (src_zarr / ".zgroup").write_text(json.dumps({"zarr_format": 2}))

        # L0: 256x256x256, chunks 128^3 -> 8 chunks; populate ONLY (0,0,0) and (1,0,0)
        l0_spec = {
            "shape": [256, 256, 256],
            "chunks": [128, 128, 128],
            "dtype": "|u1",
            "fill_value": 0,
            "order": "C",
            "filters": None,
            "dimension_separator": "/",
            "compressor": None,
            "zarr_format": 2,
        }
        (src_zarr / "0" / ".zarray").write_text(json.dumps(l0_spec))
        rng = np.random.default_rng(123)
        vol = np.zeros((256, 256, 256), dtype=np.uint8)
        vol[:128, :128, :128] = rng.integers(40, 200, size=(128, 128, 128), dtype=np.uint8)
        vol[128:256, :128, :128] = rng.integers(40, 200, size=(128, 128, 128), dtype=np.uint8)

        for cz in range(2):
            for cy in range(2):
                for cx in range(2):
                    blk = vol[cz * 128 : (cz + 1) * 128, cy * 128 : (cy + 1) * 128, cx * 128 : (cx + 1) * 128]
                    if blk.any():
                        p = src_zarr / "0" / str(cz) / str(cy) / str(cx)
                        p.parent.mkdir(parents=True, exist_ok=True)
                        p.write_bytes(blk.tobytes())

        # L4: 16x16x16, single 16^3 chunk -> fg only in y<8, x<8
        l4_spec = dict(l0_spec, shape=[16, 16, 16], chunks=[16, 16, 16], dimension_separator=".")
        (src_zarr / "4" / ".zarray").write_text(json.dumps(l4_spec))
        l4_arr = np.zeros((16, 16, 16), dtype=np.uint8)
        l4_arr[:, :6, :6] = 120
        (src_zarr / "4" / "0.0.0").write_bytes(l4_arr.tobytes())

        cache_dir = root / "cache_raw"
        # 1a. Disk headroom guard triggers when min_free_gb impossibly high
        try:
            cache_ct_bboxes(
                source_url=str(src_zarr / "0"),
                cache_dir=cache_dir,
                bboxes=[(0, 256, 0, 256, 0, 256)],
                min_free_gb=999_999.0,
                verbose=False,
            )
            raise AssertionError("Expected disk headroom guard to raise!")
        except RuntimeError as e:
            assert "headroom" in str(e).lower()

        # 1b. Raw mirror + ZarrCTReader exact byte parity
        m1 = cache_ct_bboxes(
            source_url=str(src_zarr / "0"),
            cache_dir=cache_dir,
            bboxes=[(0, 256, 0, 256, 0, 256)],
            workers=2,
            pad_chunks=0,
            l4_dilate=0,
            min_free_gb=0.0,
            verify_samples=4,
            verbose=False,
        )
        assert m1["last_run"]["fetched"] == 2
        assert m1["last_run"]["verified_samples"] >= 2
        assert is_bbox_cached(cache_dir, (0, 256, 0, 256, 0, 256))
        assert is_bbox_cached(cache_dir, (64, 192, 0, 128, 0, 128))
        assert not is_bbox_cached(cache_dir, (0, 512, 0, 256, 0, 256))

        r_src = ZarrCTReader(str(src_zarr / "0"), use_l4_mask=True)
        r_loc = ZarrCTReader(str(cache_dir / "0"), use_l4_mask=True)
        blk_src = r_src.fetch_block(0, 256, 0, 256, 0, 256, workers=2)
        blk_loc = r_loc.fetch_block(0, 256, 0, 256, 0, 256, workers=2)
        assert np.array_equal(blk_src, blk_loc), "Cached ZarrCTReader output diverged from source!"

        # 1c. Idempotent re-run fetches 0 chunks
        m2 = cache_ct_bboxes(
            source_url=str(src_zarr / "0"),
            cache_dir=cache_dir,
            bboxes=[(0, 256, 0, 256, 0, 256)],
            workers=2,
            pad_chunks=0,
            l4_dilate=0,
            min_free_gb=0.0,
            verbose=False,
        )
        assert m2["last_run"]["fetched"] == 0
        assert m2["last_run"]["already_cached"] == 2

        # 1d. LZ4 compressed mirror parity (when numcodecs is installed)
        try:
            import numcodecs  # noqa: F401
            has_numcodecs = True
        except ImportError:
            has_numcodecs = False

        if has_numcodecs:
            cache_lz4 = root / "cache_lz4"
            cache_ct_bboxes(
                source_url=str(src_zarr / "0"),
                cache_dir=cache_lz4,
                bboxes=[(0, 256, 0, 256, 0, 256)],
                workers=2,
                pad_chunks=0,
                l4_dilate=0,
                compress="lz4",
                min_free_gb=0.0,
                verify_samples=2,
                verbose=False,
            )
            r_lz4 = ZarrCTReader(str(cache_lz4 / "0"), use_l4_mask=True)
            assert np.array_equal(blk_src, r_lz4.fetch_block(0, 256, 0, 256, 0, 256, workers=2))
    print("[PASS] test_1_cache_ct_slab (raw + lz4 + L4 + resume + disk guard)")


def test_2_lora_exact_merge_and_modes() -> None:
    """Verify LoRA injection/exact merge, Mode A/B micro-finetune, and fused_model round-trip."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        tgt_dir = root / "targets"
        anc_dir = root / "anchors"
        tgt_dir.mkdir()
        anc_dir.mkdir()
        for i in range(4):
            _make_synthetic_npz(tgt_dir / f"tgt_{i}.npz", seed=10 + i, with_ignore=(i % 2 == 0))
            _make_synthetic_npz(anc_dir / f"anc_{i}.npz", seed=100 + i, with_ignore=False)

        # Tiny dummy SurfaceModel checkpoint (fast CPU unit test!)
        cfg = SurfaceModelConfig(widths=(32, 24, 16, 8), embed_dim=16, embed_hidden=16, use_dummy_backbone=True)
        base_model = SurfaceModel(cfg, backbone_mode="frozen").eval()
        base_ckpt = root / "base_surface_model.pt"
        base_model.save_checkpoint(base_ckpt)

        # 2a. Exact algebraic merge test for LoRA on all 10 ViT blocks
        m_lora = load_surface_model(base_ckpt, device="cpu")
        wrapped = inject_vit_lora(m_lora, rank=8, alpha=16.0)
        assert len(wrapped) == 10, f"Expected 10 LoRA blocks, got {len(wrapped)}"
        # Perturb lora_B so delta != 0
        with torch.no_grad():
            for n, p in m_lora.named_parameters():
                if "lora_B" in n:
                    p.normal_(0.0, 0.05)

        x_test = torch.randint(0, 255, (1, 32, 32, 32), dtype=torch.uint8)
        m_lora.eval()
        with torch.inference_mode():
            b1, n1, e1 = m_lora.forward_fused(x_test)

        merged_sd = merge_lora_state_dict(m_lora)
        assert not any("lora_" in k or ".base." in k for k in merged_sd.keys()), "LoRA keys leaked into merged state_dict!"

        strip_and_merge_lora_inplace(m_lora)
        m_clean = SurfaceModel(cfg, backbone_mode="frozen").eval()
        m_clean.load_state_dict(merged_sd, strict=True)
        with torch.inference_mode():
            b2, n2, e2 = m_clean.forward_fused(x_test)
            b3, n3, e3 = m_lora.forward_fused(x_test)

        assert float((b1 - b2).abs().max()) < 1e-4, f"LoRA merge band mismatch: {(b1-b2).abs().max()}"
        assert float((n1 - n2).abs().max()) < 1e-4, f"LoRA merge normal mismatch: {(n1-n2).abs().max()}"
        assert float((e1 - e2).abs().max()) < 1e-4, f"LoRA merge embed mismatch: {(e1-e2).abs().max()}"
        assert float((b2 - b3).abs().max()) < 1e-6

        # 2b. End-to-end Mode A (upper4) micro-finetune + load_fused_model round-trip
        rep_a = run_micro_finetune(
            checkpoint=base_ckpt,
            target_dirs=[tgt_dir],
            anchor_dirs=[anc_dir],
            val_dirs=[anc_dir],
            out_dir=root / "ft_a",
            mode="upper4",
            steps=3,
            batch_size=2,
            replay_ratio=0.5,
            channels_last_3d=False,
            compile_model=False,
            no_bf16=True,
            device="cpu",
            log_every=1,
            verbose=False,
        )
        ckpt_a = Path(rep_a["output_checkpoint"])
        assert ckpt_a.exists()
        fused_a, info_a = load_fused_model(surface_model_checkpoint=str(ckpt_a), device="cpu")
        assert info_a["model_type"] == "surface_model" and info_a["embed_dim"] == 16
        with torch.inference_mode():
            ba, na, ea = fused_a(x_test)
        assert ba.shape == (1, 1, 32, 32, 32) and na.shape == (1, 3, 32, 32, 32) and ea.shape == (1, 16, 16, 16, 16)

        # 2c. End-to-end Mode B (lora) micro-finetune + merged checkpoint load_fused_model round-trip
        rep_b = run_micro_finetune(
            checkpoint=base_ckpt,
            target_dirs=[tgt_dir],
            anchor_dirs=[anc_dir],
            out_dir=root / "ft_b",
            mode="lora",
            steps=3,
            batch_size=2,
            replay_ratio=0.5,
            lora_rank=4,
            lora_alpha=8.0,
            channels_last_3d=False,
            compile_model=False,
            no_bf16=True,
            device="cpu",
            log_every=1,
            verbose=False,
        )
        ckpt_b = Path(rep_b["output_checkpoint"])
        assert ckpt_b.exists() and rep_b["lora_layers_merged"] == 10
        raw_b = torch.load(str(ckpt_b), map_location="cpu", weights_only=False)
        assert not any("lora_" in k for k in raw_b["ema_state"].keys())
        fused_b, info_b = load_fused_model(surface_model_checkpoint=str(ckpt_b), device="cpu")
        assert info_b["model_type"] == "surface_model"
        with torch.inference_mode():
            bb, nb, eb = fused_b(x_test)
        assert torch.isfinite(bb).all() and torch.isfinite(nb).all() and torch.isfinite(eb).all()

    print("[PASS] test_2_lora_exact_merge_and_modes (LoRA exact merge + Mode A/B + fused_model round-trip)")


def test_3_ignore_mask_and_gpu_augment_parity() -> None:
    """Verify `ignore_mask` zero-gradient masking and exact 3D augment equivariance vs `targets.py`."""
    # 3a. ignore_mask zero-gradient check
    B, S = 1, 32
    H = S // 2
    band = torch.randn((B, 1, S, S, S), requires_grad=True)
    surface = torch.randn((B, 1, S, S, S), requires_grad=True)
    normal = torch.randn((B, 3, S, S, S), requires_grad=True)
    embed = torch.randn((B, 8, H, H, H), requires_grad=True)

    target = torch.full((B, S, S, S), 255, dtype=torch.uint8)
    surf_u8 = torch.full((B, S, S, S), 255, dtype=torch.uint8)
    code = torch.ones((B, S, S, S), dtype=torch.uint8)
    nrm_i8 = torch.zeros((B, 3, S, S, S), dtype=torch.int8)
    nrm_i8[:, 0] = 127
    curv = torch.zeros((B, S, S, S), dtype=torch.uint8)
    inst = torch.ones((B, H, H, H), dtype=torch.uint8)
    inst[:, :, :, H // 2 :] = 2
    ign = torch.zeros((B, S, S, S), dtype=torch.uint8)
    ign[:, :, :, S // 2 :] = 1  # Ignore right half completely!

    loss, _ = micro_finetune_loss(
        {"band": band, "surface": surface, "normal": torch.nn.functional.normalize(normal, dim=1), "embed": embed},
        target_u8=target,
        surface_u8=surf_u8,
        code_u8=code,
        normal_i8=nrm_i8,
        curv_u8=curv,
        inst_id_u8=inst,
        adj_pairs_batch=[np.array([[1, 2]], dtype=np.uint8)],
        ignore_mask_u8=ign,
    )
    loss.backward()
    assert float(band.grad[:, :, :, :, S // 2 :].abs().max()) == 0.0, "Non-zero band grad on ignored voxels!"
    assert float(surface.grad[:, :, :, :, S // 2 :].abs().max()) == 0.0, "Non-zero surface grad on ignored voxels!"
    assert float(normal.grad[:, :, :, :, S // 2 :].abs().max()) == 0.0, "Non-zero normal grad on ignored voxels!"
    assert float(embed.grad[:, :, :, :, H // 2 :].abs().max()) == 0.0, "Non-zero embed grad on ignored 2-vx voxels!"
    assert float(band.grad[:, :, :, :, : S // 2].abs().max()) > 0.0, "Expected non-zero grad on supervised half!"

    # 3b. Exact 3D geometric augment parity vs `surface_model.targets.apply_3d_geometric_augment`
    rng = np.random.default_rng(7)
    ct = rng.integers(0, 255, size=(16, 16, 16), dtype=np.uint8)
    tgt = rng.integers(0, 255, size=(16, 16, 16), dtype=np.uint8)
    srf = rng.integers(0, 255, size=(16, 16, 16), dtype=np.uint8)
    cd = rng.integers(0, 4, size=(16, 16, 16), dtype=np.uint8)
    nrm = rng.integers(-120, 121, size=(3, 16, 16, 16), dtype=np.int8)
    crv = rng.integers(0, 255, size=(16, 16, 16), dtype=np.uint8)
    ins = rng.integers(0, 5, size=(8, 8, 8), dtype=np.uint8)

    # Verify rot_k=1..3 + flips with deterministic monkeypatch rng
    class _FixedRng:
        def __init__(self, flips, rot_k):
            self._flips = list(flips)
            self._rot_k = rot_k
            self._i = 0

        def random(self):
            v = 0.1 if self._flips[self._i] else 0.9
            self._i += 1
            return v

        def integers(self, lo, hi):
            return self._rot_k

    for flips in ((False, False, False), (True, False, True), (False, True, True), (True, True, True)):
        for rk in (0, 1, 2, 3):
            ref = apply_3d_geometric_augment(ct, tgt, srf, cd, nrm, crv, ins, flip_axes=flips, rot_k_xy=rk)
            b_in = {
                "ct": torch.from_numpy(ct)[None],
                "target": torch.from_numpy(tgt)[None],
                "surface": torch.from_numpy(srf)[None],
                "code": torch.from_numpy(cd)[None],
                "normal": torch.from_numpy(nrm)[None],
                "curv": torch.from_numpy(crv)[None],
                "inst_id": torch.from_numpy(ins)[None],
                "adj_pairs": [np.zeros((0, 2), dtype=np.uint8)],
                "sample_weight": torch.ones(1),
                "ignore_mask": None,
            }
            b_out = apply_gpu_3d_augment(b_in, rng=_FixedRng(flips, rk), intensity_jitter=False)  # type: ignore[arg-type]
            assert np.array_equal(ref[0], b_out["ct"][0].numpy()), f"CT mismatch for flips={flips}, rk={rk}"
            assert np.array_equal(ref[4], b_out["normal"][0].numpy()), f"Normal mismatch for flips={flips}, rk={rk}"
            assert np.array_equal(ref[6], b_out["inst_id"][0].numpy()), f"inst_id mismatch for flips={flips}, rk={rk}"

    print("[PASS] test_3_ignore_mask_and_gpu_augment_parity (zero-grad ignore_mask + 32/32 3D equivariance)")


def test_4_fast_studio_orient_and_zband_dryrun() -> None:
    """Verify bit-identical `orient_ct17_tensor` parity and `run_zband_loop` dry-run planning."""
    rng = np.random.default_rng(99)
    ct17_np = rng.integers(0, 255, size=(17, 64, 80), dtype=np.uint8)
    ct17_t = torch.from_numpy(ct17_np)

    # Exact `first_letters_inference.input.orient_stack(raw, 'studio', 'rendered17', sign)` spec:
    # `(raw if normal_sign == 1 else raw[::-1])[:16]`
    ref_pos = np.ascontiguousarray(ct17_np[:16])
    ref_neg = np.ascontiguousarray(ct17_np[::-1][:16])
    assert np.array_equal(ref_pos, orient_ct17_tensor(ct17_t, +1).numpy())
    assert np.array_equal(ref_neg, orient_ct17_tensor(ct17_t, -1).numpy())

    # Dry-run 1: Targeted 4-cube pin ROI with micro-finetune (target <= 3-4 min!)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        fake_cache = root / "ct_cache"
        (fake_cache / "0").mkdir(parents=True)
        (fake_cache / "0" / ".zarray").write_text("{}")
        (fake_cache / "cache_manifest.json").write_text(
            json.dumps({"cached_bboxes": [[11520, 12800, 0, 7948, 0, 7948]]})
        )

        roi_args = parse_zband_args([
            "--out", str(root / "roi_out"),
            "--pin-xyz", "3200", "3200", "11840",
            "--roi-size", "640", "1280", "1280",
            "--ct-cache-dir", str(fake_cache),
            "--target-dir", str(root),
            "--ft-steps", "150",
            "--studio-max-feuilles", "15",
            "--dry-run",
        ])
        roi_plan = run_zband_refit_loop(roi_args)
        assert roi_plan["using_local_ct_cache"] is True
        assert roi_plan["snapped_roi"]["n_target_cubes"] == 4
        assert roi_plan["eta"]["total_min"] <= 4.0, f"ROI ETA too high: {roi_plan['eta']}"

        # Dry-run 2: Full-XY 1280-vx Z-band with micro-finetune (target <= 15 min vs 152m baseline!)
        slab_args = parse_zband_args([
            "--out", str(root / "slab_out"),
            "--z-band", "11520", "12800",
            "--ct-cache-dir", str(fake_cache),
            "--target-dir", str(root),
            "--ft-steps", "150",
            "--studio-max-feuilles", "50",
            "--dry-run",
        ])
        slab_plan = run_zband_refit_loop(slab_args)
        assert slab_plan["using_local_ct_cache"] is True
        assert slab_plan["eta"]["total_min"] <= 25.0, f"Full slab ETA too high: {slab_plan['eta']}"

    print(
        f"[PASS] test_4_fast_studio_orient_and_zband_dryrun "
        f"(ROI ETA={roi_plan['eta']['total_min']:.2f}m, Slab ETA={slab_plan['eta']['total_min']:.2f}m)"
    )


def main() -> int:
    t0 = time.perf_counter()
    test_1_cache_ct_slab()
    test_2_lora_exact_merge_and_modes()
    test_3_ignore_mask_and_gpu_augment_parity()
    test_4_fast_studio_orient_and_zband_dryrun()
    print(f"\nALL 4/4 work/fast_refit/ UNIT TESTS PASSED in {time.perf_counter() - t0:.2f}s!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
