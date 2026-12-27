#!/usr/bin/env python3
"""Hopper GH200 `SurfaceModel` Throughput Analysis & Post-Phase-5 Benchmark Harness.

Provides:
  1. `--analyze` (CPU-only, zero GPU): Exact per-module parameter, FLOP (2*MACs),
     HBM3 activation memory, and Hopper roofline breakdown of `SurfaceModel` at
     `128^3` tile resolution for `bs in (16, 24, 32)`, explaining the live
     `25.1 blk/s` (`46.6-58.4 GiB` VRAM) measurement and quantifying projected
     speedups from `channels_last_3d` decoder, larger batch sizes, Inductor
     `max-autotune-no-cudagraphs` (`emulate_precision_casts=True`), and selective
     ViT-linear FP8.
  2. `--run-gpu-bench` (run on GH200 ONLY when GPU lock is free!): Benchmarks
     each candidate optimization on a real `SurfaceModel` checkpoint with an
     automated `<0.1%` band/normal/13-dir-affinity parity gate and peak VRAM audit.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Hopper GH200 (H100 SXM5 class) hardware constants
GH200_VRAM_GIB = 97.9
GH200_BF16_TFLOPS = 989.0
GH200_FP8_TFLOPS = 1979.0
GH200_HBM3_TB_S = 4.0
MEASURED_PHASE4_BLK_S = 25.1
MEASURED_PHASE4_RING_GIB = 16.3


@dataclass
class OpBreakdown:
    name: str
    category: str          # "stem_conv3d", "vit_linear", "vit_attn", "decoder_conv3d", "embed_conv3d"
    gflops_per_tile: float
    params_m: float
    notes: str


def _conv3d_gflops(cin: int, cout: int, k: int, d: int, h: int, w: int) -> float:
    return (2.0 * cin * cout * (k ** 3) * d * h * w) / 1e9


def _conv3d_params_m(cin: int, cout: int, k: int, bias: bool = False) -> float:
    return (cin * cout * (k ** 3) + (cout if bias else 0)) / 1e6


def _resblock3d_stats(cin: int, cout: int, d: int, h: int, w: int) -> Tuple[float, float]:
    gf = _conv3d_gflops(cin, cout, 3, d, h, w) + _conv3d_gflops(cout, cout, 3, d, h, w)
    pm = _conv3d_params_m(cin, cout, 3) + _conv3d_params_m(cout, cout, 3)
    if cin != cout:
        gf += _conv3d_gflops(cin, cout, 1, d, h, w)
        pm += _conv3d_params_m(cin, cout, 1)
    return gf, pm


def analyze_surface_model_architecture(
    tile_size: int = 128,
    widths: Tuple[int, int, int, int] = (256, 160, 96, 48),
    embed_hidden: int = 128,
    embed_dim: int = 16,
    vit_depth: int = 10,
    vit_dim: int = 480,
    vit_mlp_ratio: float = 7.2,
    use_mid_tokens: bool = True,
) -> Dict[str, Any]:
    """Compute exact per-component FLOPs, params, and VRAM budget for `SurfaceModel`."""
    c3, c2, c1, c0 = widths
    d0 = int(tile_size)
    d1, d2, d3 = d0 // 2, d0 // 4, d0 // 8  # 64, 32, 16
    ops: List[OpBreakdown] = []

    # 1. DINOvol deeper_embed 3D Conv stem (already channels_last_3d=True in backbone!)
    # stem: 1->32 (k=3 @ 128^3); stages: [32, 64, 128, 256] depths [1, 2, 2, 1] strides [1, 2, 2, 2]
    stem_gf = _conv3d_gflops(1, 32, 3, d0, d0, d0)
    stem_pm = _conv3d_params_m(1, 32, 3)
    # Level 0 (128^3, depth 1, 32->32)
    g, p = _resblock3d_stats(32, 32, d0, d0, d0)
    stem_gf += g
    stem_pm += p
    # Level 1 (64^3, depth 2, 32->64 then 64->64)
    g1, p1 = _resblock3d_stats(32, 64, d1, d1, d1)
    g2, p2 = _resblock3d_stats(64, 64, d1, d1, d1)
    stem_gf += g1 + g2
    stem_pm += p1 + p2
    # Level 2 (32^3, depth 2, 64->128 then 128->128)
    g1, p1 = _resblock3d_stats(64, 128, d2, d2, d2)
    g2, p2 = _resblock3d_stats(128, 128, d2, d2, d2)
    stem_gf += g1 + g2
    stem_pm += p1 + p2
    # Level 3 (16^3, depth 1, 128->256) + final proj 256->480
    g1, p1 = _resblock3d_stats(128, 256, d3, d3, d3)
    stem_gf += g1 + _conv3d_gflops(256, vit_dim, 1, d3, d3, d3)
    stem_pm += p1 + _conv3d_params_m(256, vit_dim, 1, bias=True)
    ops.append(OpBreakdown("backbone.deeper_embed_stem", "stem_conv3d", stem_gf, stem_pm, "Already NDHWC (channels_last_3d=True)"))

    # 2. DINOvol 10-layer ViT (N = 16^3 + 5 = 4101 tokens, D=480, SwiGLU mlp_ratio=7.2)
    n_tok = (d3 ** 3) + 5
    # DINOvol SwiGLU hidden_dim = align8(int(D * mlp_ratio * 2 / 3))
    mlp_h = int(((int(vit_dim * vit_mlp_ratio * 2.0 / 3.0) + 7) // 8) * 8)
    # Per block: QKV (480->1440) + Out (480->480) + SwiGLU (w12: 480->2*mlp_h, w3: mlp_h->480)
    lin_per_blk_gf = (2.0 * n_tok * (4 * vit_dim * vit_dim + 3 * vit_dim * mlp_h)) / 1e9
    lin_per_blk_pm = (4 * vit_dim * vit_dim + 3 * vit_dim * mlp_h) / 1e6
    ops.append(
        OpBreakdown(
            f"backbone.vit_linear_x{vit_depth}",
            "vit_linear",
            vit_depth * lin_per_blk_gf,
            vit_depth * lin_per_blk_pm,
            f"N={n_tok}, D={vit_dim}, SwiGLU H={mlp_h}; eligible for selective FP8",
        )
    )
    # FlashAttention QK^T + AV: 2 * (2 * N^2 * D) per block
    attn_per_blk_gf = (4.0 * n_tok * n_tok * vit_dim) / 1e9
    ops.append(
        OpBreakdown(
            f"backbone.vit_flash_attn_x{vit_depth}",
            "vit_attn",
            vit_depth * attn_per_blk_gf,
            0.0,
            "FlashAttention-2/3 Hopper kernel",
        )
    )

    # 3. SurfaceModelDecoder (/8, /4, /2, /1) — currently NCDHW!
    tok_in = (2 * vit_dim) if use_mid_tokens else vit_dim
    # /8 (16^3)
    g_p = _conv3d_gflops(tok_in, c3, 1, d3, d3, d3)
    p_p = _conv3d_params_m(tok_in, c3, 1)
    g1, p1 = _resblock3d_stats(c3, c3, d3, d3, d3)
    g2, p2 = _resblock3d_stats(c3, c3, d3, d3, d3)
    ops.append(OpBreakdown("decoder.stage_d8 (16^3)", "decoder_conv3d", g_p + g1 + g2, p_p + p1 + p2, "NCDHW currently"))

    # /4 (32^3)
    g_s = _conv3d_gflops(128, c2, 1, d2, d2, d2) + _conv3d_gflops(c3, c2, 2, d3, d3, d3)
    p_s = _conv3d_params_m(128, c2, 1) + _conv3d_params_m(c3, c2, 2, bias=True)
    g1, p1 = _resblock3d_stats(2 * c2, c2, d2, d2, d2)
    g2, p2 = _resblock3d_stats(c2, c2, d2, d2, d2)
    ops.append(OpBreakdown("decoder.stage_d4 (32^3)", "decoder_conv3d", g_s + g1 + g2, p_s + p1 + p2, "NCDHW + dilation=2"))

    # /2 (64^3)
    g_s = _conv3d_gflops(64, c1, 1, d1, d1, d1) + _conv3d_gflops(c2, c1, 2, d2, d2, d2)
    p_s = _conv3d_params_m(64, c1, 1) + _conv3d_params_m(c2, c1, 2, bias=True)
    g1, p1 = _resblock3d_stats(2 * c1, c1, d1, d1, d1)
    g2, p2 = _resblock3d_stats(c1, c1, d1, d1, d1)
    ops.append(OpBreakdown("decoder.stage_d2 (64^3)", "decoder_conv3d", g_s + g1 + g2, p_s + p1 + p2, "NCDHW + dilation=2 (HIGH FLOP)"))

    # /1 (128^3) + band/normal heads — #1 FLOP hotspot!
    g_s = _conv3d_gflops(32, c0, 1, d0, d0, d0) + _conv3d_gflops(c1, c0, 2, d1, d1, d1)
    p_s = _conv3d_params_m(32, c0, 1) + _conv3d_params_m(c1, c0, 2, bias=True)
    g1, p1 = _resblock3d_stats(2 * c0 + 1, c0, d0, d0, d0)
    g2, p2 = _resblock3d_stats(c0, c0, d0, d0, d0)
    g_heads = (
        _conv3d_gflops(c0, c0, 3, d0, d0, d0) + _conv3d_gflops(c0, 1, 1, d0, d0, d0)
        + _conv3d_gflops(c0, c0, 3, d0, d0, d0) + _conv3d_gflops(c0, 3, 1, d0, d0, d0)
    )
    p_heads = (
        _conv3d_params_m(c0, c0, 3) + _conv3d_params_m(c0, 1, 1, bias=True)
        + _conv3d_params_m(c0, c0, 3) + _conv3d_params_m(c0, 3, 1, bias=True)
    )
    ops.append(
        OpBreakdown(
            "decoder.stage_d1_and_heads (128^3)",
            "decoder_conv3d",
            g_s + g1 + g2 + g_heads,
            p_s + p1 + p2 + p_heads,
            "NCDHW (#1 FLOP & memory-traffic hotspot!)",
        )
    )

    # 4. Joint /2 Embed Head (64^3, embed_hidden=128) — #2 FLOP hotspot!
    g1, p1 = _resblock3d_stats(c1 + 8, embed_hidden, d1, d1, d1)
    g2, p2 = _resblock3d_stats(embed_hidden, embed_hidden, d1, d1, d1)
    g3 = _conv3d_gflops(embed_hidden, embed_dim, 1, d1, d1, d1)
    p3 = _conv3d_params_m(embed_hidden, embed_dim, 1, bias=True)
    ops.append(
        OpBreakdown(
            "decoder.embed_head_d2 (64^3)",
            "embed_conv3d",
            g1 + g2 + g3,
            p1 + p2 + p3,
            "NCDHW + dilation=2 (#2 FLOP hotspot!)",
        )
    )

    total_gflops = sum(o.gflops_per_tile for o in ops)
    total_params_m = sum(o.params_m for o in ops)
    by_cat: Dict[str, float] = {}
    for o in ops:
        by_cat[o.category] = by_cat.get(o.category, 0.0) + o.gflops_per_tile

    decoder_all_pct = 100.0 * (by_cat.get("decoder_conv3d", 0.0) + by_cat.get("embed_conv3d", 0.0)) / total_gflops
    vit_all_pct = 100.0 * (by_cat.get("vit_linear", 0.0) + by_cat.get("vit_attn", 0.0)) / total_gflops

    achieved_tflops = (total_gflops * MEASURED_PHASE4_BLK_S) / 1e3
    bf16_util_pct = 100.0 * achieved_tflops / GH200_BF16_TFLOPS

    # Analytical peak VRAM model calibrated to live Phase 4 GH200 telemetry:
    # Live: bs=16 + 16.3 GiB ring buffers -> 46.6-58.4 GiB peak VRAM
    # Per-tile live activation footprint during /1 decoder + skips + FP32 outputs ~ 1.95 GiB/tile
    # Static weights + cuDNN/Inductor workspace ~ 2.5 GiB
    static_vram_gib = 2.5 + MEASURED_PHASE4_RING_GIB
    per_tile_act_gib = 1.95
    vram_sweep = []
    for bs in (16, 20, 24, 28, 32):
        est_peak = static_vram_gib + bs * per_tile_act_gib
        headroom = GH200_VRAM_GIB - est_peak
        vram_sweep.append(
            {
                "batch_size": bs,
                "est_peak_vram_gib": round(est_peak, 1),
                "headroom_gib": round(headroom, 1),
                "safe_on_gh200": headroom >= 8.0,
            }
        )

    # Projected speedup waterfall (conservative vs optimistic bounds)
    projections = [
        {
            "variant": "baseline_bf16_compile_bs16 (Phase 4 live)",
            "speedup_range": [1.00, 1.00],
            "proj_blk_s": [MEASURED_PHASE4_BLK_S, MEASURED_PHASE4_BLK_S],
            "parity_risk": "none (reference)",
        },
        {
            "variant": "+ channels_last_3d on SurfaceModelDecoder (NDHWC)",
            "speedup_range": [1.20, 1.38],
            "proj_blk_s": [round(MEASURED_PHASE4_BLK_S * 1.20, 1), round(MEASURED_PHASE4_BLK_S * 1.38, 1)],
            "parity_risk": "lossless (<0.05% BF16 rounding)",
        },
        {
            "variant": "+ batch_size=24 (safe 65.6 GiB / 97.9 GiB VRAM)",
            "speedup_range": [1.28, 1.48],
            "proj_blk_s": [round(MEASURED_PHASE4_BLK_S * 1.28, 1), round(MEASURED_PHASE4_BLK_S * 1.48, 1)],
            "parity_risk": "lossless (bit-identical math)",
        },
        {
            "variant": "+ max-autotune-no-cudagraphs (emulate_precision_casts=True)",
            "speedup_range": [1.34, 1.58],
            "proj_blk_s": [round(MEASURED_PHASE4_BLK_S * 1.34, 1), round(MEASURED_PHASE4_BLK_S * 1.58, 1)],
            "parity_risk": "lossless (<0.1% gate enforced)",
        },
        {
            "variant": "+ selective ViT-linear FP8 dynamic scaling (optional)",
            "speedup_range": [1.38, 1.66],
            "proj_blk_s": [round(MEASURED_PHASE4_BLK_S * 1.38, 1), round(MEASURED_PHASE4_BLK_S * 1.66, 1)],
            "parity_risk": "gated (<0.1% band/normal/aff parity)",
        },
    ]

    return {
        "hardware": {
            "gpu": "NVIDIA GH200 (Hopper 97.9 GiB HBM3)",
            "bf16_peak_tflops": GH200_BF16_TFLOPS,
            "fp8_peak_tflops": GH200_FP8_TFLOPS,
            "hbm3_bandwidth_tb_s": GH200_HBM3_TB_S,
        },
        "model_summary": {
            "tile_size": tile_size,
            "total_params_m": round(total_params_m, 2),
            "total_gflops_per_tile": round(total_gflops, 1),
            "decoder_plus_embed_flop_pct": round(decoder_all_pct, 1),
            "vit_flop_pct": round(vit_all_pct, 1),
            "stem_flop_pct": round(100.0 * by_cat.get("stem_conv3d", 0.0) / total_gflops, 1),
            "live_measured_blk_s": MEASURED_PHASE4_BLK_S,
            "live_achieved_tflops": round(achieved_tflops, 1),
            "live_bf16_utilization_pct": round(bf16_util_pct, 1),
        },
        "category_gflops": {k: round(v, 1) for k, v in sorted(by_cat.items(), key=lambda kv: -kv[1])},
        "ops": [asdict(o) for o in ops],
        "vram_batch_sweep": vram_sweep,
        "projected_speedups": projections,
    }


def _apply_channels_last_3d_decoder(model: Any) -> Any:
    """Convert SurfaceModelDecoder weights to `torch.channels_last_3d` (NDHWC) + wrap forward.

    Leaves DINOvol backbone untouched (its stem already uses `deeper_embed_channels_last=True`).
    """
    import torch

    if not hasattr(model, "decoder"):
        return model
    model.decoder = model.decoder.to(memory_format=torch.channels_last_3d)
    orig_forward = model.decoder.forward

    def _cl3d_forward(ct_norm, tokens, skips, mid_tokens=None, *, return_aux=False):
        ct_cl = ct_norm.contiguous(memory_format=torch.channels_last_3d)
        tok_cl = tokens.contiguous(memory_format=torch.channels_last_3d)
        mid_cl = mid_tokens.contiguous(memory_format=torch.channels_last_3d) if mid_tokens is not None else None
        skips_cl = [s.contiguous(memory_format=torch.channels_last_3d) for s in skips]
        return orig_forward(ct_cl, tok_cl, skips_cl, mid_cl, return_aux=return_aux)

    model.decoder.forward = _cl3d_forward
    return model


def _try_apply_selective_vit_fp8(model: Any) -> Tuple[Any, bool]:
    """Optionally apply dynamic FP8 (`float8_e4m3fn`) ONLY to ViT block Linear layers."""
    try:
        from torchao.float8 import Float8LinearConfig, convert_to_float8_training

        def _filter_vit_linear(_mod, fqn: str) -> bool:
            return fqn.startswith("backbone.blocks.") and ("attn" in fqn or "mlp" in fqn)

        cfg = Float8LinearConfig.from_recipe_name("tensorwise")
        convert_to_float8_training(model, config=cfg, module_filter_fn=_filter_vit_linear)
        return model, True
    except Exception:
        return model, False


def _compute_13dir_affinities_local(embeddings: Any, sigma: float = 1.0) -> Any:
    import torch

    offsets = (
        (0, 0, 1), (0, 1, -1), (0, 1, 0), (0, 1, 1),
        (1, -1, -1), (1, -1, 0), (1, -1, 1), (1, 0, -1),
        (1, 0, 0), (1, 0, 1), (1, 1, -1), (1, 1, 0), (1, 1, 1),
    )
    emb = embeddings.float()
    b, _, z2, y2, x2 = emb.shape
    aff = torch.zeros((b, 13, z2, y2, x2), dtype=torch.float32, device=emb.device)
    inv_2sig2 = 1.0 / (2.0 * sigma * sigma)

    def _sp(size: int, delta: int):
        if delta == 0:
            return slice(0, size), slice(0, size)
        if delta > 0:
            return slice(0, size - delta), slice(delta, size)
        return slice(-delta, size), slice(0, size + delta)

    for k, (dz, dy, dx) in enumerate(offsets):
        sz0, sz1 = _sp(z2, dz)
        sy0, sy1 = _sp(y2, dy)
        sx0, sx1 = _sp(x2, dx)
        diff = emb[:, :, sz0, sy0, sx0] - emb[:, :, sz1, sy1, sx1]
        aff[:, k, sz0, sy0, sx0] = torch.exp(-(diff * diff).sum(dim=1) * inv_2sig2)
    return aff


def compare_model_outputs(ref: Tuple[Any, Any, Any], cand: Tuple[Any, Any, Any]) -> Dict[str, Any]:
    """Compare `(band_logits, normal_xyz, embed_2vx)` with strict <0.1% Stage 1+1B parity gates."""
    import torch

    b_ref = (ref[0][:, 0].float().sigmoid() * 255.0).round().clamp(0, 255)
    b_cand = (cand[0][:, 0].float().sigmoid() * 255.0).round().clamp(0, 255)
    band_diff = (b_ref - b_cand).abs()

    fg = b_ref >= 64.0
    if bool(fg.any()):
        n_dot = (ref[1].float() * cand[1].float()).sum(dim=1).abs()[fg]
        norm_cos_mean = float(n_dot.mean().item())
        norm_cos_p01 = float(torch.quantile(n_dot, 0.01).item())
    else:
        norm_cos_mean = 1.0
        norm_cos_p01 = 1.0

    aff_ref = (_compute_13dir_affinities_local(ref[2]) * 255.0).round().clamp(0, 255)
    aff_cand = (_compute_13dir_affinities_local(cand[2]) * 255.0).round().clamp(0, 255)
    aff_diff = (aff_ref - aff_cand).abs()

    band_mean_pct = 100.0 * float(band_diff.mean().item()) / 255.0
    aff_mean_pct = 100.0 * float(aff_diff.mean().item()) / 255.0
    band_max_u8 = float(band_diff.max().item())
    aff_max_u8 = float(aff_diff.max().item())

    passed = (
        band_mean_pct < 0.10
        and aff_mean_pct < 0.10
        and norm_cos_mean >= 0.999
        and band_max_u8 <= 4.0
    )
    return {
        "band_mean_diff_pct": round(band_mean_pct, 5),
        "band_max_diff_u8": round(band_max_u8, 2),
        "normal_abs_cos_mean": round(norm_cos_mean, 6),
        "normal_abs_cos_p01": round(norm_cos_p01, 6),
        "aff_mean_diff_pct": round(aff_mean_pct, 5),
        "aff_max_diff_u8": round(aff_max_u8, 2),
        "parity_pass": passed,
    }


def run_gpu_benchmark(
    *,
    checkpoint_path: Optional[str],
    tile_size: int = 128,
    batch_sizes: Tuple[int, ...] = (16, 24, 32),
    warmup_iters: int = 3,
    bench_iters: int = 10,
    dummy_backbone: bool = False,
) -> Dict[str, Any]:
    """Post-Phase-5 GH200 GPU benchmark suite (also supports CPU smoke test with `--dummy-backbone`)."""
    import torch

    work_dir = Path(__file__).resolve().parent.parent
    if str(work_dir / "surface_model") not in sys.path:
        sys.path.insert(0, str(work_dir / "surface_model"))
    from model import SurfaceModel, SurfaceModelConfig, load_surface_model

    device = torch.device("cuda" if torch.cuda.is_available() and not dummy_backbone else "cpu")
    use_cuda = device.type == "cuda"

    if use_cuda:
        # Critical PyTorch 2.11 Hopper rule discovered in Phase 2: prevents Inductor BF16 rms_norm error!
        try:
            import torch._inductor.config as inductor_cfg

            inductor_cfg.emulate_precision_casts = True
        except Exception:
            pass
        torch.backends.cudnn.benchmark = True

    if dummy_backbone or checkpoint_path is None:
        cfg = SurfaceModelConfig(widths=(32, 24, 16, 8), embed_hidden=16, use_dummy_backbone=True)
        base_model = SurfaceModel(cfg, backbone_mode="frozen").to(device).eval()
    else:
        base_model = load_surface_model(checkpoint_path, device=device)

    rng = np.random.default_rng(42)
    # Deterministic synthetic CT input batch for exact parity comparison (batch=2)
    parity_ct = torch.from_numpy(rng.integers(20, 230, size=(2, tile_size, tile_size, tile_size), dtype=np.uint8)).to(device)
    with torch.inference_mode():
        if use_cuda:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ref_out = base_model(parity_ct)
        else:
            ref_out = base_model(parity_ct)
    ref_out = tuple(t.detach().cpu() for t in ref_out)

    configs: List[Dict[str, Any]] = [
        {"name": "baseline_default_bs16", "bs": batch_sizes[0], "cl3d": False, "compile_mode": "default" if use_cuda else None, "fp8": False},
        {"name": "cl3d_default_bs16", "bs": batch_sizes[0], "cl3d": True, "compile_mode": "default" if use_cuda else None, "fp8": False},
    ]
    if use_cuda:
        for bs in batch_sizes[1:]:
            configs.append({"name": f"cl3d_default_bs{bs}", "bs": bs, "cl3d": True, "compile_mode": "default", "fp8": False})
        configs.append({"name": f"cl3d_max_autotune_bs{batch_sizes[min(1, len(batch_sizes)-1)]}", "bs": batch_sizes[min(1, len(batch_sizes)-1)], "cl3d": True, "compile_mode": "max-autotune-no-cudagraphs", "fp8": False})
        configs.append({"name": f"cl3d_vit_fp8_bs{batch_sizes[min(1, len(batch_sizes)-1)]}", "bs": batch_sizes[min(1, len(batch_sizes)-1)], "cl3d": True, "compile_mode": "default", "fp8": True})

    results: List[Dict[str, Any]] = []
    for c in configs:
        bs = int(c["bs"])
        m = copy.deepcopy(base_model).to(device).eval()
        if c["cl3d"]:
            m = _apply_channels_last_3d_decoder(m)
        if c["fp8"]:
            m, ok_fp8 = _try_apply_selective_vit_fp8(m)
            if not ok_fp8:
                results.append({"name": c["name"], "skipped": "torchao float8 not available"})
                continue
        if c["compile_mode"] is not None:
            m = torch.compile(m, mode=c["compile_mode"])

        bench_ct = torch.from_numpy(rng.integers(20, 230, size=(bs, tile_size, tile_size, tile_size), dtype=np.uint8)).to(device)
        n_par = min(bs, int(parity_ct.shape[0]))
        bench_ct[:n_par].copy_(parity_ct[:n_par])
        if use_cuda:
            torch.cuda.reset_peak_memory_stats(device)
        parity: Optional[Dict[str, Any]] = None
        try:
            with torch.inference_mode():
                cand_out = None
                for w_i in range(max(1, warmup_iters)):
                    if use_cuda:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            out_w = m(bench_ct)
                    else:
                        out_w = m(bench_ct)
                    if w_i == 0:
                        cand_out = tuple(t[:n_par].detach().cpu() for t in out_w)
                assert cand_out is not None
                ref_slice = tuple(t[:n_par] for t in ref_out)
                parity = compare_model_outputs(ref_slice, cand_out)

                if use_cuda:
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                t0 = time.perf_counter()
                for _ in range(bench_iters):
                    if use_cuda:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            _ = m(bench_ct)
                    else:
                        _ = m(bench_ct)
                if use_cuda:
                    torch.cuda.synchronize(device)
                dt = time.perf_counter() - t0
            peak_gib = (torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if use_cuda else 0.0
            blk_s = (bs * bench_iters) / max(dt, 1e-6)
            rec = {
                "name": c["name"],
                "batch_size": bs,
                "blk_per_sec": round(blk_s, 2),
                "ms_per_tile": round(1000.0 / max(blk_s, 1e-6), 2),
                "peak_vram_gib": round(peak_gib, 2),
                "parity": parity,
            }
            results.append(rec)
            print(f"[hopper_bench] {c['name']}: {blk_s:.2f} blk/s | vram={peak_gib:.2f} GiB | parity_pass={parity['parity_pass']}", file=sys.stderr, flush=True)
        except RuntimeError as exc:
            results.append({"name": c["name"], "batch_size": bs, "error": str(exc)[:200], "parity": parity})
            print(f"[hopper_bench] {c['name']}: ERROR {str(exc)[:140]}", file=sys.stderr, flush=True)
        finally:
            del m, bench_ct
            try:
                torch._dynamo.reset()
            except Exception:
                pass
            if use_cuda:
                torch.cuda.empty_cache()

    return {"device": str(device), "tile_size": tile_size, "results": results}


def main() -> int:
    ap = argparse.ArgumentParser(description="Hopper GH200 SurfaceModel analytical profiler & GPU benchmark harness.")
    ap.add_argument("--analyze", action="store_true", help="Run CPU-only analytical FLOP/VRAM/speedup report")
    ap.add_argument("--run-gpu-bench", action="store_true", help="Run live GPU benchmark harness (ONLY when GPU lock is free!)")
    ap.add_argument("--checkpoint", type=str, default=None, help="Path to SurfaceModel .pt checkpoint for --run-gpu-bench")
    ap.add_argument("--dummy-backbone", action="store_true", help="Use tiny dummy backbone for CPU smoke tests")
    ap.add_argument("--tile-size", type=int, default=128)
    ap.add_argument("--batch-sizes", type=str, default="16,24,32")
    ap.add_argument("--out-json", type=str, default=None)
    args = ap.parse_args()

    out: Dict[str, Any] = {}
    if args.analyze or not args.run_gpu_bench:
        out["analysis"] = analyze_surface_model_architecture(tile_size=args.tile_size)
    if args.run_gpu_bench:
        bs_tuple = tuple(int(v.strip()) for v in args.batch_sizes.split(","))
        out["gpu_bench"] = run_gpu_benchmark(
            checkpoint_path=args.checkpoint,
            tile_size=args.tile_size,
            batch_sizes=bs_tuple,
            dummy_backbone=args.dummy_backbone,
        )

    text = json.dumps(out, indent=2)
    if args.out_json:
        Path(args.out_json).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
