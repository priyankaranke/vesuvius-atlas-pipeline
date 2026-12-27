"""Unified hook-free Stage 1 + Stage 1B model loader supporting BOTH:
  1. `atlas-mini-h` + optional `embed2vx_best.pt` (`FusedAtlasMiniHEmbed`)
  2. Joint `surface-model` checkpoints (`work/surface_model/model.py` contract)

Designed for zero-graph-break `torch.compile` + CUDA BF16 single-pass inference:
computes `band_logits`, `normal_xyz`, and `embed_2vx` in ONE backbone pass!
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

_THIS_DIR = Path(__file__).resolve().parent
_WORK_ROOT = _THIS_DIR.parent
_STAGE1B_DIR = _WORK_ROOT / "stage1b_embed"


def build_sign_invariant_half_features(
    feat_half: torch.Tensor,
    band_logits: torch.Tensor,
    normal_xyz: torch.Tensor,
) -> torch.Tensor:
    """Concatenate `/2` decoder features (56 ch) + band avg/max (2 ch) + sign-invariant normal S6 (6 ch).

    Bit-identical to `stage1b_embed/model_embed.py::build_sign_invariant_half_features`.
    """
    bp = band_logits.float().sigmoid()
    b_avg = F.avg_pool3d(bp, kernel_size=2, stride=2)
    b_max = F.max_pool3d(bp, kernel_size=2, stride=2)
    n = normal_xyz.float()
    nx, ny, nz = n[:, 0:1], n[:, 1:2], n[:, 2:3]
    s6 = torch.cat((nx * nx, nx * ny, nx * nz, ny * ny, ny * nz, nz * nz), dim=1)
    s6_half = F.avg_pool3d(s6, kernel_size=2, stride=2)
    return torch.cat((feat_half.float(), b_avg, b_max, s6_half), dim=1)


def _standardise_ct(ct: torch.Tensor) -> torch.Tensor:
    x = ct.float()
    x = x[:, None] if x.ndim == 4 else x
    return (x - x.mean((2, 3, 4), keepdim=True)) / x.std((2, 3, 4), keepdim=True).clamp(min=1.0)


class FusedAtlasMiniHEmbed(nn.Module):
    """Hook-free single-pass wrapper around `AtlasMiniH` + optional `Embed2vxHead`.

    Produces bit-identical `(band_logits, normal_xyz, embed_2vx)` to running
    `AtlasMiniH` and `SurfaceEmbed2vx` separately, while running the DINOvol ViT
    backbone and 3D U-Net decoder strictly ONCE with zero forward-hook graph breaks
    under `torch.compile`.
    """

    def __init__(
        self,
        base_model: nn.Module,
        embed_head: Optional[nn.Module] = None,
        *,
        channels_last_3d: bool = False,
    ) -> None:
        super().__init__()
        self.base = base_model
        self.head = embed_head
        self.has_embed = embed_head is not None
        self.embed_dim = int(getattr(embed_head, "embed_dim", 0)) if embed_head is not None else 0
        self.model_type = "atlas_mini_h"
        self.channels_last_3d = bool(channels_last_3d)
        if self.channels_last_3d:
            self.base.decoder.to(memory_format=torch.channels_last_3d)
            if self.head is not None:
                self.head.to(memory_format=torch.channels_last_3d)

    def forward_fused(
        self, ct: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        x = _standardise_ct(ct)
        b, _, d, h, w = x.shape
        features = self.base.backbone.forward_features(x)
        tokens = (
            features["x_norm_patchtokens"]
            .transpose(1, 2)
            .reshape(b, 480, d // 8, h // 8, w // 8)
        )
        skips = features["embed_skips"][:3]

        x_dec = x
        if self.channels_last_3d:
            tokens = tokens.contiguous(memory_format=torch.channels_last_3d)
            skips = [s.contiguous(memory_format=torch.channels_last_3d) for s in skips]
            x_dec = x.contiguous(memory_format=torch.channels_last_3d)

        dec = self.base.decoder
        y = dec.bottom(dec.tokens(tokens))
        y = dec.block2(torch.cat((dec.up2(y), dec.skip2(skips[2])), dim=1))
        feat_half = dec.block1(torch.cat((dec.up1(y), dec.skip1(skips[1])), dim=1))
        y = dec.block0(
            torch.cat((dec.up0(feat_half), dec.skip0(skips[0]), x_dec.to(feat_half.dtype)), dim=1)
        )
        y = dec.refine(y)
        band_logits = dec.band(y).float()
        normal_xyz = F.normalize(dec.normal(y).float(), dim=1, eps=1e-6)

        if self.head is None:
            return band_logits, normal_xyz, None
        head_in = build_sign_invariant_half_features(feat_half, band_logits, normal_xyz)
        if self.channels_last_3d:
            head_in = head_in.contiguous(memory_format=torch.channels_last_3d)
        emb = self.head(head_in)
        return band_logits, normal_xyz, emb

    def forward(
        self, ct: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        return self.forward_fused(ct)


class _SurfaceModelFusedAdapter(nn.Module):
    """Thin adapter ensuring `SurfaceModel` exposes both `forward` and `forward_fused`."""

    def __init__(
        self,
        inner: nn.Module,
        embed_dim: int = 16,
        *,
        channels_last_3d: bool = False,
    ) -> None:
        super().__init__()
        self.inner = inner
        self.has_embed = True
        self.embed_dim = int(getattr(inner, "embed_dim", embed_dim))
        self.model_type = "surface_model"
        self.channels_last_3d = bool(channels_last_3d)
        if self.channels_last_3d and hasattr(self.inner, "decoder"):
            # Convert 3D conv decoder + embed head weights to NDHWC (Hopper Tensor Core layout);
            # DINOvol backbone stem already uses `deeper_embed_channels_last=True`.
            self.inner.decoder.to(memory_format=torch.channels_last_3d)

    def forward_fused(
        self, ct: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if (
            self.channels_last_3d
            and hasattr(self.inner, "_forward_backbone")
            and hasattr(self.inner, "decoder")
        ):
            x = _standardise_ct(ct)
            tokens_3d, mid_3d, skips = self.inner._forward_backbone(x)
            x_cl = x.contiguous(memory_format=torch.channels_last_3d)
            tok_cl = tokens_3d.contiguous(memory_format=torch.channels_last_3d)
            mid_cl = (
                mid_3d.contiguous(memory_format=torch.channels_last_3d)
                if mid_3d is not None
                else None
            )
            skips_cl = [s.contiguous(memory_format=torch.channels_last_3d) for s in skips]
            return self.inner.decoder(x_cl, tok_cl, skips_cl, mid_cl, return_aux=False)
        if hasattr(self.inner, "forward_fused"):
            out = self.inner.forward_fused(ct)
        else:
            out = self.inner(ct)
        if isinstance(out, dict):
            return out["band"], out["normal"], out["embed"]
        return out[0], out[1], out[2]

    def forward(
        self, ct: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.forward_fused(ct)


def _is_surface_model_checkpoint(path: Optional[str]) -> bool:
    if not path:
        return False
    p = Path(path)
    if not p.exists() or p.suffix not in (".pt", ".pth", ".ckpt"):
        return False
    try:
        ckpt = torch.load(str(p), map_location="cpu", weights_only=False)
        return isinstance(ckpt, dict) and ckpt.get("model_type") == "surface_model"
    except Exception:
        return False


def load_fused_model(
    *,
    model_type: str = "auto",
    surface_model_checkpoint: Optional[str] = None,
    atlas_repo: Optional[str] = "/home/ubuntu/qual-reverse-eng/repos/atlas-mini-h",
    dinovol_path: Optional[str] = "/home/ubuntu/qual-reverse-eng/repos/atlas-mini-h/villa/dinovol",
    weights_path: Optional[str] = "/home/ubuntu/qual-reverse-eng/weights/atlas-mini-h/atlas-mini-h.safetensors",
    base_checkpoint: Optional[str] = "/home/ubuntu/qual-reverse-eng/weights/dinovol-781k/g256_compass_qknorm_checkpoint_step_781000.pt",
    head_checkpoint: Optional[str] = None,
    device: torch.device | str = "cuda",
    compile_model: bool = False,
    compile_mode: str = "default",
    channels_last_3d: bool = False,
    hopper_fast: bool = False,
    fp8_decoder: bool = False,
    fp8_vit: bool = False,
) -> Tuple[nn.Module, dict]:
    """Load unified single-pass Stage 1+1B model (`atlas-mini-h + embed2vx` OR `surface-model`).

    Returns:
        `(model, info_dict)` where `model(ct)` returns `(band_logits, normal_xyz, embed_2vx_or_None)`.
    """
    dev = torch.device(device)
    resolved_type = model_type
    large_ckpt = surface_model_checkpoint
    if resolved_type == "auto":
        if large_ckpt:
            resolved_type = "surface_model"
        elif _is_surface_model_checkpoint(weights_path):
            resolved_type = "surface_model"
            large_ckpt = weights_path
        else:
            resolved_type = "atlas_mini_h"

    if resolved_type == "surface_model":
        if not large_ckpt:
            raise ValueError("surface_model requires --surface-model-checkpoint (or --weights-path)")
        for cand_root in (_WORK_ROOT, _WORK_ROOT / "surface_model"):
            s = str(cand_root)
            if cand_root.exists() and s not in sys.path:
                sys.path.insert(0, s)
        try:
            from surface_model.model import load_surface_model
        except ImportError:
            import importlib.util

            mod_path = _WORK_ROOT / "surface_model" / "model.py"
            if not mod_path.exists():
                raise ImportError(
                    f"Could not find surface_model/model.py at {mod_path}"
                )
            spec = importlib.util.spec_from_file_location("surface_model_model", str(mod_path))
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            load_surface_model = mod.load_surface_model

        base_p = base_checkpoint if (base_checkpoint and Path(base_checkpoint).exists()) else None
        dv_p = dinovol_path if (dinovol_path and Path(dinovol_path).exists()) else None
        inner = load_surface_model(
            large_ckpt,
            base_checkpoint=base_p,
            dinovol_path=dv_p,
            device=dev,
        ).eval()
        use_hopper = bool(hopper_fast and dev.type == "cuda")
        if use_hopper:
            from hopper_fast_decoder import HopperFastSurfaceModel

            net: nn.Module = HopperFastSurfaceModel(
                inner,
                compile_backbone=bool(compile_model),
                backbone_compile_mode=str(compile_mode or "default"),
                fp8_vit=bool(fp8_vit),
                fp8_decoder=bool(fp8_decoder),
            ).eval()
            info = {
                "model_type": "surface_model",
                "checkpoint": str(large_ckpt),
                "has_embed": True,
                "embed_dim": int(net.embed_dim),
                "channels_last_3d": True,
                "hopper_fast": True,
                "fp8_decoder": bool(fp8_decoder),
                "fp8_vit": bool(fp8_vit),
                "compiled": bool(compile_model),
                "compile_mode": str(compile_mode or "default") if compile_model else None,
            }
            return net, info

        net = _SurfaceModelFusedAdapter(
            inner, channels_last_3d=channels_last_3d
        ).to(dev).eval()
        if channels_last_3d and hasattr(inner, "decoder"):
            inner.decoder.to(memory_format=torch.channels_last_3d)
        info = {
            "model_type": "surface_model",
            "checkpoint": str(large_ckpt),
            "has_embed": True,
            "embed_dim": int(net.embed_dim),
            "channels_last_3d": bool(channels_last_3d),
            "hopper_fast": False,
        }
    elif resolved_type == "atlas_mini_h":
        if dinovol_path and Path(dinovol_path).exists():
            p = str(Path(dinovol_path).resolve())
            if p not in sys.path:
                sys.path.insert(0, p)
        if atlas_repo and Path(atlas_repo).exists():
            p = str(Path(atlas_repo).resolve())
            if p not in sys.path:
                sys.path.insert(0, p)

        import model as atlas_model_mod

        if base_checkpoint and Path(base_checkpoint).exists():
            ckpt_path = str(Path(base_checkpoint).resolve())
            from dinovol_2.training.checkpoint import backbone_state

            def _local_base_weights():
                weights, _ = backbone_state(
                    torch.load(ckpt_path, map_location="cpu", weights_only=False)
                )
                return weights

            atlas_model_mod.base_backbone_weights = _local_base_weights

        w_path = weights_path if (weights_path and Path(weights_path).exists()) else None
        base = atlas_model_mod.AtlasMiniH.from_pretrained(path=w_path).to(dev).eval()
        base.backbone.eval()

        embed_head = None
        if head_checkpoint and Path(head_checkpoint).exists():
            if str(_STAGE1B_DIR) not in sys.path:
                sys.path.insert(0, str(_STAGE1B_DIR))
            from model_embed import Embed2vxHead

            ckpt = torch.load(str(head_checkpoint), map_location="cpu", weights_only=False)
            in_ch = int(ckpt.get("in_ch", 64))
            hidden_ch = int(ckpt.get("hidden_ch", 64))
            embed_dim = int(ckpt.get("embed_dim", 16))
            embed_head = Embed2vxHead(in_ch=in_ch, hidden_ch=hidden_ch, embed_dim=embed_dim)
            embed_head.load_state_dict(ckpt["head_state"], strict=True)
            embed_head = embed_head.to(dev).eval()

        net = FusedAtlasMiniHEmbed(
            base, embed_head, channels_last_3d=channels_last_3d
        ).to(dev).eval()
        if channels_last_3d:
            base.decoder.to(memory_format=torch.channels_last_3d)
            if embed_head is not None:
                embed_head.to(memory_format=torch.channels_last_3d)
        info = {
            "model_type": "atlas_mini_h",
            "weights_path": str(w_path) if w_path else None,
            "head_checkpoint": str(head_checkpoint) if (head_checkpoint and Path(head_checkpoint).exists()) else None,
            "has_embed": embed_head is not None,
            "embed_dim": int(net.embed_dim),
            "channels_last_3d": bool(channels_last_3d),
        }
    else:
        raise ValueError(f"Unsupported model_type: {resolved_type!r}")

    if compile_model:
        # Critical on CUDA BF16 (PyTorch 2.11+ / GH200): without emulate_precision_casts=True,
        # Inductor can fuse FP32 RMSNorm/GroupNorm reductions into BF16 and diverge on sparse
        # boundary tiles (error up to 200 u8). With it enabled, throughput stays ~52 blk/s
        # while matching eager BF16 within <=3 u8 across all tiles!
        try:
            import torch._inductor.config as _inductor_cfg

            _inductor_cfg.emulate_precision_casts = True
        except Exception:
            pass
        resolved_mode = str(compile_mode or "default")
        net = torch.compile(net, mode=resolved_mode)
        info["compiled"] = True
        info["compile_mode"] = resolved_mode
    else:
        info["compiled"] = False
        info["compile_mode"] = None

    return net, info
