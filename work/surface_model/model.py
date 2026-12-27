"""Surface-Model: Full-Backbone DINOvol ViT + Multi-Scale 3D Decoder + Joint 2-vx Sheet Embedding.

Outputs at full voxel resolution (1-vx) and half resolution (2-vx), 100% hook-free for torch.compile:
  band_logits : (B, 1, D, H, W)       float32 logits of the 3-vx recto surface band
  normal_xyz  : (B, 3, D, H, W)       float32 unit surface normal (nx, ny, nz), sign-invariant
  embed_2vx   : (B, E, D//2, H//2, W//2) float32 unnormalized 2-vx sheet-instance embeddings
  surface_logits (train aux only): (B, 1, D, H, W) tight 1-vx sheet-center ridge logits

Fused Stage 1+1B inference contract (agreed with perf-optimizer):
  - Checkpoint dict contains `"model_type": "surface_model"`, `"embed_dim"`, `"config"`, `"ema_state"`.
  - `load_surface_model(checkpoint_path, base_checkpoint=None, dinovol_path=None, device="cuda")`
    returns `SurfaceModel` in `.eval()` mode whose `forward_fused(ct)` (and `forward(ct)`) returns
    `(band_logits, normal_xyz, embed_2vx)`.
"""
from __future__ import annotations

import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

STRIDE: int = 8
DEFAULT_EMBED_DIM: int = 16
DEFAULT_AFFINITY_SIGMA: float = 1.0
IGNORE_INST_ID: int = 255

# Canonical 13 half-neighborhood 3D offsets in (dz, dy, dx) order (matches stage1b_embed/constants.py)
AFFINITY_OFFSETS_ZYX: Tuple[Tuple[int, int, int], ...] = (
    (0, 0, 1),    # 0: +X
    (0, 1, -1),   # 1: +Y, -X
    (0, 1, 0),    # 2: +Y
    (0, 1, 1),    # 3: +Y, +X
    (1, -1, -1),  # 4: +Z, -Y, -X
    (1, -1, 0),   # 5: +Z, -Y
    (1, -1, 1),   # 6: +Z, -Y, +X
    (1, 0, -1),   # 7: +Z, -X
    (1, 0, 0),    # 8: +Z
    (1, 0, 1),    # 9: +Z, +X
    (1, 1, -1),   # 10: +Z, +Y, -X
    (1, 1, 0),    # 11: +Z, +Y
    (1, 1, 1),    # 12: +Z, +Y, +X
)

DINOVOL_BACKBONE_CFG: Dict[str, object] = {
    "attention_type": "full",
    "input_channels": 1,
    "global_crops_size": (256, 256, 256),
    "local_crops_size": (96, 96, 96),
    "embed_dim": 480,
    "patch_size": (8, 8, 8),
    "embedding_type": "deeper",
    "deeper_embed_batch_chunk_size": None,
    "deeper_embed_stage_channels": [32, 64, 128, 256],
    "deeper_embed_stage_strides": [1, 2, 2, 2],
    "deeper_embed_stem_channels": 32,
    "deeper_embed_stem_type": "conv",
    "deeper_embed_depth_per_level": [1, 2, 2, 1],
    "deeper_embed_use_stem": True,
    "deeper_embed_final_projection": True,
    "deeper_embed_channels_last": True,
    "depth": 10,
    "num_heads": 10,
    "qkv_bias": False,
    "qkv_fused": True,
    "qk_norm": True,
    "mlp_ratio": 7.2,
    "swiglu_mlp": True,
    "scale_mlp": False,
    "scale_attn_inner": False,
    "proj_drop_rate": 0.0,
    "attn_drop_rate": 0.0,
    "drop_path_rate": 0.3,
    "drop_path_uniform": False,
    "init_values": 1e-05,
    "use_abs_pos_emb": False,
    "use_rot_pos_emb": True,
    "num_reg_tokens": 4,
    "untie_cls_and_patch_norms": False,
    "untie_global_and_local_cls_norm": True,
    "block_chunks": 0,
    "rope_type": "compass",
    "rope_kwargs": {
        "shift_coords": 1.5,
        "jitter_coords": 1.5,
        "rescale_coords": 2.5,
        "base": 100.0,
        "normalize_coords": "separate",
    },
    "attention_backend": "flash",
    "checkpoint_save_attention": False,
    "deeper_embed_norm_backend": "torch",
}


@dataclass
class SurfaceModelConfig:
    widths: Tuple[int, int, int, int] = (256, 160, 96, 48)
    embed_dim: int = DEFAULT_EMBED_DIM
    embed_hidden: int = 128
    mid_block_idx: int = 4
    use_mid_tokens: bool = True
    use_dummy_backbone: bool = False  # True ONLY for lightweight CPU unit tests

    @classmethod
    def from_dict(cls, d: Dict[str, object]) -> "SurfaceModelConfig":
        w = d.get("widths", (256, 160, 96, 48))
        return cls(
            widths=tuple(int(v) for v in w),  # type: ignore[arg-type]
            embed_dim=int(d.get("embed_dim", DEFAULT_EMBED_DIM)),
            embed_hidden=int(d.get("embed_hidden", 128)),
            mid_block_idx=int(d.get("mid_block_idx", 4)),
            use_mid_tokens=bool(d.get("use_mid_tokens", True)),
            use_dummy_backbone=bool(d.get("use_dummy_backbone", False)),
        )

    def to_dict(self) -> Dict[str, object]:
        out = asdict(self)
        out["widths"] = list(self.widths)
        return out


def standardise(ct: torch.Tensor) -> torch.Tensor:
    """Exact per-tile z-score matching Qualzz/atlas-mini-h (`(ct - mean) / max(std, 1.0)`)."""
    x = ct.float()
    if x.ndim == 4:
        x = x[:, None]
    mean = x.mean(dim=(2, 3, 4), keepdim=True)
    std = x.std(dim=(2, 3, 4), keepdim=True).clamp(min=1.0)
    return (x - mean) / std


def _gn_groups(ch: int) -> int:
    for g in (8, 4, 2, 1):
        if ch % g == 0:
            return g
    return 1


class _DtypeMatchedRMSNorm(nn.RMSNorm):
    """Drop-in nn.RMSNorm casting weight to input dtype under AMP so fused CUDA RMSNorm always dispatches."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight
        if w is not None and w.dtype != x.dtype:
            w = w.to(x.dtype)
        return F.rms_norm(x, self.normalized_shape, w, self.eps)


def _upgrade_rms_norms(module: nn.Module) -> None:
    """Replace nn.RMSNorm submodules in-place with _DtypeMatchedRMSNorm (identical state_dict keys/shapes)."""
    for name, child in list(module.named_children()):
        if isinstance(child, nn.RMSNorm) and not isinstance(child, _DtypeMatchedRMSNorm):
            rep = _DtypeMatchedRMSNorm(
                child.normalized_shape,
                eps=child.eps,
                elementwise_affine=(child.weight is not None),
                device=child.weight.device if child.weight is not None else None,
                dtype=child.weight.dtype if child.weight is not None else None,
            )
            if child.weight is not None and rep.weight is not None:
                rep.weight.data.copy_(child.weight.data)
                rep.weight.requires_grad_(child.weight.requires_grad)
            setattr(module, name, rep)
        else:
            _upgrade_rms_norms(child)


class ResBlock3d(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        dilation: int = 1,
        split_in_channels: Optional[int] = None,
    ) -> None:
        super().__init__()
        g = _gn_groups(out_ch)
        self.conv1 = nn.Conv3d(in_ch, out_ch, 3, padding=dilation, dilation=dilation, bias=False)
        self.gn1 = nn.GroupNorm(g, out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(g, out_ch)
        self.skip = nn.Conv3d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()
        self.split_in_channels = (
            int(split_in_channels)
            if (split_in_channels is not None and 0 < int(split_in_channels) < in_ch)
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.split_in_channels is not None:
            # Bit-exact algebraic split for unaligned channel counts (e.g. 97 = 96 + 1) to hit
            # 16-byte / WGMMA-aligned SM90 Conv3d kernels with identical state_dict & gradients.
            k = self.split_in_channels
            x_main = x[:, :k]
            x_rem = x[:, k:]
            w1 = self.conv1.weight
            y = F.conv3d(
                x_main, w1[:, :k].contiguous(), None, self.conv1.stride, self.conv1.padding, self.conv1.dilation
            ) + F.conv3d(
                x_rem, w1[:, k:].contiguous(), None, self.conv1.stride, self.conv1.padding, self.conv1.dilation
            )
            y = F.silu(self.gn1(y))
            if isinstance(self.skip, nn.Conv3d):
                ws = self.skip.weight
                sk = F.conv3d(x_main, ws[:, :k].contiguous()) + F.conv3d(x_rem, ws[:, k:].contiguous())
            else:
                sk = self.skip(x)
            return F.silu(self.gn2(self.conv2(y)) + sk)
        y = F.silu(self.gn1(self.conv1(x)))
        return F.silu(self.gn2(self.conv2(y)) + self.skip(x))


def _reduce(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv3d(in_ch, out_ch, 1, bias=False),
        nn.GroupNorm(_gn_groups(out_ch), out_ch),
        nn.SiLU(),
    )


def build_sign_invariant_half_features(
    feat_half: torch.Tensor,
    band_logits: torch.Tensor,
    normal_xyz: torch.Tensor,
    *,
    detach_aux: bool = True,
) -> torch.Tensor:
    """Concatenate `/2` decoder features + sign-invariant `/2` band & normal summary features.

    Note: `feat_half` is NEVER detached so discriminative 2-vx embedding gradients flow directly
    into the multi-scale 3D decoder and DINOvol ViT backbone! Detaching only the 8 auxiliary
    `band`/`normal` conditioning channels prevents embedding hinge loss from distorting `band`
    probability calibration.
    """
    b_in = band_logits.detach() if detach_aux else band_logits
    n_in = normal_xyz.detach() if detach_aux else normal_xyz
    bp = b_in.float().sigmoid()
    b_avg = F.avg_pool3d(bp, kernel_size=2, stride=2)
    b_max = F.max_pool3d(bp, kernel_size=2, stride=2)
    n = n_in.float()
    nx, ny, nz = n[:, 0:1], n[:, 1:2], n[:, 2:3]
    s6 = torch.cat((nx * nx, nx * ny, nx * nz, ny * ny, ny * nz, nz * nz), dim=1)
    s6_half = F.avg_pool3d(s6, kernel_size=2, stride=2)
    return torch.cat(
        (feat_half, b_avg.to(feat_half.dtype), b_max.to(feat_half.dtype), s6_half.to(feat_half.dtype)),
        dim=1,
    )


class SurfaceModelDecoder(nn.Module):
    """Wide multi-scale 3D U-Net decoder with dilated context & joint band/surface/normal/embed heads."""

    def __init__(self, cfg: SurfaceModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        c3, c2, c1, c0 = cfg.widths

        tokens_in = 960 if cfg.use_mid_tokens else 480
        self.mid_norm = nn.LayerNorm(480) if cfg.use_mid_tokens else None

        # /8 stage (16^3 for 128^3 input)
        self.tokens_proj = _reduce(tokens_in, c3)
        self.bottom1 = ResBlock3d(c3, c3, dilation=1)
        self.bottom2 = ResBlock3d(c3, c3, dilation=2)

        # /4 stage (32^3)
        self.skip2 = _reduce(128, c2)
        self.up2 = nn.ConvTranspose3d(c3, c2, 2, stride=2)
        self.block2a = ResBlock3d(2 * c2, c2, dilation=1)
        self.block2b = ResBlock3d(c2, c2, dilation=2)

        # /2 stage (64^3) — shared representation feeding both /1 heads and 2-vx embed head
        self.skip1 = _reduce(64, c1)
        self.up1 = nn.ConvTranspose3d(c2, c1, 2, stride=2)
        self.block1a = ResBlock3d(2 * c1, c1, dilation=1)
        self.block1b = ResBlock3d(c1, c1, dilation=2)

        # /1 stage (128^3) — algebraic 96+1 split preserves 16-byte WGMMA alignment with identical state_dict
        self.skip0 = _reduce(32, c0)
        self.up0 = nn.ConvTranspose3d(c1, c0, 2, stride=2)
        self.block0a = ResBlock3d(2 * c0 + 1, c0, dilation=1, split_in_channels=2 * c0)
        self.block0b = ResBlock3d(c0, c0, dilation=1)

        # /1 output heads
        self.band_head = nn.Sequential(
            nn.Conv3d(c0, c0, 3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(c0), c0),
            nn.SiLU(),
            nn.Conv3d(c0, 1, 1),
        )
        self.surface_head = nn.Conv3d(c0, 1, 1)
        self.normal_head = nn.Sequential(
            nn.Conv3d(c0, c0, 3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(c0), c0),
            nn.SiLU(),
            nn.Conv3d(c0, 3, 1),
        )

        # /2 joint 2-vx sheet-instance embedding head (takes feat_half + 8 sign-invariant aux channels)
        eh = cfg.embed_hidden
        self.embed_block1 = ResBlock3d(c1 + 8, eh, dilation=1)
        self.embed_block2 = ResBlock3d(eh, eh, dilation=2)
        self.embed_proj = nn.Conv3d(eh, cfg.embed_dim, 1)

    def forward(
        self,
        ct_norm: torch.Tensor,
        tokens: torch.Tensor,
        skips: Sequence[torch.Tensor],
        mid_tokens: Optional[torch.Tensor] = None,
        *,
        return_aux: bool = False,
    ):
        if self.cfg.use_mid_tokens and mid_tokens is not None:
            tok_cat = torch.cat((tokens, mid_tokens), dim=1)
        else:
            tok_cat = tokens

        x = self.bottom2(self.bottom1(self.tokens_proj(tok_cat)))
        x = self.block2b(self.block2a(torch.cat((self.up2(x), self.skip2(skips[2])), dim=1)))
        feat_half = self.block1b(self.block1a(torch.cat((self.up1(x), self.skip1(skips[1])), dim=1)))

        x0 = self.block0b(
            self.block0a(torch.cat((self.up0(feat_half), self.skip0(skips[0]), ct_norm.to(feat_half.dtype)), dim=1))
        )

        band_logits = self.band_head(x0).float()
        normal_xyz = F.normalize(self.normal_head(x0).float(), dim=1, eps=1e-6)

        emb_in = build_sign_invariant_half_features(feat_half, band_logits, normal_xyz, detach_aux=True)
        embed_2vx = self.embed_proj(self.embed_block2(self.embed_block1(emb_in))).float()

        if return_aux:
            surface_logits = self.surface_head(x0).float()
            return band_logits, normal_xyz, embed_2vx, surface_logits
        return band_logits, normal_xyz, embed_2vx


class _DummyBackbone(nn.Module):
    """Tiny DINOvol-compatible stand-in used ONLY in fast CPU unit tests without 2.6 GB weights."""

    def __init__(self, depth: int = 10) -> None:
        super().__init__()
        self.down_projection = nn.Module()
        self.down_projection.stem = nn.Conv3d(1, 32, 3, padding=1)
        self.down_projection.stage1 = nn.Conv3d(32, 64, 3, stride=2, padding=1)
        self.down_projection.stage2 = nn.Conv3d(64, 128, 3, stride=2, padding=1)
        self.down_projection.stage3 = nn.Conv3d(128, 480, 3, stride=2, padding=1)
        self.blocks = nn.ModuleList([nn.Linear(480, 480) for _ in range(depth)])
        self.norm = nn.LayerNorm(480)
        self.num_prefix_tokens = 0
        self.grad_checkpointing = False
        self.return_embed_skips = True
        self.embed_skip_grid_start = 0

    def forward_with_mid(self, x: torch.Tensor, mid_idx: int):
        b, _, d, h, w = x.shape
        s0 = F.silu(self.down_projection.stem(x))
        s1 = F.silu(self.down_projection.stage1(s0))
        s2 = F.silu(self.down_projection.stage2(s1))
        s3 = F.silu(self.down_projection.stage3(s2))
        tok = s3.flatten(2).transpose(1, 2)  # (B, N, 480)
        mid = tok
        for i, blk in enumerate(self.blocks):
            tok = tok + 0.05 * F.silu(blk(tok))
            if i == mid_idx:
                mid = tok
        tok = self.norm(tok)
        return tok, mid, [s0, s1, s2]


def _resolve_dinovol_path(dinovol_path: Optional[str]) -> Optional[str]:
    if dinovol_path and Path(dinovol_path).exists():
        return str(Path(dinovol_path).resolve())
    here = Path(__file__).resolve()
    candidates = [
        Path("/home/ubuntu/qual-reverse-eng/repos/atlas-mini-h/villa/dinovol"),
        Path("/home/ubuntu/qual-reverse-eng/repos/villa/dinovol"),
        here.parents[2] / "repos" / "villa" / "dinovol",
        here.parents[2] / "repos" / "atlas-mini-h" / "villa" / "dinovol",
    ]
    for c in candidates:
        if c.exists():
            return str(c.resolve())
    return None


def _ensure_dinovol_on_path(dinovol_path: Optional[str] = None) -> None:
    try:
        import dinovol_2  # noqa: F401
        return
    except ImportError:
        pass
    resolved = _resolve_dinovol_path(dinovol_path)
    if resolved and resolved not in sys.path:
        sys.path.insert(0, resolved)


class SurfaceModel(nn.Module):
    """Joint DINOvol ViT + Wide Multi-Scale 3D Decoder + 2-vx Sheet-Instance Embedding model."""

    def __init__(
        self,
        cfg: Optional[SurfaceModelConfig] = None,
        *,
        base_checkpoint: Optional[str] = None,
        dinovol_path: Optional[str] = None,
        grad_checkpointing: bool = False,
        backbone_mode: str = "frozen",
    ) -> None:
        super().__init__()
        self.cfg = cfg or SurfaceModelConfig()
        self.embed_dim = self.cfg.embed_dim

        if self.cfg.use_dummy_backbone:
            self.backbone = _DummyBackbone(depth=10)
        else:
            _ensure_dinovol_on_path(dinovol_path)
            from dinovol_2.model.backbone import build_backbone
            from dinovol_2.training.checkpoint import backbone_state

            self.backbone = build_backbone(dict(DINOVOL_BACKBONE_CFG, grad_checkpointing=grad_checkpointing))
            if base_checkpoint is not None:
                ckpt_p = Path(base_checkpoint)
                if not ckpt_p.exists():
                    raise FileNotFoundError(f"Base DINOvol checkpoint not found: {ckpt_p}")
                weights, _ = backbone_state(torch.load(str(ckpt_p), map_location="cpu", weights_only=False))
                self.backbone.load_state_dict(weights, strict=True)
            self.backbone.return_embed_skips = True
            self.backbone.embed_skip_grid_start = 0
            _upgrade_rms_norms(self.backbone)
            if grad_checkpointing:
                # Pin pure FlashAttention during activation checkpointing to prevent PyTorch 2.11
                # Hopper cuDNN-vs-Flash SDPA backend switching between forward and recompute.
                try:
                    from torch.nn.attention import SDPBackend

                    for blk in self.backbone.blocks:
                        if hasattr(blk, "attn") and hasattr(blk.attn, "attention_priority"):
                            blk.attn.attention_priority = [SDPBackend.FLASH_ATTENTION]
                except Exception:
                    pass

        self.decoder = SurfaceModelDecoder(self.cfg)
        self._input_channels_last_3d: bool = False
        self.set_backbone_trainable(backbone_mode)

    def set_backbone_trainable(self, mode: str) -> None:
        """Configure which backbone parameters receive gradients: 'frozen', 'upper4', 'upper6', or 'all'."""
        if mode not in ("frozen", "upper4", "upper6", "all"):
            raise ValueError(f"Unknown backbone mode: {mode!r}")
        self.backbone.requires_grad_(False)
        if mode == "frozen":
            return
        blocks = list(self.backbone.blocks)
        if mode in ("upper4", "upper6"):
            k = 4 if mode == "upper4" else 6
            for blk in blocks[len(blocks) - k :]:
                blk.requires_grad_(True)
            self.backbone.norm.requires_grad_(True)
        elif mode == "all":
            for blk in blocks:
                blk.requires_grad_(True)
            self.backbone.norm.requires_grad_(True)
            if hasattr(self.backbone, "down_projection"):
                self.backbone.down_projection.requires_grad_(True)

    def enable_grad_checkpointing(self, enabled: bool = True) -> None:
        """Toggle activation checkpointing + pure FlashAttention pin (safe for Hopper warm-start refit)."""
        self.backbone.grad_checkpointing = bool(enabled)
        if enabled and not self.cfg.use_dummy_backbone:
            try:
                from torch.nn.attention import SDPBackend

                for blk in self.backbone.blocks:
                    if hasattr(blk, "attn") and hasattr(blk.attn, "attention_priority"):
                        blk.attn.attention_priority = [SDPBackend.FLASH_ATTENTION]
            except Exception:
                pass

    def enable_channels_last_3d(self, *, include_backbone: bool = False) -> "SurfaceModel":
        """Convert 3D conv decoder (and optionally backbone 3D stem) parameters to channels_last_3d."""
        self.decoder.to(memory_format=torch.channels_last_3d)
        if include_backbone and hasattr(self.backbone, "down_projection"):
            self.backbone.down_projection.to(memory_format=torch.channels_last_3d)
            self._input_channels_last_3d = True
        return self

    def train(self, mode: bool = True):
        super().train(mode)
        # Keep DINOvol backbone in .eval() so there is NO drop_path and NO Compass RoPE coordinate jitter
        # (LayerNorm/GroupNorm have no running statistics, so gradients still flow cleanly when unfrozen!).
        self.backbone.eval()
        return self

    def _forward_backbone(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], List[torch.Tensor]]:
        b, _, d, h, w = x.shape
        tuned = any(p.requires_grad for p in self.backbone.parameters())
        with torch.set_grad_enabled(tuned and torch.is_grad_enabled()):
            if self.cfg.use_dummy_backbone:
                patch_tok, mid_tok, skips = self.backbone.forward_with_mid(x, self.cfg.mid_block_idx)
            else:
                bb = self.backbone
                skips = []
                x_tok, rot_pos_embed, rope_shape = bb.prepare_tokens_with_masks(
                    x, None, view_kind="global", skips=skips
                )
                rope_coords = bb._get_shared_per_block_rope_coords(rope_shape)
                mid_tok = None
                use_ckpt = bool(bb.grad_checkpointing and not torch.jit.is_scripting() and torch.is_grad_enabled())
                for idx, blk in enumerate(bb.blocks):
                    if use_ckpt:
                        x_tok = grad_checkpoint(
                            blk,
                            x_tok,
                            rope=rot_pos_embed,
                            rope_shape=rope_shape,
                            rope_coords=rope_coords,
                            use_reentrant=False,
                        )
                    else:
                        x_tok = blk(x_tok, rope=rot_pos_embed, rope_shape=rope_shape, rope_coords=rope_coords)
                    if self.cfg.use_mid_tokens and idx == self.cfg.mid_block_idx:
                        mid_tok = x_tok[:, bb.num_prefix_tokens :]
                patch_tok = bb.norm(x_tok[:, bb.num_prefix_tokens :])

        tokens_3d = patch_tok.transpose(1, 2).reshape(b, 480, d // STRIDE, h // STRIDE, w // STRIDE)
        mid_3d = None
        if self.cfg.use_mid_tokens and mid_tok is not None and self.decoder.mid_norm is not None:
            mid_normed = self.decoder.mid_norm(mid_tok)
            mid_3d = mid_normed.transpose(1, 2).reshape(b, 480, d // STRIDE, h // STRIDE, w // STRIDE)
        return tokens_3d, mid_3d, skips[:3]

    def _prepare_input(self, ct: torch.Tensor) -> torch.Tensor:
        x = standardise(ct)
        p_dtype = self.decoder.band_head[0].weight.dtype
        if x.dtype != p_dtype:
            x = x.to(p_dtype)
        if self._input_channels_last_3d:
            x = x.to(memory_format=torch.channels_last_3d)
        return x

    def forward_fused(self, ct: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Hook-free fused inference forward pass for Stage 1+1B.

        Args:
            ct: `(B, D, H, W)` or `(B, 1, D, H, W)` uint8/float tensor, sides divisible by 8.
        Returns:
            band_logits: `(B, 1, D, H, W)` float32
            normal_xyz:  `(B, 3, D, H, W)` float32 unit normals (nx, ny, nz)
            embed_2vx:   `(B, E, D//2, H//2, W//2)` float32 embeddings
        """
        x = self._prepare_input(ct)
        tokens_3d, mid_3d, skips = self._forward_backbone(x)
        return self.decoder(x, tokens_3d, skips, mid_3d, return_aux=False)

    def forward(self, ct: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Alias to `forward_fused` so `torch.compile(model)` compiles the fused path cleanly."""
        return self.forward_fused(ct)

    def forward_train(self, ct: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Training forward pass returning band, normal, embed_2vx, and auxiliary surface logits."""
        x = self._prepare_input(ct)
        tokens_3d, mid_3d, skips = self._forward_backbone(x)
        band, normal, embed, surface = self.decoder(x, tokens_3d, skips, mid_3d, return_aux=True)
        return {"band": band, "normal": normal, "embed": embed, "surface": surface}

    def build_param_groups(
        self,
        *,
        lr_decoder: float = 5e-4,
        lr_backbone: float = 1.5e-4,
        llrd: float = 0.85,
        weight_decay: float = 1e-4,
    ) -> List[Dict[str, object]]:
        """Build AdamW param groups with layerwise LR decay (LLRD) and zero WD on norms/biases/RoPE."""
        num_blocks = len(self.backbone.blocks)

        def _is_no_decay(name: str, param: torch.Tensor) -> bool:
            if param.ndim <= 1:
                return True
            low = name.lower()
            return any(tok in low for tok in ("bias", "norm", "gamma_", "rope_embed", "cls_token", "reg_token"))

        def _lr_for_name(name: str) -> float:
            if name.startswith("decoder."):
                return lr_decoder
            if name.startswith("backbone.norm."):
                return lr_backbone
            if name.startswith("backbone.blocks."):
                parts = name.split(".")
                blk_idx = int(parts[2])
                depth_from_top = max(0, (num_blocks - 1) - blk_idx)
                return lr_backbone * (llrd ** depth_from_top)
            if name.startswith("backbone.down_projection."):
                return lr_backbone * (llrd ** num_blocks)
            return lr_backbone * (llrd ** num_blocks)

        buckets: Dict[Tuple[float, float], List[torch.Tensor]] = {}
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            lr = round(_lr_for_name(name), 12)
            wd = 0.0 if _is_no_decay(name, param) else weight_decay
            buckets.setdefault((lr, wd), []).append(param)

        return [
            {"params": params, "lr": lr, "weight_decay": wd}
            for (lr, wd), params in sorted(buckets.items(), key=lambda kv: (-kv[0][0], kv[0][1]))
        ]

    def export_checkpoint_dict(
        self,
        *,
        ema_state: Optional[Dict[str, torch.Tensor]] = None,
        meta: Optional[Dict[str, object]] = None,
    ) -> Dict[str, object]:
        """Build a self-contained checkpoint dict matching the fused Stage 1+1B loader contract."""
        state = ema_state if ema_state is not None else self.state_dict()
        clean_state = {k: v.detach().float().cpu().contiguous() for k, v in state.items()}
        return {
            "model_type": "surface_model",
            "schema_version": 1,
            "embed_dim": self.cfg.embed_dim,
            "config": self.cfg.to_dict(),
            "ema_state": clean_state,
            "meta": meta or {},
        }

    def save_checkpoint(
        self,
        path: str | Path,
        *,
        ema_state: Optional[Dict[str, torch.Tensor]] = None,
        meta: Optional[Dict[str, object]] = None,
    ) -> None:
        payload = self.export_checkpoint_dict(ema_state=ema_state, meta=meta)
        tmp = Path(path).with_suffix(".pt.tmp")
        torch.save(payload, str(tmp))
        tmp.replace(path)


def load_surface_model(
    checkpoint_path: str | Path,
    base_checkpoint: Optional[str] = None,
    dinovol_path: Optional[str] = None,
    device: str | torch.device = "cuda",
) -> SurfaceModel:
    """Load a trained `SurfaceModel` checkpoint in `.eval()` mode for fused Stage 1+1B inference.

    Matches the exact interface contract for `work/stage1_infer/fused_model.py`.
    """
    ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    model_type = ckpt.get("model_type", "surface_model")
    if model_type != "surface_model":
        raise ValueError(f"Expected model_type='surface_model', got {model_type!r} in {checkpoint_path}")

    cfg = SurfaceModelConfig.from_dict(ckpt.get("config", {}))
    state = ckpt.get("ema_state") or ckpt.get("model_state") or ckpt.get("state_dict")
    if state is None:
        raise KeyError(f"Checkpoint {checkpoint_path} missing ema_state/model_state/state_dict")

    # If state dict is full (contains backbone.blocks.0.*), base_checkpoint is not required!
    has_full_backbone = any(k.startswith("backbone.blocks.0.") for k in state.keys())
    init_base = None if (has_full_backbone or cfg.use_dummy_backbone) else base_checkpoint

    model = SurfaceModel(
        cfg,
        base_checkpoint=init_base,
        dinovol_path=dinovol_path,
        grad_checkpointing=False,
        backbone_mode="frozen",
    )
    missing, unexpected = model.load_state_dict(state, strict=has_full_backbone)
    if unexpected:
        raise RuntimeError(f"Unexpected keys loading SurfaceModel: {unexpected[:10]}")
    if not has_full_backbone and any(k.startswith("decoder.") for k in missing):
        raise RuntimeError(f"Missing decoder keys loading SurfaceModel: {missing[:10]}")

    model = model.to(torch.device(device)).eval()
    model.backbone.eval()
    return model


def compute_13dir_affinities(
    embeddings: torch.Tensor,
    *,
    sigma: float = DEFAULT_AFFINITY_SIGMA,
) -> torch.Tensor:
    """Compute canonical 13-direction rotation-invariant 2-vx affinities (exact match to stage1b_embed)."""
    emb = embeddings.float()
    b, _, z2, y2, x2 = emb.shape
    aff = torch.zeros((b, 13, z2, y2, x2), dtype=torch.float32, device=emb.device)
    inv_2sig2 = 1.0 / (2.0 * float(sigma) * float(sigma))

    def _slice_pair(size: int, delta: int) -> Tuple[slice, slice]:
        if delta == 0:
            return slice(0, size), slice(0, size)
        if delta > 0:
            return slice(0, size - delta), slice(delta, size)
        return slice(-delta, size), slice(0, size + delta)

    for k, (dz, dy, dx) in enumerate(AFFINITY_OFFSETS_ZYX):
        sz0, sz1 = _slice_pair(z2, dz)
        sy0, sy1 = _slice_pair(y2, dy)
        sx0, sx1 = _slice_pair(x2, dx)
        diff = emb[:, :, sz0, sy0, sx0] - emb[:, :, sz1, sy1, sx1]
        dist2 = (diff * diff).sum(dim=1)
        aff[:, k, sz0, sy0, sx0] = torch.exp(-dist2 * inv_2sig2)

    return aff
