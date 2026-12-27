#!/usr/bin/env python3
"""Sub-90-Second Warm-Start Micro-Finetuner for Targeted Z-Band Refits (Workstream B).

Warm-starts from `surface_model_r1_ema.pt` (or `SurfaceModel-v2`) and adapts the model
to a targeted set of Z-band / failure-region patches in ~45-90 seconds on GH200
while mixing in `ATLAS-15k` anchor patches (default 50/50 replay) to prevent
catastrophic forgetting.

Two ultra-fast modes (both output a 100% standard `fused_model.py`-compatible
`surface_model` `.pt` checkpoint with ZERO runtime overhead!):

  Mode A (`--mode upper4`):
    - Unfreezes `SurfaceModelDecoder` + Top-4 ViT blocks (`blocks[6:10]` + `norm`)
      + Joint 2-vx Embed Head; freezes stem & bottom-6 ViT blocks.
    - Uses BF16 autocast + `channels_last_3d` decoder + optional `torch.compile`
      (`emulate_precision_casts=True`, persistent Inductor cache) + RAM-resident
      patch buffer + GPU-side 3D geometric/intensity augmentations.
    - Target: 100-200 steps in ~45-90s on GH200!

  Mode B (`--mode lora`):
    - Freezes ALL DINOvol backbone base weights, injects rank-r LoRA (`r=16, alpha=32`)
      into ALL 10 ViT blocks (`qkv`/`proj`/`w12`/`w3`/`fc1`/`fc2`), and keeps
      `SurfaceModelDecoder` + Joint Embed Head unfrozen.
    - Even lower VRAM (fits `bs=16-24` comfortably without backbone grad checkpointing!).
    - On save, algebraically folds `W_merged = W + (alpha/r) * B @ A` back into
      standard `nn.Linear` weights so the exported checkpoint has exact vanilla
      `SurfaceModel` keys and ZERO inference overhead!

Full SurfaceModel-v2 `.npz` contract compatibility:
  - Supports both `ct` (`128^3`) and `ct_src` (`224^3`, center-cropped or warped).
  - Supports optional `ignore_mask` (`u8 128^3`, `1=ignore unlabeled wrap`) masked
    strictly across band BCE, Dice, surface, normal, and 2-vx discriminative embed!
  - Supports optional `sample_weight` scalar and `source_tag`.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

_THIS_DIR = Path(__file__).resolve().parent
_WORK_ROOT = _THIS_DIR.parent
for _p in (str(_WORK_ROOT), str(_WORK_ROOT / "surface_model")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from surface_model.losses import ValidationAccumulator, discriminative_loss  # noqa: E402
from surface_model.model import (  # noqa: E402
    IGNORE_INST_ID,
    SurfaceModel,
    SurfaceModelConfig,
    load_surface_model,
    standardise,
)

SIDE: int = 128
SRC_HALO: int = 48
DEFAULT_INDUCTOR_CACHE = "/home/ubuntu/qual-reverse-eng/runs/.inductor_cache"


# ---------------------------------------------------------------------------
# LoRA Adapter for DINOvol ViT Blocks (with Exact Algebraic Merge on Export)
# ---------------------------------------------------------------------------


class LoRALinear(nn.Module):
    """Drop-in rank-r LoRA wrapper around a frozen `nn.Linear` with exact weight merging."""

    def __init__(
        self,
        base: nn.Linear,
        *,
        rank: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank must be > 0, got {rank}")
        self.base = base
        self.in_features = int(base.in_features)
        self.out_features = int(base.out_features)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / float(rank)
        self.dropout = nn.Dropout(p=float(dropout)) if dropout > 0.0 else nn.Identity()

        # Freeze base weights
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        dev = base.weight.device
        dt = base.weight.dtype
        self.lora_A = nn.Parameter(torch.empty((self.rank, self.in_features), device=dev, dtype=dt))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, self.rank), device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        # Compute low-rank update in input dtype (clean BF16/FP32 autocast)
        a_w = self.lora_A.to(dtype=x.dtype)
        b_w = self.lora_B.to(dtype=x.dtype)
        delta = F.linear(F.linear(self.dropout(x), a_w), b_w)
        return out + delta * self.scaling

    @torch.no_grad()
    def merged_weight(
        self,
        base_w: Optional[torch.Tensor] = None,
        lora_a: Optional[torch.Tensor] = None,
        lora_b: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        w = self.base.weight if base_w is None else base_w
        a = self.lora_A if lora_a is None else lora_a
        b = self.lora_B if lora_b is None else lora_b
        return (w.detach().float() + (b.detach().float() @ a.detach().float()) * self.scaling).to(w.dtype)

    @torch.no_grad()
    def to_merged_linear(self) -> nn.Linear:
        lin = nn.Linear(
            self.in_features,
            self.out_features,
            bias=(self.base.bias is not None),
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        lin.weight.copy_(self.merged_weight())
        if self.base.bias is not None and lin.bias is not None:
            lin.bias.copy_(self.base.bias.detach())
        return lin


def inject_vit_lora(
    model: SurfaceModel,
    *,
    rank: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.0,
    target_suffixes: Tuple[str, ...] = ("qkv", "proj", "w12", "w3", "fc1", "fc2"),
) -> List[str]:
    """Inject `LoRALinear` onto all Linear layers inside `model.backbone.blocks`.

    Works identically for real 10-layer DINOvol ViT blocks AND `_DummyBackbone`
    (`blocks[i]` is directly an `nn.Linear`). Returns list of wrapped module names.
    """
    blocks = model.backbone.blocks
    wrapped: List[str] = []

    for blk_idx in range(len(blocks)):
        blk = blocks[blk_idx]
        # Handle _DummyBackbone where each block IS an nn.Linear directly
        if isinstance(blk, nn.Linear):
            blocks[blk_idx] = LoRALinear(blk, rank=rank, alpha=alpha, dropout=dropout)
            wrapped.append(f"backbone.blocks.{blk_idx}")
            continue

        # Standard ViT block: traverse named children recursively
        def _wrap_rec(parent: nn.Module, prefix: str) -> None:
            for cname, child in list(parent.named_children()):
                full = f"{prefix}.{cname}"
                if isinstance(child, LoRALinear):
                    continue
                if isinstance(child, nn.Linear):
                    if not target_suffixes or cname in target_suffixes:
                        setattr(parent, cname, LoRALinear(child, rank=rank, alpha=alpha, dropout=dropout))
                        wrapped.append(full)
                else:
                    _wrap_rec(child, full)

        _wrap_rec(blk, f"backbone.blocks.{blk_idx}")

    return wrapped


def merge_lora_state_dict(
    model: SurfaceModel,
    state_dict: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, torch.Tensor]:
    """Build a standard vanilla `SurfaceModel` state_dict with all LoRA adapters folded in.

    Zero `*.lora_A`, `*.lora_B`, or `*.base.*` keys remain in the returned dict!
    """
    src = model.state_dict() if state_dict is None else state_dict
    lora_modules: Dict[str, LoRALinear] = {
        name: mod for name, mod in model.named_modules() if isinstance(mod, LoRALinear)
    }
    if not lora_modules:
        return {k: v.detach().float().cpu().contiguous() for k, v in src.items()}

    out: Dict[str, torch.Tensor] = {}
    consumed_prefixes = tuple(f"{n}." for n in lora_modules.keys())

    # Copy all non-LoRA parameters/buffers verbatim
    for k, v in src.items():
        if any(k.startswith(pref) for pref in consumed_prefixes):
            continue
        out[k] = v.detach().float().cpu().contiguous()

    # Fold each LoRALinear into `<name>.weight` (and optional `<name>.bias`)
    for name, mod in lora_modules.items():
        bw = src[f"{name}.base.weight"]
        la = src[f"{name}.lora_A"]
        lb = src[f"{name}.lora_B"]
        merged_w = mod.merged_weight(bw, la, lb)
        out[f"{name}.weight"] = merged_w.detach().float().cpu().contiguous()
        bkey = f"{name}.base.bias"
        if bkey in src:
            out[f"{name}.bias"] = src[bkey].detach().float().cpu().contiguous()

    return out


def strip_and_merge_lora_inplace(model: SurfaceModel) -> int:
    """Replace every `LoRALinear` in `model.backbone.blocks` with its merged `nn.Linear`."""
    blocks = model.backbone.blocks
    count = 0
    for blk_idx in range(len(blocks)):
        blk = blocks[blk_idx]
        if isinstance(blk, LoRALinear):
            blocks[blk_idx] = blk.to_merged_linear()
            count += 1
            continue

        def _unwrap_rec(parent: nn.Module) -> None:
            nonlocal count
            for cname, child in list(parent.named_children()):
                if isinstance(child, LoRALinear):
                    setattr(parent, cname, child.to_merged_linear())
                    count += 1
                else:
                    _unwrap_rec(child)

        _unwrap_rec(blk)
    return count


# ---------------------------------------------------------------------------
# channels_last_3d Decoder Acceleration (Hopper NDHWC 3D Convs)
# ---------------------------------------------------------------------------


def enable_decoder_channels_last_3d(model: SurfaceModel) -> None:
    """Convert `model.decoder` Conv3d/ConvTranspose3d weights to `channels_last_3d` (NDHWC).

    Wraps `model.decoder.forward` so inputs enter in `channels_last_3d` while outputs
    remain standard float32 tensors with identical shape/semantics.
    """
    model.decoder.to(memory_format=torch.channels_last_3d)
    orig_forward = model.decoder.forward

    def _cl3d_forward(
        ct_norm: torch.Tensor,
        tokens: torch.Tensor,
        skips: Sequence[torch.Tensor],
        mid_tokens: Optional[torch.Tensor] = None,
        *,
        return_aux: bool = False,
    ):
        ct_cl = ct_norm.contiguous(memory_format=torch.channels_last_3d)
        tok_cl = tokens.contiguous(memory_format=torch.channels_last_3d)
        sk_cl = [s.contiguous(memory_format=torch.channels_last_3d) for s in skips]
        mid_cl = (
            mid_tokens.contiguous(memory_format=torch.channels_last_3d)
            if mid_tokens is not None
            else None
        )
        return orig_forward(ct_cl, tok_cl, sk_cl, mid_cl, return_aux=return_aux)

    model.decoder.forward = _cl3d_forward  # type: ignore[method-assign]


# ---------------------------------------------------------------------------
# RAM-Resident Patch Bank (Zero Disk I/O During Micro-Finetune Steps!)
# ---------------------------------------------------------------------------


@dataclass
class PatchSample:
    ct: np.ndarray              # (128, 128, 128) uint8
    target: np.ndarray          # (128, 128, 128) uint8
    surface: np.ndarray         # (128, 128, 128) uint8
    code: np.ndarray            # (128, 128, 128) uint8
    normal: np.ndarray          # (3, 128, 128, 128) int8  (nx, ny, nz)
    curv: np.ndarray            # (128, 128, 128) uint8
    inst_id: np.ndarray         # (64, 64, 64) uint8
    adj_pairs: np.ndarray       # (M, 2) uint8
    ignore_mask: Optional[np.ndarray]  # (128, 128, 128) uint8 or None
    sample_weight: float
    scroll: str
    path: str


def _load_one_npz(path: Path) -> Optional[PatchSample]:
    try:
        with np.load(path, allow_pickle=False) as item:
            if "ct" in item:
                ct = np.ascontiguousarray(item["ct"], dtype=np.uint8)
            elif "ct_src" in item:
                ct_src = item["ct_src"]
                ct = np.ascontiguousarray(
                    ct_src[SRC_HALO : SRC_HALO + SIDE, SRC_HALO : SRC_HALO + SIDE, SRC_HALO : SRC_HALO + SIDE],
                    dtype=np.uint8,
                )
            else:
                return None

            target = np.ascontiguousarray(item["target"], dtype=np.uint8)
            surface = (
                np.ascontiguousarray(item["surface"], dtype=np.uint8)
                if "surface" in item
                else target.copy()
            )
            code = np.ascontiguousarray(item["code"], dtype=np.uint8)
            normal = np.ascontiguousarray(item["normal"], dtype=np.int8)
            curv = (
                np.ascontiguousarray(item["curv"], dtype=np.uint8)
                if "curv" in item
                else np.zeros_like(target, dtype=np.uint8)
            )
            inst_id = np.ascontiguousarray(item["inst_id"], dtype=np.uint8)
            adj_pairs = (
                np.ascontiguousarray(item["adj_pairs"], dtype=np.uint8)
                if "adj_pairs" in item
                else np.zeros((0, 2), dtype=np.uint8)
            )
            ignore_mask = (
                np.ascontiguousarray(item["ignore_mask"], dtype=np.uint8)
                if "ignore_mask" in item
                else None
            )
            sample_weight = float(item["sample_weight"]) if "sample_weight" in item else 1.0
            scroll = str(item["scroll"]) if "scroll" in item else "unknown"
            return PatchSample(
                ct=ct,
                target=target,
                surface=surface,
                code=code,
                normal=normal,
                curv=curv,
                inst_id=inst_id,
                adj_pairs=adj_pairs,
                ignore_mask=ignore_mask,
                sample_weight=sample_weight,
                scroll=scroll,
                path=str(path),
            )
    except Exception:
        return None


def discover_npz_paths(dirs_or_files: Sequence[Path]) -> List[Path]:
    out: List[Path] = []
    for p in dirs_or_files:
        p = Path(p)
        if p.is_file() and p.suffix == ".npz":
            out.append(p)
        elif p.is_dir():
            out.extend(sorted(f for f in p.glob("*.npz") if not f.name.endswith(".tmp.npz")))
    return out


class RAMPatchBank:
    """Preloaded host-RAM bank supporting exact target/anchor replay mixing."""

    def __init__(
        self,
        target_paths: Sequence[Path],
        anchor_paths: Sequence[Path] = (),
        *,
        max_targets: int = 0,
        max_anchors: int = 512,
        load_workers: int = 8,
        seed: int = 42,
    ) -> None:
        rng = np.random.default_rng(seed)
        t_list = list(target_paths)
        a_list = list(anchor_paths)

        if max_targets > 0 and len(t_list) > max_targets:
            idx = rng.choice(len(t_list), size=max_targets, replace=False)
            t_list = [t_list[int(i)] for i in sorted(idx)]

        if max_anchors > 0 and len(a_list) > max_anchors:
            # Stratified evenly spaced subsample across sorted filenames (preserves scroll diversity!)
            idx = np.linspace(0, len(a_list) - 1, max_anchors, dtype=int)
            a_list = [a_list[int(i)] for i in idx]

        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=max(1, int(load_workers))) as ex:
            self.targets: List[PatchSample] = [s for s in ex.map(_load_one_npz, t_list) if s is not None]
            self.anchors: List[PatchSample] = (
                [s for s in ex.map(_load_one_npz, a_list) if s is not None] if a_list else []
            )
        self.load_sec = time.perf_counter() - t0
        if not self.targets and not self.anchors:
            raise RuntimeError("RAMPatchBank loaded 0 valid .npz patches!")
        self.has_ignore = any(s.ignore_mask is not None for s in self.targets) or any(
            s.ignore_mask is not None for s in self.anchors
        )

    def sample_batch_indices(
        self,
        batch_size: int,
        *,
        replay_ratio: float,
        rng: np.random.Generator,
    ) -> Tuple[List[PatchSample], int, int]:
        """Return `(samples, n_target, n_anchor)` honoring `replay_ratio`."""
        if not self.anchors:
            n_anc = 0
            n_tgt = batch_size
        elif not self.targets:
            n_anc = batch_size
            n_tgt = 0
        else:
            n_anc = int(round(batch_size * float(replay_ratio)))
            n_anc = max(0, min(batch_size, n_anc))
            n_tgt = batch_size - n_anc

        chosen: List[PatchSample] = []
        if n_tgt > 0:
            t_idx = rng.integers(0, len(self.targets), size=n_tgt)
            chosen.extend(self.targets[int(i)] for i in t_idx)
        if n_anc > 0:
            a_idx = rng.integers(0, len(self.anchors), size=n_anc)
            chosen.extend(self.anchors[int(i)] for i in a_idx)
        return chosen, n_tgt, n_anc

    def collate_to_device(
        self,
        samples: Sequence[PatchSample],
        device: torch.device,
    ) -> Dict[str, Any]:
        ct = torch.from_numpy(np.stack([s.ct for s in samples], axis=0))
        target = torch.from_numpy(np.stack([s.target for s in samples], axis=0))
        surface = torch.from_numpy(np.stack([s.surface for s in samples], axis=0))
        code = torch.from_numpy(np.stack([s.code for s in samples], axis=0))
        normal = torch.from_numpy(np.stack([s.normal for s in samples], axis=0))
        curv = torch.from_numpy(np.stack([s.curv for s in samples], axis=0))
        inst_id = torch.from_numpy(np.stack([s.inst_id for s in samples], axis=0))
        adj_pairs = [s.adj_pairs for s in samples]
        weights = torch.tensor([s.sample_weight for s in samples], dtype=torch.float32)

        ignore_mask = None
        if any(s.ignore_mask is not None for s in samples):
            im_list = [
                s.ignore_mask if s.ignore_mask is not None else np.zeros_like(s.ct, dtype=np.uint8)
                for s in samples
            ]
            ignore_mask = torch.from_numpy(np.stack(im_list, axis=0))

        nb = device.type == "cuda"
        batch = {
            "ct": ct.to(device, non_blocking=nb),
            "target": target.to(device, non_blocking=nb),
            "surface": surface.to(device, non_blocking=nb),
            "code": code.to(device, non_blocking=nb),
            "normal": normal.to(device, non_blocking=nb),
            "curv": curv.to(device, non_blocking=nb),
            "inst_id": inst_id.to(device, non_blocking=nb),
            "adj_pairs": adj_pairs,
            "sample_weight": weights.to(device, non_blocking=nb),
            "ignore_mask": ignore_mask.to(device, non_blocking=nb) if ignore_mask is not None else None,
        }
        return batch


# ---------------------------------------------------------------------------
# Fast GPU-Side Exact 3D Equivariant Augmentation (Zero CPU Bottleneck!)
# ---------------------------------------------------------------------------


def apply_gpu_3d_augment(
    batch: Dict[str, Any],
    *,
    rng: np.random.Generator,
    intensity_jitter: bool = True,
) -> Dict[str, Any]:
    """Apply exact 3D flips + 90-deg XY rotation (with normal equivariance) + CT jitter on GPU.

    Matches `surface_model.targets.apply_3d_geometric_augment` coordinate & normal conventions:
      - Volume axes: `(B, Z, Y, X)` for scalars, `(B, 3, Z, Y, X)` for `normal` with channels `(nx, ny, nz)`.
      - Flip Z (dim 1): negates `nz` (channel 2).
      - Flip Y (dim 2): negates `ny` (channel 1).
      - Flip X (dim 3): negates `nx` (channel 0).
      - `rot90(k, dims=(2, 3))` in (Y, X) plane matches `np.rot90(..., k, axes=(1, 2))`:
        each k=1 step maps `(ny, nx) -> (nx, -ny)` i.e. `nx' = ny, ny' = -nx`.
    """
    ct = batch["ct"]
    target = batch["target"]
    surface = batch["surface"]
    code = batch["code"]
    normal = batch["normal"].clone()
    curv = batch["curv"]
    inst_id = batch["inst_id"]
    ignore_mask = batch["ignore_mask"]

    # Apply per-batch random 3D flip + XY 90-deg rotation (fast vectorized GPU ops)
    flip_dims: List[int] = []
    # Axis mapping: dim 1 = Z (normal ch 2), dim 2 = Y (normal ch 1), dim 3 = X (normal ch 0)
    for spatial_dim, nrm_ch in ((1, 2), (2, 1), (3, 0)):
        if rng.random() < 0.5:
            flip_dims.append(spatial_dim)
            # int8 safe negation: clamp -128 -> -127 before negating
            normal[:, nrm_ch] = -normal[:, nrm_ch].clamp(min=-127)

    if flip_dims:
        ct = torch.flip(ct, dims=flip_dims)
        target = torch.flip(target, dims=flip_dims)
        surface = torch.flip(surface, dims=flip_dims)
        code = torch.flip(code, dims=flip_dims)
        curv = torch.flip(curv, dims=flip_dims)
        inst_id = torch.flip(inst_id, dims=flip_dims)
        normal = torch.flip(normal, dims=[d + 1 for d in flip_dims])
        if ignore_mask is not None:
            ignore_mask = torch.flip(ignore_mask, dims=flip_dims)

    rot_k = int(rng.integers(0, 4))
    if rot_k > 0:
        ct = torch.rot90(ct, k=rot_k, dims=(2, 3))
        target = torch.rot90(target, k=rot_k, dims=(2, 3))
        surface = torch.rot90(surface, k=rot_k, dims=(2, 3))
        code = torch.rot90(code, k=rot_k, dims=(2, 3))
        curv = torch.rot90(curv, k=rot_k, dims=(2, 3))
        inst_id = torch.rot90(inst_id, k=rot_k, dims=(2, 3))
        normal = torch.rot90(normal, k=rot_k, dims=(3, 4))
        if ignore_mask is not None:
            ignore_mask = torch.rot90(ignore_mask, k=rot_k, dims=(2, 3))

        # Exact equivariance for np.rot90(arr, k=1, axes=(Y, X)): (new_y, new_x) = (W-1-x, y)
        # So tangent/normal components transform as: nx' = -ny, ny' = nx?
        # Wait: let's match `surface_model/targets.py::apply_3d_geometric_augment` EXACTLY!
        # For k=1: out[y', x'] = in[x', W-1-y'] => dy' = -dx, dx' = +dy => (nx', ny') = (ny, -nx)
        for _ in range(rot_k):
            nx = normal[:, 0].clone()
            ny = normal[:, 1].clone()
            normal[:, 0] = ny
            normal[:, 1] = -nx.clamp(min=-127)

    if intensity_jitter and rng.random() < 0.5:
        ctf = ct.float()
        gamma = float(rng.uniform(0.82, 1.22))
        gain = float(rng.uniform(0.86, 1.14))
        noise_std = float(rng.uniform(0.0, 5.5))
        ctf = 255.0 * torch.pow((ctf / 255.0).clamp(0.0, 1.0), gamma)
        ctf = ctf * gain
        if noise_std > 0.0:
            ctf = ctf + torch.randn_like(ctf) * noise_std
        ct = ctf.round().clamp_(0.0, 255.0).to(torch.uint8)

    return {
        "ct": ct.contiguous(),
        "target": target.contiguous(),
        "surface": surface.contiguous(),
        "code": code.contiguous(),
        "normal": normal.contiguous(),
        "curv": curv.contiguous(),
        "inst_id": inst_id.contiguous(),
        "adj_pairs": batch["adj_pairs"],
        "sample_weight": batch["sample_weight"],
        "ignore_mask": ignore_mask.contiguous() if ignore_mask is not None else None,
    }


# ---------------------------------------------------------------------------
# Ignore-Mask-Aware Joint Loss (100% Parity with `surface_model_loss` when None)
# ---------------------------------------------------------------------------


def micro_finetune_loss(
    outputs: Dict[str, torch.Tensor],
    *,
    target_u8: torch.Tensor,
    surface_u8: torch.Tensor,
    code_u8: torch.Tensor,
    normal_i8: torch.Tensor,
    curv_u8: torch.Tensor,
    inst_id_u8: torch.Tensor,
    adj_pairs_batch: Sequence[np.ndarray | torch.Tensor],
    ignore_mask_u8: Optional[torch.Tensor] = None,
    sample_weights: Optional[torch.Tensor] = None,
    separation_weight: float = 10.0,
    background_weight: float = 0.05,
    bend_boost: float = 1.5,
    dice_weight: float = 0.20,
    surface_weight: float = 0.25,
    normal_weight: float = 0.50,
    embed_weight: float = 0.25,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute joint band + surface + normal + 2-vx discriminative loss with `ignore_mask`."""
    device = outputs["band"].device
    band_logits = outputs["band"][:, 0].float()
    normal_pred = outputs["normal"].float()
    embed_2vx = outputs["embed"].float()
    surface_logits = outputs["surface"][:, 0].float()

    target = target_u8.float() / 255.0
    surface = surface_u8.float() / 255.0
    code = code_u8.long()
    curv = curv_u8.float() / 255.0
    inst_id = inst_id_u8

    # Strictly mask out ignored voxels (unlabeled/filtered wraps) across ALL 4 tasks!
    if ignore_mask_u8 is not None:
        ign = ignore_mask_u8 > 0
        code = torch.where(ign, torch.zeros_like(code), code)
        ign_half = F.max_pool3d(ign.float().unsqueeze(1), kernel_size=2, stride=2)[:, 0] > 0.5
        inst_id = torch.where(ign_half, torch.full_like(inst_id, IGNORE_INST_ID), inst_id)

    sw = (
        sample_weights.float().view(-1, 1, 1, 1).to(device)
        if sample_weights is not None
        else torch.ones((band_logits.shape[0], 1, 1, 1), device=device, dtype=torch.float32)
    )

    code_w = torch.tensor([0.0, 1.0, separation_weight, background_weight], device=device, dtype=torch.float32)
    w = code_w[code] * sw
    bend_mult = 1.0 + bend_boost * curv
    is_surf_zone = (code == 1) | (code == 2)
    w_band = torch.where(is_surf_zone, w * bend_mult, w)

    bce_map = F.binary_cross_entropy_with_logits(band_logits, target, reduction="none")
    l_bce = (bce_map * w_band).sum() / w_band.sum().clamp(min=1.0)

    sup = (code > 0).float()
    prob = torch.sigmoid(band_logits) * sup
    tgt_bin = (target >= 0.5).float() * sup
    inter = (prob * tgt_bin).sum(dim=(1, 2, 3))
    denom = prob.sum(dim=(1, 2, 3)) + tgt_bin.sum(dim=(1, 2, 3))
    dice_per = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)
    sw_1d = sw.view(-1)
    l_dice = (dice_per * sw_1d).sum() / sw_1d.sum().clamp(min=1.0)
    l_band = l_bce + dice_weight * l_dice

    w_surf = torch.where(is_surf_zone, bend_mult * sw, torch.where(code == 3, background_weight * sw, torch.zeros_like(sw)))
    l_surface = (
        F.binary_cross_entropy_with_logits(surface_logits, surface, reduction="none") * w_surf
    ).sum() / w_surf.sum().clamp(min=1.0)

    n_gt = normal_i8.float() / 127.0
    n_len = n_gt.norm(dim=1)
    valid_n = (n_len > 0.5) & (code > 0)
    if valid_n.any():
        n_gt_unit = n_gt / n_len.clamp(min=1e-6).unsqueeze(1)
        dot = (normal_pred * n_gt_unit).sum(dim=1).abs().clamp(0.0, 1.0)
        nw = torch.where(valid_n, bend_mult * sw, torch.zeros_like(sw))
        l_normal = ((1.0 - dot * dot) * nw).sum() / nw.sum().clamp(min=1.0)
    else:
        l_normal = band_logits.new_zeros(())

    l_embed, emb_stats = discriminative_loss(embed_2vx, inst_id, adj_pairs_batch)

    total = l_band + surface_weight * l_surface + normal_weight * l_normal + embed_weight * l_embed
    return total, {
        "loss": float(total.detach().item()),
        "l_band": float(l_band.detach().item()),
        "l_bce": float(l_bce.detach().item()),
        "l_dice": float(l_dice.detach().item()),
        "l_surface": float(l_surface.detach().item()),
        "l_normal": float(l_normal.detach().item()),
        "l_embed": emb_stats["l_embed"],
        "l_var": emb_stats["l_var"],
        "l_dist": emb_stats["l_dist"],
    }


@torch.inference_mode()
def evaluate_ram_bank(
    model: SurfaceModel,
    samples: Sequence[PatchSample],
    device: torch.device,
    *,
    batch_size: int = 16,
    use_bf16: bool = True,
) -> Dict[str, float]:
    model.eval()
    acc = ValidationAccumulator()
    bank = RAMPatchBank.__new__(RAMPatchBank)
    for i in range(0, len(samples), batch_size):
        sub = samples[i : i + batch_size]
        b = bank.collate_to_device(sub, device)
        if use_bf16 and device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                band_l, norm_p, emb = model.forward_fused(b["ct"])
        else:
            band_l, norm_p, emb = model.forward_fused(b["ct"])
        acc.update(
            band_l,
            norm_p,
            emb,
            target_u8=b["target"],
            code_u8=b["code"],
            normal_i8=b["normal"],
            inst_id_u8=b["inst_id"],
            adj_pairs_batch=b["adj_pairs"],
        )
    return acc.summary()


# ---------------------------------------------------------------------------
# Main Sub-90-Second Warm-Start Micro-Finetune Engine
# ---------------------------------------------------------------------------


def run_micro_finetune(
    *,
    checkpoint: Path,
    target_dirs: Sequence[Path],
    out_dir: Path,
    anchor_dirs: Sequence[Path] = (),
    val_dirs: Sequence[Path] = (),
    mode: str = "upper4",  # "upper4" (Mode A) | "lora" (Mode B)
    steps: int = 150,
    batch_size: int = 12,
    replay_ratio: float = 0.50,
    lr_decoder: float = 2.0e-4,
    lr_backbone: float = 6.0e-5,
    lr_lora: float = 3.0e-4,
    llrd: float = 0.85,
    weight_decay: float = 1e-4,
    lora_rank: int = 16,
    lora_alpha: float = 32.0,
    lora_dropout: float = 0.0,
    ema_decay: float = 0.985,
    max_targets: int = 0,
    max_anchors: int = 512,
    max_val: int = 128,
    load_workers: int = 8,
    channels_last_3d: bool = True,
    compile_model: bool = False,
    grad_checkpointing: bool = False,
    no_bf16: bool = False,
    no_augment: bool = False,
    seed: int = 42,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    dinovol_path: Optional[str] = None,
    base_checkpoint: Optional[str] = None,
    inductor_cache_dir: Optional[str] = DEFAULT_INDUCTOR_CACHE,
    log_every: int = 25,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run ultra-fast warm-start micro-finetuning and emit a fused-compatible checkpoint."""
    t_wall0 = time.perf_counter()
    if mode not in ("upper4", "lora"):
        raise ValueError(f"Unsupported mode={mode!r}; expected 'upper4' or 'lora'")

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.set_float32_matmul_precision("high")

    if compile_model and inductor_cache_dir:
        os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(inductor_cache_dir))
        Path(os.environ["TORCHINDUCTOR_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)

    # 1. Preload RAM-resident patch bank
    target_paths = discover_npz_paths(target_dirs)
    anchor_paths = discover_npz_paths(anchor_dirs) if anchor_dirs else []
    bank = RAMPatchBank(
        target_paths,
        anchor_paths,
        max_targets=max_targets,
        max_anchors=max_anchors,
        load_workers=load_workers,
        seed=seed,
    )

    val_samples: List[PatchSample] = []
    if val_dirs:
        v_paths = discover_npz_paths(val_dirs)
        if max_val > 0 and len(v_paths) > max_val:
            idx = np.linspace(0, len(v_paths) - 1, max_val, dtype=int)
            v_paths = [v_paths[int(i)] for i in idx]
        with ThreadPoolExecutor(max_workers=max(1, load_workers)) as ex:
            val_samples = [s for s in ex.map(_load_one_npz, v_paths) if s is not None]

    # 2. Load warm-start SurfaceModel checkpoint
    t_load0 = time.perf_counter()
    model = load_surface_model(
        checkpoint,
        base_checkpoint=base_checkpoint,
        dinovol_path=dinovol_path,
        device=dev,
    )
    if grad_checkpointing and not model.cfg.use_dummy_backbone:
        model.backbone.grad_checkpointing = True
        try:
            from torch.nn.attention import SDPBackend

            for blk in model.backbone.blocks:
                if hasattr(blk, "attn") and hasattr(blk.attn, "attention_priority"):
                    blk.attn.attention_priority = [SDPBackend.FLASH_ATTENTION]
        except Exception:
            pass

    if channels_last_3d and dev.type == "cuda":
        enable_decoder_channels_last_3d(model)

    # 3. Configure Mode A (upper4) or Mode B (ViT LoRA + unfrozen decoder)
    lora_wrapped: List[str] = []
    if mode == "upper4":
        model.set_backbone_trainable("upper4")
        param_groups = model.build_param_groups(
            lr_decoder=lr_decoder,
            lr_backbone=lr_backbone,
            llrd=llrd,
            weight_decay=weight_decay,
        )
    else:
        model.set_backbone_trainable("frozen")
        lora_wrapped = inject_vit_lora(
            model,
            rank=lora_rank,
            alpha=lora_alpha,
            dropout=lora_dropout,
        )
        # Keep decoder trainable + LoRA params trainable
        dec_groups = model.build_param_groups(
            lr_decoder=lr_decoder,
            lr_backbone=0.0,
            llrd=1.0,
            weight_decay=weight_decay,
        )
        lora_params = [
            p for n, p in model.named_parameters() if p.requires_grad and ("lora_A" in n or "lora_B" in n)
        ]
        # Filter out lora params from dec_groups (already filtered since name starts with backbone.)
        dec_only = []
        lora_set = {id(p) for p in lora_params}
        for g in dec_groups:
            kept = [p for p in g["params"] if id(p) not in lora_set]
            if kept:
                dec_only.append({"params": kept, "lr": g["lr"], "weight_decay": g["weight_decay"]})
        param_groups = dec_only + [{"params": lora_params, "lr": lr_lora, "weight_decay": 0.0}]

    trainable_params = [p for g in param_groups for p in g["params"]]
    n_total = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in trainable_params)
    t_load_s = time.perf_counter() - t_load0

    # Baseline val before micro-finetuning
    val_before = (
        evaluate_ram_bank(model, val_samples, dev, batch_size=max(4, batch_size), use_bf16=not no_bf16)
        if val_samples
        else None
    )

    if verbose:
        print(
            f"[micro-ft] mode={mode} steps={steps} bs={batch_size} replay={replay_ratio:.2f} "
            f"targets={len(bank.targets)} anchors={len(bank.anchors)} (ram_load={bank.load_sec:.1f}s) | "
            f"trainable={n_train/1e6:.2f}M/{n_total/1e6:.2f}M (lora_layers={len(lora_wrapped)}) "
            f"cl3d={channels_last_3d and dev.type=='cuda'} compile={compile_model} device={dev}",
            flush=True,
        )

    # 4. Optional torch.compile on forward_train (emulate_precision_casts=True for exact BF16 parity)
    train_fn = model.forward_train
    if compile_model and dev.type == "cuda":
        try:
            import torch._inductor.config as inductor_cfg

            inductor_cfg.emulate_precision_casts = True
        except Exception:
            pass
        train_fn = torch.compile(model.forward_train, mode="default", dynamic=False)

    adam_kwargs: Dict[str, Any] = {"betas": (0.9, 0.98)}
    if dev.type == "cuda":
        adam_kwargs["fused"] = True
    try:
        optimizer = torch.optim.AdamW(param_groups, **adam_kwargs)
    except Exception:
        optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.98))

    warmup = max(5, min(20, steps // 8))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: min(1.0, (s + 1) / float(warmup))
        * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, s / float(max(steps, 1)))))),
    )

    # GPU-resident EMA over ONLY trainable parameters (frozen params copied once at export -> zero overhead!)
    trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}
    ema_trainable = {
        n: p.detach().clone() for n, p in model.named_parameters() if n in trainable_names
    }

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    t_train0 = time.perf_counter()
    step_history: List[Dict[str, float]] = []
    log_buf: List[Dict[str, float]] = []
    first_step_s = 0.0

    for step in range(1, steps + 1):
        t_s0 = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)

        chosen, _nt, _na = bank.sample_batch_indices(batch_size, replay_ratio=replay_ratio, rng=rng)
        batch = bank.collate_to_device(chosen, dev)
        if not no_augment:
            batch = apply_gpu_3d_augment(batch, rng=rng, intensity_jitter=True)

        if not no_bf16 and dev.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                outputs = train_fn(batch["ct"])
        else:
            outputs = train_fn(batch["ct"])

        loss, stats = micro_finetune_loss(
            outputs,
            target_u8=batch["target"],
            surface_u8=batch["surface"],
            code_u8=batch["code"],
            normal_i8=batch["normal"],
            curv_u8=batch["curv"],
            inst_id_u8=batch["inst_id"],
            adj_pairs_batch=batch["adj_pairs"],
            ignore_mask_u8=batch["ignore_mask"],
            sample_weights=batch["sample_weight"],
        )

        if torch.isfinite(loss):
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            scheduler.step()

            decay = min(float(ema_decay), (1.0 + step) / (5.0 + step))
            with torch.no_grad():
                for n, p in model.named_parameters():
                    if n in ema_trainable:
                        ema_trainable[n].lerp_(p.detach(), 1.0 - decay)

            log_buf.append(stats)

        if step == 1:
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            first_step_s = time.perf_counter() - t_s0

        if step % log_every == 0 or step == steps:
            if log_buf:
                mean_s = {k: float(np.mean([d[k] for d in log_buf])) for k in log_buf[0]}
                log_buf.clear()
                el = time.perf_counter() - t_train0
                steady_s = (el - first_step_s) / max(step - 1, 1) if step > 1 else first_step_s
                vram_gb = (
                    torch.cuda.max_memory_allocated(dev) / (1024 ** 3) if dev.type == "cuda" else 0.0
                )
                step_history.append({"step": step, **mean_s, "elapsed_s": round(el, 2)})
                if verbose:
                    print(
                        f"[micro-ft] step {step:4d}/{steps} | loss={mean_s['loss']:.4f} "
                        f"(band={mean_s['l_band']:.3f} surf={mean_s['l_surface']:.3f} "
                        f"nrm={mean_s['l_normal']:.3f} emb={mean_s['l_embed']:.3f}) | "
                        f"el={el:.1f}s steady={steady_s:.3f}s/st vram={vram_gb:.1f}GB",
                        flush=True,
                    )

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t_train_s = time.perf_counter() - t_train0
    peak_vram_gb = torch.cuda.max_memory_allocated(dev) / (1024 ** 3) if dev.type == "cuda" else 0.0

    # 5. Assemble full EMA state, merge LoRA cleanly if Mode B, evaluate & save fused-compatible checkpoint!
    full_ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    for n, v in ema_trainable.items():
        full_ema_state[n] = v.detach().clone()

    merged_clean_state = merge_lora_state_dict(model, full_ema_state)

    # Evaluate post-finetune EMA on val split if provided
    val_after = None
    if val_samples:
        if mode == "lora":
            strip_and_merge_lora_inplace(model)
        model.load_state_dict(merged_clean_state, strict=True)
        val_after = evaluate_ram_bank(
            model, val_samples, dev, batch_size=max(4, batch_size), use_bf16=not no_bf16
        )

    ckpt_path = out_dir / f"surface_model_micro_{mode}_ema.pt"
    summary: Dict[str, Any] = {
        "schema_version": 1,
        "mode": mode,
        "base_checkpoint": str(checkpoint),
        "output_checkpoint": str(ckpt_path),
        "steps": int(steps),
        "batch_size": int(batch_size),
        "replay_ratio": float(replay_ratio),
        "n_targets": len(bank.targets),
        "n_anchors": len(bank.anchors),
        "lora_rank": int(lora_rank) if mode == "lora" else 0,
        "lora_alpha": float(lora_alpha) if mode == "lora" else 0.0,
        "lora_layers_merged": len(lora_wrapped),
        "trainable_params": int(n_train),
        "total_params": int(n_total),
        "channels_last_3d": bool(channels_last_3d and dev.type == "cuda"),
        "compiled": bool(compile_model and dev.type == "cuda"),
        "ram_load_sec": round(bank.load_sec, 2),
        "model_load_sec": round(t_load_s, 2),
        "first_step_sec": round(first_step_s, 2),
        "train_sec": round(t_train_s, 2),
        "steady_sec_per_step": round((t_train_s - first_step_s) / max(steps - 1, 1), 4) if steps > 1 else round(first_step_s, 4),
        "wall_sec": round(time.perf_counter() - t_wall0, 2),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "val_before": val_before,
        "val_after": val_after,
        "history": step_history,
    }

    payload = {
        "model_type": "surface_model",
        "schema_version": 1,
        "embed_dim": int(model.cfg.embed_dim),
        "config": model.cfg.to_dict(),
        "ema_state": merged_clean_state,
        "meta": summary,
    }
    tmp_ckpt = ckpt_path.with_suffix(".pt.tmp")
    torch.save(payload, str(tmp_ckpt))
    os.replace(tmp_ckpt, ckpt_path)

    summary["wall_sec"] = round(time.perf_counter() - t_wall0, 2)
    (out_dir / "micro_finetune_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if verbose:
        print(
            f"[micro-ft] DONE ({mode}) in {summary['wall_sec']:.1f}s "
            f"(train={summary['train_sec']:.1f}s, steady={summary['steady_sec_per_step']:.3f}s/st, "
            f"vram={summary['peak_vram_gb']:.1f}GB) -> {ckpt_path}",
            flush=True,
        )
    return summary


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True, help="Warm-start surface_model .pt checkpoint")
    p.add_argument("--target-dir", type=Path, action="append", required=True, help="Targeted .npz dir or file (repeatable)")
    p.add_argument("--anchor-dir", type=Path, action="append", default=None, help="ATLAS-15k anchor .npz dir (repeatable)")
    p.add_argument("--val-dir", type=Path, action="append", default=None, help="Optional fast val .npz dir")
    p.add_argument("--out", type=Path, required=True, help="Output directory for checkpoint & summary JSON")
    p.add_argument("--mode", choices=("upper4", "lora"), default="upper4", help="Mode A (upper4) or Mode B (lora)")
    p.add_argument("--steps", type=int, default=150, help="Optimization steps (default: 150)")
    p.add_argument("--batch-size", type=int, default=6, help="Micro-finetune batch size (default: 6; ~55-65 GiB on GH200)")
    p.add_argument("--replay-ratio", type=float, default=0.50, help="Fraction of anchor patches per batch (default: 0.50)")
    p.add_argument("--lr-decoder", type=float, default=2.0e-4)
    p.add_argument("--lr-backbone", type=float, default=6.0e-5)
    p.add_argument("--lr-lora", type=float, default=3.0e-4)
    p.add_argument("--llrd", type=float, default=0.85)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lora-alpha", type=float, default=32.0)
    p.add_argument("--lora-dropout", type=float, default=0.0)
    p.add_argument("--ema-decay", type=float, default=0.985)
    p.add_argument("--max-targets", type=int, default=0, help="Optional cap on target patches loaded in RAM (0=all)")
    p.add_argument("--max-anchors", type=int, default=512, help="Cap on anchor patches preloaded in RAM (default: 512)")
    p.add_argument("--max-val", type=int, default=128)
    p.add_argument("--load-workers", type=int, default=8)
    p.add_argument("--no-channels-last-3d", action="store_true")
    p.add_argument("--compile", action="store_true", help="Enable torch.compile(emulate_precision_casts=True)")
    p.add_argument("--no-grad-ckpt", action="store_true", help="Disable ViT gradient checkpointing (default: enabled for safe GH200 VRAM)")
    p.add_argument("--grad-ckpt", action="store_true", help="Explicitly enable ViT gradient checkpointing (default ON)")
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dinovol-path", default=None)
    p.add_argument("--base-checkpoint", default=None)
    p.add_argument("--inductor-cache-dir", default=DEFAULT_INDUCTOR_CACHE)
    p.add_argument("--log-every", type=int, default=25)
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    args = parse_args(argv)
    run_micro_finetune(
        checkpoint=args.checkpoint,
        target_dirs=args.target_dir,
        anchor_dirs=args.anchor_dir or (),
        val_dirs=args.val_dir or (),
        out_dir=args.out,
        mode=args.mode,
        steps=args.steps,
        batch_size=args.batch_size,
        replay_ratio=args.replay_ratio,
        lr_decoder=args.lr_decoder,
        lr_backbone=args.lr_backbone,
        lr_lora=args.lr_lora,
        llrd=args.llrd,
        weight_decay=args.weight_decay,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        ema_decay=args.ema_decay,
        max_targets=args.max_targets,
        max_anchors=args.max_anchors,
        max_val=args.max_val,
        load_workers=args.load_workers,
        channels_last_3d=not args.no_channels_last_3d,
        compile_model=args.compile,
        grad_checkpointing=not args.no_grad_ckpt,
        no_bf16=args.no_bf16,
        no_augment=args.no_augment,
        seed=args.seed,
        device=args.device,
        dinovol_path=args.dinovol_path,
        base_checkpoint=args.base_checkpoint,
        inductor_cache_dir=args.inductor_cache_dir,
        log_every=args.log_every,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
