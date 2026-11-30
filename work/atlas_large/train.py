#!/usr/bin/env python3
"""Train Atlas-Large (Full DINOvol ViT + Wide 3D Decoder + Joint 2-vx Sheet Embedding) on ATLAS-15k.

100% clean Round-1 GT-only training:
- STRICTLY NO pseudo-labeling and NO self-training!
- STRICT zero-leakage verification on startup against `split_audit.json` and exclusion boxes.
- On-the-fly monotone void-first geometric compression (`SheetCompaction`) deforming CT & GT
  surface points + covariant normals + 2-vx sheet instances identically.
- Exact 3D flips + XY 90-deg rotations (with normal equivariance) + intensity jitter.
- Two-phase schedule: Phase A (frozen backbone warmup) -> Phase B (full backbone + decoder LLRD),
  BF16 autocast, backbone gradient checkpointing, cosine LR schedule, EMA weights.
- Evaluates EVERY eval checkpoint on held-out PHerc0211 (`val_pherc0211`) + cross-scroll val
  (`val_pherc0257`, `val_pherc0358`), logging `band_dice`, `band_bce`, `normal_deg`,
  `embed_roc_auc`, and `embed_sep_ratio`.
- Includes `--eval-baseline` mode to score `atlas-mini-h` + `embed2vx_best.pt` on the exact same
  held-out validation sets for apples-to-apples verification.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .compression import SheetCompaction, estimate_sheet_normal_zyx, sample_compression_factors
from .losses import ValidationAccumulator, atlas_large_loss
from .model import AtlasLarge, AtlasLargeConfig, load_atlas_large
from .prepare_dataset import (
    DEFAULT_EXCLUDE_BBOXES,
    DEFAULT_VAL_BBOXES,
    DEFAULT_VAL_SCROLLS,
    SRC_HALO,
    SRC_SIDE,
    ExclusionBox,
    window_overlaps_exclusion,
)
from .targets import MARGIN, SIDE, apply_3d_geometric_augment, rasterize_all_targets


class AtlasLargeDataset(Dataset):
    """Cached ATLAS-15k dataset with on-the-fly GT-preserving void-first compression & 3D augmentations."""

    def __init__(
        self,
        paths: Sequence[Path],
        *,
        augment: bool = False,
        p_compress: float = 0.50,
    ) -> None:
        self.paths = list(paths)
        self.augment = augment
        self.p_compress = float(p_compress) if augment else 0.0

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        path = self.paths[idx]
        with np.load(path, allow_pickle=False) as item:
            has_src = "ct_src" in item
            scroll = str(item["scroll"])
            if not self.augment or not has_src:
                ct = (
                    item["ct"].copy()
                    if "ct" in item
                    else item["ct_src"][SRC_HALO : SRC_HALO + SIDE, SRC_HALO : SRC_HALO + SIDE, SRC_HALO : SRC_HALO + SIDE].copy()
                )
                target = item["target"].copy()
                surface = item["surface"].copy()
                code = item["code"].copy()
                normal = item["normal"].copy()
                curv = item["curv"].copy()
                inst_id = item["inst_id"].copy()
                adj_pairs = item["adj_pairs"].copy()
            else:
                rng = np.random.default_rng()
                material, void, kind = sample_compression_factors(rng, p_compress=self.p_compress)
                used_compressed = False
                if kind != "native" and "pts_zyx_f16" in item and len(item["pts_zyx_f16"]) >= 64:
                    ct_src = item["ct_src"]
                    pts_src = item["pts_zyx_f16"].astype(np.float32)
                    nrm_src = item["pts_nrm_i8"].astype(np.float32) / 127.0
                    sid_src = item["pts_sid_u8"]
                    try:
                        n_est, _ = estimate_sheet_normal_zyx(
                            ct_src, gt_normals_xyz=nrm_src, gt_pts_zyx=pts_src
                        )
                        warp = SheetCompaction(ct_src, n_est, material, void)
                        ct_w, inside = warp.warp_ct(ct_src, out_side=SIDE, antialias=True)
                        pts_w, nrm_w, kept = warp.warp_points_and_normals(
                            pts_src, nrm_src, out_side=SIDE, margin=MARGIN
                        )
                        if inside.mean() >= 0.75 and len(pts_w) >= 64 and nrm_w is not None:
                            sid_w = sid_src[kept]
                            targs = rasterize_all_targets(ct_w, pts_w, nrm_w, sid_w, inside_mask=inside)
                            if (targs["code"] > 0).sum() >= 512:
                                ct = ct_w
                                target = targs["target"]
                                surface = targs["surface"]
                                code = targs["code"]
                                normal = targs["normal"]
                                curv = targs["curv"]
                                inst_id = targs["inst_id"]
                                adj_pairs = targs["adj_pairs"]
                                used_compressed = True
                    except Exception:
                        used_compressed = False

                if not used_compressed:
                    ct = item["ct_src"][SRC_HALO : SRC_HALO + SIDE, SRC_HALO : SRC_HALO + SIDE, SRC_HALO : SRC_HALO + SIDE].copy()
                    target = item["target"].copy()
                    surface = item["surface"].copy()
                    code = item["code"].copy()
                    normal = item["normal"].copy()
                    curv = item["curv"].copy()
                    inst_id = item["inst_id"].copy()
                    adj_pairs = item["adj_pairs"].copy()

        if self.augment:
            rng = np.random.default_rng()
            flips = (bool(rng.random() < 0.5), bool(rng.random() < 0.5), bool(rng.random() < 0.5))
            rot_k = int(rng.integers(0, 4))
            ct, target, surface, code, normal, curv, inst_id = apply_3d_geometric_augment(
                ct, target, surface, code, normal, curv, inst_id,
                flip_axes=flips,
                rot_k_xy=rot_k,
            )
            # CT intensity & mild noise augmentation (matches AtlasMiniH + embed2vx)
            if rng.random() < 0.5:
                ctf = ct.astype(np.float32)
                ctf = 255.0 * np.power(np.clip(ctf / 255.0, 0.0, 1.0), rng.uniform(0.80, 1.25))
                ctf = ctf * rng.uniform(0.85, 1.15) + rng.normal(0.0, rng.uniform(0.0, 6.0), ctf.shape)
                ct = np.clip(np.rint(ctf), 0.0, 255.0).astype(np.uint8)

        return (
            torch.from_numpy(np.ascontiguousarray(ct)),
            torch.from_numpy(np.ascontiguousarray(target)),
            torch.from_numpy(np.ascontiguousarray(surface)),
            torch.from_numpy(np.ascontiguousarray(code)),
            torch.from_numpy(np.ascontiguousarray(normal)),
            torch.from_numpy(np.ascontiguousarray(curv)),
            torch.from_numpy(np.ascontiguousarray(inst_id)),
            adj_pairs,
            scroll,
        )


def collate_atlas(batch):
    return (
        torch.stack([b[0] for b in batch], dim=0),
        torch.stack([b[1] for b in batch], dim=0),
        torch.stack([b[2] for b in batch], dim=0),
        torch.stack([b[3] for b in batch], dim=0),
        torch.stack([b[4] for b in batch], dim=0),
        torch.stack([b[5] for b in batch], dim=0),
        torch.stack([b[6] for b in batch], dim=0),
        [b[7] for b in batch],
        [b[8] for b in batch],
    )


def verify_train_dir_zero_leakage(
    train_paths: Sequence[Path],
    val_scrolls: Sequence[str],
    exclusions: Sequence[ExclusionBox],
    val_bboxes: Sequence[ExclusionBox],
) -> None:
    """Independently verify EVERY .npz filename in train/ has zero scroll or spatial leakage."""
    val_set = set(val_scrolls)
    all_forbidden = list(exclusions) + list(val_bboxes)
    for p in train_paths:
        # Filename format: <scroll>_<lx:05d>_<ly:05d>_<lz:05d>.npz
        stem = p.stem
        parts = stem.rsplit("_", 3)
        if len(parts) != 4:
            continue
        scroll = parts[0]
        low_xyz = (int(parts[1]), int(parts[2]), int(parts[3]))
        if scroll in val_set:
            raise AssertionError(f"LEAKAGE DETECTED in train/: {p.name} belongs to val scroll {scroll}!")
        if window_overlaps_exclusion(scroll, low_xyz, all_forbidden, src_side=SRC_SIDE):
            raise AssertionError(
                f"SPATIAL LEAKAGE DETECTED in train/: {p.name} overlaps held-out calibration/val box + guard!"
            )


@torch.inference_mode()
def evaluate_model(
    model: torch.nn.Module,
    val_loaders: Dict[str, DataLoader],
    device: torch.device,
    *,
    use_bf16: bool = True,
    is_legacy_embed_model: bool = False,
) -> Dict[str, Dict[str, float]]:
    model.eval()
    results: Dict[str, Dict[str, float]] = {}
    for name, loader in val_loaders.items():
        acc = ValidationAccumulator()
        for ct, target, _surface, code, normal, _curv, inst_id, adj_pairs, _scrolls in loader:
            ct_d = ct.to(device, non_blocking=True)
            if use_bf16 and device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    if is_legacy_embed_model:
                        emb, band_l, norm_p = model(ct_d, return_base=True)
                    else:
                        band_l, norm_p, emb = model.forward_fused(ct_d)
            else:
                if is_legacy_embed_model:
                    emb, band_l, norm_p = model(ct_d, return_base=True)
                else:
                    band_l, norm_p, emb = model.forward_fused(ct_d)
            acc.update(
                band_l,
                norm_p,
                emb,
                target_u8=target,
                code_u8=code,
                normal_i8=normal,
                inst_id_u8=inst_id,
                adj_pairs_batch=adj_pairs,
            )
        results[name] = acc.summary()
    return results


def eval_legacy_baseline(
    val_loaders: Dict[str, DataLoader],
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, Dict[str, float]]:
    """Evaluate unmodified `atlas-mini-h` + `embed2vx_best.pt` on the exact same val splits."""
    s1b_dir = str(Path(__file__).resolve().parent.parent / "stage1b_embed")
    if s1b_dir not in sys.path:
        sys.path.insert(0, s1b_dir)
    from model_embed import load_atlas_embed_model

    legacy = load_atlas_embed_model(
        atlas_repo=args.atlas_repo,
        dinovol_path=args.dinovol_path,
        weights_path=args.mini_weights,
        base_checkpoint=args.base_checkpoint,
        head_checkpoint=args.embed_checkpoint,
        device=device,
    ).eval()
    res = evaluate_model(
        legacy, val_loaders, device, use_bf16=not args.no_bf16, is_legacy_embed_model=True
    )
    del legacy
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res


def _format_val_line(tag: str, rep: Dict[str, Dict[str, float]]) -> str:
    chunks = []
    for k, m in rep.items():
        chunks.append(
            f"{k}[dice={m['band_dice']:.4f} bce={m['band_bce']:.4f} ctr={m['centre_recall']:.3f} "
            f"nrm={m['normal_deg']:.2f}deg auc={m['embed_roc_auc']:.4f} sep={m['embed_sep_ratio']:.2f}x]"
        )
    return f"{tag} | " + " | ".join(chunks)


def _infinite_batches(loader: DataLoader):
    while True:
        yield from loader


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--base-checkpoint",
        default="/home/ubuntu/qual-reverse-eng/weights/dinovol-781k/g256_compass_qknorm_checkpoint_step_781000.pt",
    )
    p.add_argument("--dinovol-path", default="/home/ubuntu/qual-reverse-eng/repos/atlas-mini-h/villa/dinovol")
    p.add_argument("--atlas-repo", default="/home/ubuntu/qual-reverse-eng/repos/atlas-mini-h")
    p.add_argument("--mini-weights", default="/home/ubuntu/qual-reverse-eng/weights/atlas-mini-h/atlas-mini-h.safetensors")
    p.add_argument("--embed-checkpoint", default="/home/ubuntu/qual-reverse-eng/runs/embed2vx_model/embed2vx_best.pt")

    # Zero-leakage verification config
    p.add_argument("--val-scrolls", default=",".join(DEFAULT_VAL_SCROLLS))
    p.add_argument("--exclude-bbox", action="append", default=None)
    p.add_argument("--val-bbox", action="append", default=None)

    # Architecture
    p.add_argument("--widths", type=int, nargs=4, default=[256, 160, 96, 48])
    p.add_argument("--embed-dim", type=int, default=16)
    p.add_argument("--embed-hidden", type=int, default=128)
    p.add_argument("--use-dummy-backbone", action="store_true")

    # Training schedule (~2.5-3.5h on GH200 at bs=6, accum=2 -> eff_bs=12, 9000 steps = 108k patches!)
    p.add_argument("--frozen-steps", type=int, default=1500)
    p.add_argument("--unfrozen-steps", type=int, default=7500)
    p.add_argument("--batch-size", type=int, default=6)
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--lr-frozen", type=float, default=1.5e-3)
    p.add_argument("--lr-decoder", type=float, default=5.0e-4)
    p.add_argument("--lr-backbone", type=float, default=1.5e-4)
    p.add_argument("--llrd", type=float, default=0.85)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--p-compress", type=float, default=0.50)
    p.add_argument("--separation-weight", type=float, default=10.0)
    p.add_argument("--background-weight", type=float, default=0.05)
    p.add_argument("--bend-boost", type=float, default=1.5)
    p.add_argument("--dice-weight", type=float, default=0.20)
    p.add_argument("--surface-weight", type=float, default=0.25)
    p.add_argument("--normal-weight", type=float, default=0.50)
    p.add_argument("--embed-weight", type=float, default=0.25)
    p.add_argument("--ema-decay", type=float, default=0.998)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--max-val-secondary", type=int, default=250, help="Cap non-primary val splits for fast evals")
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--no-grad-ckpt", action="store_true")
    p.add_argument("--eval-baseline", action="store_true", help="Score atlas-mini-h + embed2vx_best before training")
    p.add_argument("--resume", type=Path, default=None, help="Optional checkpoint to resume from")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    train_paths = sorted(p for p in (args.data_dir / "train").glob("*.npz") if not p.name.endswith(".tmp.npz"))
    if not train_paths:
        raise RuntimeError(f"No training .npz files found under {args.data_dir / 'train'}")

    val_scrolls = [s.strip() for s in args.val_scrolls.split(",") if s.strip()]
    excl_specs = DEFAULT_EXCLUDE_BBOXES if args.exclude_bbox is None else args.exclude_bbox
    valb_specs = DEFAULT_VAL_BBOXES if args.val_bbox is None else args.val_bbox
    exclusions = [ExclusionBox.parse(s) for s in excl_specs]
    val_bboxes = [ExclusionBox.parse(s) for s in valb_specs]

    # Hard zero-leakage gate BEFORE touching GPU!
    verify_train_dir_zero_leakage(train_paths, val_scrolls, exclusions, val_bboxes)
    print(f"[train] Zero-leakage verified on {len(train_paths)} training windows!", flush=True)

    # Discover all val_* directories (prioritizing val_pherc0211 at 100% full coverage)
    val_loaders: Dict[str, DataLoader] = {}
    device = torch.device(args.device)
    for vd in sorted(args.data_dir.glob("val_*")):
        if not vd.is_dir():
            continue
        vpaths = sorted(p for p in vd.glob("*.npz") if not p.name.endswith(".tmp.npz"))
        if not vpaths:
            continue
        if vd.name != "val_pherc0211" and args.max_val_secondary > 0 and len(vpaths) > args.max_val_secondary:
            # Deterministic evenly-spaced subsample across scroll Z/Y/X
            idx_sub = np.linspace(0, len(vpaths) - 1, args.max_val_secondary, dtype=int)
            vpaths = [vpaths[int(i)] for i in idx_sub]
        val_loaders[vd.name] = DataLoader(
            AtlasLargeDataset(vpaths, augment=False),
            batch_size=max(1, args.batch_size * 2),
            shuffle=False,
            num_workers=max(1, min(6, args.workers)),
            pin_memory=(device.type == "cuda"),
            collate_fn=collate_atlas,
        )
        print(f"[train] Val split {vd.name}: {len(vpaths)} windows", flush=True)

    if not val_loaders:
        raise RuntimeError(f"No val_* splits found under {args.data_dir}")

    primary_val = "val_pherc0211" if "val_pherc0211" in val_loaders else next(iter(val_loaders.keys()))
    print(f"[train] Primary model selection split: {primary_val}", flush=True)

    baseline_report = None
    if args.eval_baseline and not args.use_dummy_backbone:
        print("[train] Evaluating legacy baseline (atlas-mini-h + embed2vx_best.pt) on held-out val splits...", flush=True)
        baseline_report = eval_legacy_baseline(val_loaders, args, device)
        print(_format_val_line("[BASELINE atlas-mini-h+embed2vx]", baseline_report), flush=True)
        (args.out / "baseline_eval.json").write_text(json.dumps(baseline_report, indent=2), encoding="utf-8")

    cfg = AtlasLargeConfig(
        widths=tuple(args.widths),
        embed_dim=args.embed_dim,
        embed_hidden=args.embed_hidden,
        use_dummy_backbone=args.use_dummy_backbone,
    )
    model = AtlasLarge(
        cfg,
        base_checkpoint=None if args.use_dummy_backbone else args.base_checkpoint,
        dinovol_path=args.dinovol_path,
        grad_checkpointing=(not args.no_grad_ckpt) and (not args.use_dummy_backbone),
        backbone_mode="frozen",
    ).to(device)

    if args.resume and args.resume.exists():
        ckpt = torch.load(str(args.resume), map_location="cpu", weights_only=False)
        state = ckpt.get("ema_state") or ckpt.get("model_state") or ckpt
        model.load_state_dict(state, strict=False)
        print(f"[train] Loaded weights from {args.resume}", flush=True)

    total_params = sum(p.numel() for p in model.parameters())
    dec_params = sum(p.numel() for p in model.decoder.parameters())
    print(
        f"[train] AtlasLarge initialized on {device} | total={total_params/1e6:.2f}M, "
        f"decoder+heads={dec_params/1e6:.2f}M, widths={cfg.widths}",
        flush=True,
    )

    train_loader = DataLoader(
        AtlasLargeDataset(train_paths, augment=True, p_compress=args.p_compress),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
        collate_fn=collate_atlas,
        persistent_workers=(args.workers > 0),
    )
    stream = _infinite_batches(train_loader)

    # Full-model EMA state (kept on GPU for zero-overhead updates; ~360 MB on 98 GB GH200!)
    ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    total_steps = args.frozen_steps + args.unfrozen_steps
    phases = []
    if args.frozen_steps > 0:
        phases.append(("frozen", args.frozen_steps, "frozen", args.lr_frozen, 0.0))
    if args.unfrozen_steps > 0:
        phases.append(("unfrozen_all", args.unfrozen_steps, "all", args.lr_decoder, args.lr_backbone))

    best_score = -1e9
    best_meta: Dict[str, object] = {}
    history: List[dict] = []
    global_step = 0
    t_wall0 = time.perf_counter()

    for phase_name, phase_steps, bb_mode, lr_dec, lr_bb in phases:
        model.set_backbone_trainable(bb_mode)
        param_groups = model.build_param_groups(
            lr_decoder=lr_dec,
            lr_backbone=lr_bb,
            llrd=args.llrd,
            weight_decay=args.weight_decay,
        )
        trainable_params = [p for g in param_groups for p in g["params"]]
        n_train_p = sum(p.numel() for p in trainable_params)
        print(
            f"[train] === Phase '{phase_name}': steps={phase_steps}, bb_mode={bb_mode}, "
            f"trainable={n_train_p/1e6:.2f}M, groups={len(param_groups)}, lr_dec={lr_dec}, lr_bb={lr_bb} ===",
            flush=True,
        )

        optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.98))
        warmup = min(300, max(20, phase_steps // 10))
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lambda s, ps=phase_steps, wu=warmup: min(1.0, (s + 1) / float(wu))
            * (0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, s / float(max(ps, 1)))))),
        )

        t_phase = time.perf_counter()
        log_buf: List[Dict[str, float]] = []

        for local_step in range(1, phase_steps + 1):
            global_step += 1
            model.train()
            optimizer.zero_grad(set_to_none=True)

            accum_stats: Dict[str, float] = {}
            valid_micro = 0
            for _ in range(args.accum):
                ct, target, surface, code, normal, curv, inst_id, adj_pairs, _ = next(stream)
                ct = ct.to(device, non_blocking=True)
                target = target.to(device, non_blocking=True)
                surface = surface.to(device, non_blocking=True)
                code = code.to(device, non_blocking=True)
                normal = normal.to(device, non_blocking=True)
                curv = curv.to(device, non_blocking=True)
                inst_id = inst_id.to(device, non_blocking=True)

                if not args.no_bf16 and device.type == "cuda":
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        outputs = model.forward_train(ct)
                else:
                    outputs = model.forward_train(ct)

                loss, stats = atlas_large_loss(
                    outputs,
                    target_u8=target,
                    surface_u8=surface,
                    code_u8=code,
                    normal_i8=normal,
                    curv_u8=curv,
                    inst_id_u8=inst_id,
                    adj_pairs_batch=adj_pairs,
                    separation_weight=args.separation_weight,
                    background_weight=args.background_weight,
                    bend_boost=args.bend_boost,
                    dice_weight=args.dice_weight,
                    surface_weight=args.surface_weight,
                    normal_weight=args.normal_weight,
                    embed_weight=args.embed_weight,
                )
                if torch.isfinite(loss):
                    (loss / float(args.accum)).backward()
                    valid_micro += 1
                    for k, v in stats.items():
                        accum_stats[k] = accum_stats.get(k, 0.0) + v

            if valid_micro > 0:
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                scheduler.step()

                # Update EMA smoothly
                decay = min(args.ema_decay, (1.0 + global_step) / (10.0 + global_step))
                with torch.no_grad():
                    cur_sd = model.state_dict()
                    for k, kept in ema_state.items():
                        if kept.is_floating_point():
                            kept.lerp_(cur_sd[k], 1.0 - decay)
                        else:
                            kept.copy_(cur_sd[k])

                log_buf.append({k: v / valid_micro for k, v in accum_stats.items()})

            if global_step % args.log_every == 0 or local_step == phase_steps:
                if log_buf:
                    mean_s = {k: float(np.mean([d[k] for d in log_buf])) for k in log_buf[0]}
                    log_buf.clear()
                    dt_p = time.perf_counter() - t_phase
                    s_per_step = dt_p / float(local_step)
                    eta_min = ((total_steps - global_step) * s_per_step) / 60.0
                    vram = (
                        torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                        if device.type == "cuda"
                        else 0.0
                    )
                    print(
                        f"[{time.strftime('%H:%M:%S')}] step {global_step:5d}/{total_steps} ({phase_name}) "
                        f"loss={mean_s['loss']:.4f} (band={mean_s['l_band']:.3f} surf={mean_s['l_surface']:.3f} "
                        f"nrm={mean_s['l_normal']:.3f} emb={mean_s['l_embed']:.3f}) "
                        f"| {s_per_step:.2f}s/st | vram={vram:.1f}GB | eta={eta_min:.1f}m",
                        flush=True,
                    )

            if global_step % args.eval_every == 0 or local_step == phase_steps or global_step == total_steps:
                raw_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                model.load_state_dict(ema_state, strict=True)
                val_rep = evaluate_model(model, val_loaders, device, use_bf16=not args.no_bf16)
                print(_format_val_line(f"[EVAL step {global_step:5d}]", val_rep), flush=True)

                rec = {
                    "step": global_step,
                    "phase": phase_name,
                    "elapsed_min": (time.perf_counter() - t_wall0) / 60.0,
                    "val": val_rep,
                    "baseline": baseline_report,
                }
                history.append(rec)
                (args.out / "metrics.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

                score = val_rep[primary_val]["composite"]
                if score > best_score:
                    best_score = score
                    best_meta = rec
                    model.save_checkpoint(args.out / "atlas_large_r1_ema.pt", ema_state=ema_state, meta=rec)
                    (args.out / "best.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
                    print(
                        f"[train] *** NEW BEST ({primary_val} composite={score:.4f}, "
                        f"dice={val_rep[primary_val]['band_dice']:.4f}, "
                        f"nrm={val_rep[primary_val]['normal_deg']:.2f}deg, "
                        f"auc={val_rep[primary_val]['embed_roc_auc']:.4f}) -> saved atlas_large_r1_ema.pt ***",
                        flush=True,
                    )

                model.save_checkpoint(args.out / "atlas_large_r1_last.pt", ema_state=ema_state, meta=rec)
                model.load_state_dict(raw_state, strict=True)

    print(
        f"[train] DONE in {(time.perf_counter() - t_wall0)/60:.1f} min | best {primary_val}: "
        f"{json.dumps(best_meta.get('val', {}).get(primary_val, {}))}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
