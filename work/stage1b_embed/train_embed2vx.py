#!/usr/bin/env python3
"""Train the 2-vx Discriminative Sheet-Instance Embedding Head on cached ATLAS-15k windows.

Runs on GH200 in BF16 (~20-35 min for 3,600 windows) on top of frozen `AtlasMiniH`.
Logs held-out `PHerc0257` & overall val metrics every epoch:
  - `same_sheet_dist` (p50 / p90)
  - `adj_sheet_dist` (p10 / p50)
  - separation ratio `d_adj_p50 / d_same_p50`
  - pairwise same-vs-adjacent ROC-AUC
Saves best EMA checkpoint (`embed2vx_best.pt`) and a 3D PCA-RGB rainbow sheet render
on a held-out `PHerc0257` multi-sheet window (reproducing Qual's `detect_individual_sheets.png`).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from constants import DEFAULT_EMBED_DIM, IGNORE_INST_ID
from model_embed import SurfaceEmbed2vx, discriminative_loss, load_surface_embed_model


class Embed2vxWindowDataset(Dataset):
    """Cached 128^3 CT + 64^3 (2-vx) instance-ID window dataset with exact 3D augmentations."""

    def __init__(self, paths: List[Path], *, augment: bool = False) -> None:
        self.paths = list(paths)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        with np.load(self.paths[idx], allow_pickle=False) as item:
            ct = item["ct"].copy()
            inst = item["inst_id"].copy()
            adj = item["adj_pairs"].copy()
            scroll = str(item["scroll"])

        if self.augment:
            rng = np.random.default_rng()
            # 3D axis flips (CT and 2-vx inst_id flip identically — preserves exact 2x alignment!)
            for axis in range(3):
                if rng.random() < 0.5:
                    ct = np.flip(ct, axis=axis)
                    inst = np.flip(inst, axis=axis)
            # Random 90-degree rotation in XY plane (keeps Z as scroll axis, exact 2x alignment!)
            k_rot = int(rng.integers(0, 4))
            if k_rot:
                ct = np.rot90(ct, k=k_rot, axes=(1, 2))
                inst = np.rot90(inst, k=k_rot, axes=(1, 2))
            # Mild CT intensity jitter matching AtlasMiniH training (preserves uint8 range)
            if rng.random() < 0.5:
                ctf = ct.astype(np.float32)
                ctf = 255.0 * np.power(np.clip(ctf / 255.0, 0.0, 1.0), rng.uniform(0.85, 1.2))
                ctf = ctf * rng.uniform(0.9, 1.1) + rng.normal(0.0, rng.uniform(0.0, 5.0), ctf.shape)
                ct = np.clip(np.rint(ctf), 0.0, 255.0).astype(np.uint8)

        return (
            torch.from_numpy(np.ascontiguousarray(ct)),
            torch.from_numpy(np.ascontiguousarray(inst)),
            adj,
            scroll,
        )


def collate_windows(batch):
    cts = torch.stack([b[0] for b in batch], dim=0)
    insts = torch.stack([b[1] for b in batch], dim=0)
    adjs = [b[2] for b in batch]
    scrolls = [b[3] for b in batch]
    return cts, insts, adjs, scrolls


def compute_roc_auc(pos_dists: np.ndarray, neg_dists: np.ndarray) -> float:
    """Exact Mann-Whitney ROC-AUC where smaller distance = positive (same-sheet)."""
    if pos_dists.size == 0 or neg_dists.size == 0:
        return 0.0
    # Subsample symmetrically if huge so evaluation is instant
    rng = np.random.default_rng(0)
    max_n = 50_000
    if pos_dists.size > max_n:
        pos_dists = rng.choice(pos_dists, size=max_n, replace=False)
    if neg_dists.size > max_n:
        neg_dists = rng.choice(neg_dists, size=max_n, replace=False)
    scores = np.concatenate([-pos_dists, -neg_dists])
    labels = np.concatenate([np.ones(pos_dists.size, dtype=np.int32), np.zeros(neg_dists.size, dtype=np.int32)])
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
    n_pos = float(pos_dists.size)
    n_neg = float(neg_dists.size)
    sum_pos_ranks = ranks[labels == 1].sum()
    return float((sum_pos_ranks - n_pos * (n_pos + 1.0) * 0.5) / (n_pos * n_neg))


@torch.inference_mode()
def evaluate_validation(
    model: SurfaceEmbed2vx,
    val_loader: DataLoader,
    device: torch.device,
    *,
    use_bf16: bool = True,
    target_scroll: str = "PHerc0257",
    render_out_png: Optional[Path] = None,
) -> Dict[str, dict]:
    """Evaluate same-sheet vs adjacent-sheet separation across all val scrolls & held-out PHerc0257."""
    model.eval()
    buckets = {
        "all": {"same": [], "adj": [], "loss": []},
        target_scroll: {"same": [], "adj": [], "loss": []},
    }
    best_vis = None  # (n_sheets, ct, inst, emb, scroll)
    rng = np.random.default_rng(123)

    for cts, insts, adjs, scrolls in val_loader:
        cts_d = cts.to(device, non_blocking=True)
        insts_d = insts.to(device, non_blocking=True)
        if use_bf16 and device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                emb = model(cts_d)
        else:
            emb = model(cts_d)
        loss, _ = discriminative_loss(emb, insts_d, adjs)
        loss_val = float(loss.item())
        emb_np = emb.float().cpu().numpy()  # (B, D, 64, 64, 64)
        inst_np = insts.numpy()
        ct_np = cts.numpy()

        for b in range(len(scrolls)):
            sc = scrolls[b]
            e = emb_np[b]
            lbl = inst_np[b]
            adj = adjs[b]
            uniq = [int(v) for v in np.unique(lbl) if 0 < v < IGNORE_INST_ID]
            if len(uniq) < 2:
                continue

            # Pick cleanest high-sheet-count PHerc0257 window for PCA-RGB rainbow render
            if render_out_png is not None and sc == target_scroll:
                if best_vis is None or len(uniq) > best_vis[0]:
                    best_vis = (len(uniq), ct_np[b], lbl, e, sc)

            # Sample pairs within each sheet (same-sheet) and between adjacent sheets
            sheet_pts: Dict[int, np.ndarray] = {}
            for sid in uniq:
                pts = e[:, lbl == sid].T  # (N_k, D)
                if len(pts) > 256:
                    pts = pts[rng.choice(len(pts), size=256, replace=False)]
                sheet_pts[sid] = pts

            same_d = []
            for pts in sheet_pts.values():
                if len(pts) >= 4:
                    p1 = pts[: len(pts) // 2]
                    p2 = pts[len(pts) // 2 : 2 * (len(pts) // 2)]
                    same_d.append(np.linalg.norm(p1 - p2, axis=1))

            adj_d = []
            pairs = [(int(a), int(b_id)) for a, b_id in adj] if len(adj) > 0 else [
                (uniq[i], uniq[j]) for i in range(len(uniq)) for j in range(i + 1, len(uniq))
            ]
            for a_id, b_id in pairs:
                pa, pb = sheet_pts.get(a_id), sheet_pts.get(b_id)
                if pa is not None and pb is not None:
                    m = min(len(pa), len(pb), 128)
                    adj_d.append(np.linalg.norm(pa[:m] - pb[:m], axis=1))

            same_arr = np.concatenate(same_d) if same_d else np.empty(0, dtype=np.float32)
            adj_arr = np.concatenate(adj_d) if adj_d else np.empty(0, dtype=np.float32)

            for key in ("all", sc):
                if key in buckets:
                    buckets[key]["loss"].append(loss_val)
                    if same_arr.size:
                        buckets[key]["same"].append(same_arr)
                    if adj_arr.size:
                        buckets[key]["adj"].append(adj_arr)

    report: Dict[str, dict] = {}
    for key, data in buckets.items():
        same_all = np.concatenate(data["same"]) if data["same"] else np.empty(0, dtype=np.float32)
        adj_all = np.concatenate(data["adj"]) if data["adj"] else np.empty(0, dtype=np.float32)
        if same_all.size and adj_all.size:
            s50, s90 = float(np.percentile(same_all, 50)), float(np.percentile(same_all, 90))
            a10, a50 = float(np.percentile(adj_all, 10)), float(np.percentile(adj_all, 50))
            report[key] = {
                "loss": float(np.mean(data["loss"])),
                "same_p50": s50,
                "same_p90": s90,
                "adj_p10": a10,
                "adj_p50": a50,
                "sep_ratio": a50 / max(s50, 1e-6),
                "roc_auc": compute_roc_auc(same_all, adj_all),
            }
        else:
            report[key] = {"loss": float("nan"), "roc_auc": 0.0, "sep_ratio": 0.0}

    if render_out_png is not None and best_vis is not None:
        _render_pca_rgb_preview(*best_vis, render_out_png)

    return report


def _render_pca_rgb_preview(
    n_sheets: int,
    ct_128: np.ndarray,
    inst_64: np.ndarray,
    emb_64: np.ndarray,
    scroll: str,
    out_png: Path,
) -> None:
    """Save 4-panel XY + XZ PCA-RGB sheet embedding visualization (Qual's detect_individual_sheets style)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Fit 3-component PCA on foreground labeled sheet voxels
    fg = (inst_64 > 0) & (inst_64 < IGNORE_INST_ID)
    e_fg = emb_64[:, fg].T  # (N, D)
    mu = e_fg.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(e_fg - mu, full_matrices=False)
    proj = (emb_64.reshape(emb_64.shape[0], -1).T - mu) @ vt[:3].T  # (64^3, 3)
    rgb = proj.reshape(64, 64, 64, 3)
    lo = np.percentile(rgb[fg], 2, axis=0)
    hi = np.percentile(rgb[fg], 98, axis=0)
    rgb = np.clip((rgb - lo) / np.maximum(hi - lo, 1e-6), 0.0, 1.0)
    rgb_masked = rgb * fg[..., None]

    # Pick slice with most labeled voxels
    z_best = int(np.argmax(fg.sum(axis=(1, 2))))
    y_best = int(np.argmax(fg.sum(axis=(0, 2))))

    ct_half = ct_128[::2, ::2, ::2].astype(np.float32)
    ct_norm = np.clip((ct_half - np.percentile(ct_half, 2)) / max(np.percentile(ct_half, 99) - np.percentile(ct_half, 2), 1.0), 0.0, 1.0)

    fig, axes = plt.subplots(2, 4, figsize=(18, 9), dpi=130)
    rows = [
        (ct_norm[z_best], inst_64[z_best], rgb_masked[z_best], rgb[z_best], f"XY z2={z_best}"),
        (ct_norm[:, y_best, :], inst_64[:, y_best, :], rgb_masked[:, y_best, :], rgb[:, y_best, :], f"XZ y2={y_best}"),
    ]
    for r, (c_img, gt_img, r_mask, r_full, tag) in enumerate(rows):
        axes[r, 0].imshow(c_img, cmap="gray", interpolation="nearest")
        axes[r, 0].set_title(f"{tag} CT (/2)")
        axes[r, 1].imshow(np.where(gt_img == IGNORE_INST_ID, 0, gt_img), cmap="tab20", interpolation="nearest")
        axes[r, 1].set_title(f"{tag} GT sheets ({n_sheets})")
        axes[r, 2].imshow(r_mask, interpolation="nearest")
        axes[r, 2].set_title(f"{tag} Embed PCA-RGB (on GT)")
        axes[r, 3].imshow(r_full, interpolation="nearest")
        axes[r, 3].set_title(f"{tag} Embed PCA-RGB (dense)")
        for c_i in range(4):
            axes[r, c_i].axis("off")

    fig.suptitle(f"Held-out {scroll} 2-vx Sheet Instance Embeddings ({n_sheets} sheets)", fontsize=13)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, required=True, help="Cached embed2vx_windows dir (train/ and val/)")
    p.add_argument("--out", type=Path, required=True, help="Output directory for checkpoints, metrics, renders")
    p.add_argument("--atlas-repo", default="/home/ubuntu/qual-reverse-eng/repos/atlas-mini-h")
    p.add_argument("--dinovol-path", default="/home/ubuntu/qual-reverse-eng/repos/atlas-mini-h/villa/dinovol")
    p.add_argument("--weights-path", default="/home/ubuntu/qual-reverse-eng/weights/atlas-mini-h/atlas-mini-h.safetensors")
    p.add_argument("--base-checkpoint", default="/home/ubuntu/qual-reverse-eng/weights/dinovol-781k/g256_compass_qknorm_checkpoint_step_781000.pt")
    p.add_argument("--embed-dim", type=int, default=DEFAULT_EMBED_DIM)
    p.add_argument("--hidden-ch", type=int, default=64)
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=12)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--delta-v", type=float, default=0.5)
    p.add_argument("--delta-d", type=float, default=1.5)
    p.add_argument("--adj-weight", type=float, default=3.0)
    p.add_argument("--reg-weight", type=float, default=0.001)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no-bf16", action="store_true")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    train_paths = sorted(p for p in (args.data_dir / "train").glob("*.npz") if not p.name.endswith(".tmp.npz"))
    val_paths = sorted(p for p in (args.data_dir / "val").glob("*.npz") if not p.name.endswith(".tmp.npz"))
    if not train_paths or not val_paths:
        raise RuntimeError(f"Expected non-empty train/ and val/ under {args.data_dir} (found {len(train_paths)}, {len(val_paths)})")

    # Verify zero scroll leakage between train and val filenames
    train_scrolls = {p.name.split("_")[0] for p in train_paths}
    val_scrolls = {p.name.split("_")[0] for p in val_paths}
    overlap = train_scrolls & val_scrolls
    assert not overlap, f"SCROLL LEAKAGE DETECTED between train and val: {overlap}"
    print(
        f"[train_embed2vx] train={len(train_paths)} ({len(train_scrolls)} scrolls), "
        f"val={len(val_paths)} ({sorted(val_scrolls)}), zero leakage verified.",
        flush=True,
    )

    device = torch.device(args.device)
    model = load_surface_embed_model(
        atlas_repo=args.atlas_repo,
        dinovol_path=args.dinovol_path,
        weights_path=args.weights_path,
        base_checkpoint=args.base_checkpoint,
        device=device,
        embed_dim=args.embed_dim,
        hidden_ch=args.hidden_ch,
    )
    n_trainable = sum(p.numel() for p in model.head.parameters())
    print(f"[train_embed2vx] Loaded SurfaceEmbed2vx on {device} (trainable head params={n_trainable:,})", flush=True)

    train_loader = DataLoader(
        Embed2vxWindowDataset(train_paths, augment=True),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
        collate_fn=collate_windows,
        persistent_workers=(args.workers > 0),
    )
    val_loader = DataLoader(
        Embed2vxWindowDataset(val_paths, augment=False),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=max(1, args.workers // 2),
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_windows,
    )

    optimizer = torch.optim.AdamW(model.head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.epochs * len(train_loader)
    warmup = max(20, min(200, total_steps // 10))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: min(1.0, (s + 1) / float(warmup)) * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, s / max(total_steps, 1))))),
    )
    ema = {k: v.detach().clone() for k, v in model.head.state_dict().items()}

    best_auc = -1.0
    step = 0
    history = []
    t_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_losses = []
        t_ep = time.perf_counter()

        for cts, insts, adjs, _ in train_loader:
            step += 1
            cts_d = cts.to(device, non_blocking=True)
            insts_d = insts.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            if not args.no_bf16 and device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    emb = model(cts_d)
            else:
                emb = model(cts_d)
            loss, stats = discriminative_loss(
                emb,
                insts_d,
                adjs,
                delta_v=args.delta_v,
                delta_d=args.delta_d,
                adj_weight=args.adj_weight,
                reg_weight=args.reg_weight,
            )
            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.head.parameters(), 2.0)
                optimizer.step()
                scheduler.step()
                decay = min(0.995, (1.0 + step) / (10.0 + step))
                with torch.no_grad():
                    cur_state = model.head.state_dict()
                    for k, kept in ema.items():
                        if kept.is_floating_point():
                            kept.lerp_(cur_state[k], 1.0 - decay)
                        else:
                            kept.copy_(cur_state[k])
                ep_losses.append(stats["loss"])

        # Swap EMA weights for validation
        raw_state = {k: v.detach().clone() for k, v in model.head.state_dict().items()}
        model.head.load_state_dict(ema, strict=True)
        render_path = args.out / f"pca_pherc0257_ep{epoch:02d}.png"
        val_report = evaluate_validation(
            model,
            val_loader,
            device,
            use_bf16=not args.no_bf16,
            target_scroll="PHerc0257",
            render_out_png=render_path,
        )
        p257 = val_report.get("PHerc0257", {})
        vall = val_report.get("all", {})
        score_auc = p257.get("roc_auc", 0.0) if p257.get("roc_auc", 0.0) > 0 else vall.get("roc_auc", 0.0)
        ep_sec = time.perf_counter() - t_ep
        print(
            f"[ep {epoch:02d}/{args.epochs}] train_loss={np.mean(ep_losses):.4f} ({ep_sec:.1f}s) | "
            f"VAL_ALL auc={vall.get('roc_auc', 0):.4f} sep={vall.get('sep_ratio', 0):.2f}x "
            f"(same p50={vall.get('same_p50', 0):.2f}/p90={vall.get('same_p90', 0):.2f}, adj p10={vall.get('adj_p10', 0):.2f}/p50={vall.get('adj_p50', 0):.2f}) | "
            f"PHerc0257 auc={p257.get('roc_auc', 0):.4f} sep={p257.get('sep_ratio', 0):.2f}x "
            f"(same={p257.get('same_p50', 0):.2f}, adj={p257.get('adj_p50', 0):.2f})",
            flush=True,
        )

        rec = {
            "epoch": epoch,
            "step": step,
            "train_loss": float(np.mean(ep_losses)) if ep_losses else float("nan"),
            "val": val_report,
            "elapsed_min": (time.perf_counter() - t_start) / 60.0,
        }
        history.append(rec)
        (args.out / "metrics.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

        if score_auc > best_auc:
            best_auc = score_auc
            model.save_head(args.out / "embed2vx_best.pt", extra_meta=rec)
            # Also copy best PCA preview to stable filename
            if render_path.exists():
                (args.out / "pca_pherc0257_best.png").write_bytes(render_path.read_bytes())

        model.save_head(args.out / "embed2vx_last.pt", extra_meta=rec)
        model.head.load_state_dict(raw_state, strict=True)

    print(f"[train_embed2vx] DONE in {(time.perf_counter() - t_start)/60:.1f} min | best_auc={best_auc:.4f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
