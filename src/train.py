import os
import sys
import math
import time
import json
import random
import argparse
from contextlib import nullcontext

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

# Allow running via `python src/train.py` from repo root
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.dataset import (
    CLASS_NAMES,
    HAM10000Dataset,
    build_transforms,
    compute_class_weights,
    load_splits,
    make_weighted_sampler,
)
from src.models import SUPPORTED_MODELS, build_model, build_optimizer_param_groups
from src.metrics import (
    compute_metrics,
    format_metrics_table,
    save_confusion_matrix_plot,
    save_metrics_json,
)


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_amp_context(device, use_amp=True):
    if not use_amp or device.type != "cuda":
        return nullcontext(), None
    # Prefer bf16 on RTX 30/40/50 series (Ampere+) for stability with ViT / PanDerm
    if torch.cuda.is_bf16_supported():
        return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16), None
    return torch.amp.autocast(device_type="cuda", dtype=torch.float16), torch.amp.GradScaler("cuda")


def make_cosine_warmup_scheduler(optimizer, warmup_steps, total_steps, min_lr_ratio=0.01):
    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def apply_tta_views(x, tta_mode="none"):
    """Dihedral test-time augmentation views (clinically valid for dermoscopy)."""
    if tta_mode == "none":
        return [x]
    views = [
        x,
        torch.flip(x, dims=[3]),            # horizontal flip
        torch.flip(x, dims=[2]),            # vertical flip
        torch.rot90(x, k=1, dims=[2, 3]),   # 90 deg
    ]
    if tta_mode == "8x":
        views.extend([
            torch.rot90(x, k=2, dims=[2, 3]),
            torch.rot90(x, k=3, dims=[2, 3]),
            torch.flip(torch.rot90(x, k=1, dims=[2, 3]), dims=[3]),
            torch.flip(torch.rot90(x, k=3, dims=[2, 3]), dims=[3]),
        ])
    return views


@torch.no_grad()
def evaluate(model, loader, device, use_amp=True, tta="none"):
    model.eval()
    amp_ctx, _ = get_amp_context(device, use_amp=use_amp)

    all_labels = []
    all_probs = []
    all_ids = []
    total_loss = 0.0
    n_samples = 0
    ce = nn.CrossEntropyLoss()

    for imgs, labels, img_ids in tqdm(loader, desc=f"Eval(tta={tta})", leave=False):
        imgs = imgs.to(device, non_blocking=True)
        labels_dev = labels.to(device, non_blocking=True)

        views = apply_tta_views(imgs, tta_mode=tta)
        prob_sum = None
        logits_first = None
        for idx_v, v in enumerate(views):
            with amp_ctx:
                logits = model(v)
            if idx_v == 0:
                logits_first = logits
            probs = torch.softmax(logits.float(), dim=1)
            prob_sum = probs if prob_sum is None else (prob_sum + probs)

        avg_probs = prob_sum / len(views)
        loss = ce(logits_first.float(), labels_dev)
        bs = imgs.size(0)
        total_loss += loss.item() * bs
        n_samples += bs

        all_labels.extend(labels.numpy().tolist())
        all_probs.append(avg_probs.cpu().numpy())
        all_ids.extend(list(img_ids))

    all_probs = np.concatenate(all_probs, axis=0)
    metrics = compute_metrics(all_labels, all_probs)
    metrics["loss"] = round(total_loss / max(n_samples, 1), 4)
    return metrics, all_labels, all_probs, all_ids


def train_one_epoch(
    model, loader, criterion, optimizer, scheduler, device,
    use_amp=True, grad_accum=1, max_grad_norm=1.0
):
    model.train()
    amp_ctx, scaler = get_amp_context(device, use_amp=use_amp)
    optimizer.zero_grad(set_to_none=True)

    total_loss = 0.0
    n_samples = 0
    pbar = tqdm(loader, desc="Train", leave=False)

    for step, (imgs, labels, _) in enumerate(pbar, start=1):
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with amp_ctx:
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss_scaled = loss / grad_accum

        if scaler is not None:
            scaler.scale(loss_scaled).backward()
        else:
            loss_scaled.backward()

        is_update_step = (step % grad_accum == 0) or (step == len(loader))
        if is_update_step:
            if scaler is not None:
                scaler.unscale_(optimizer)
                if max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                if max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if scheduler is not None:
                scheduler.step()

        bs = imgs.size(0)
        total_loss += loss.item() * bs
        n_samples += bs
        pbar.set_postfix(loss=f"{total_loss / n_samples:.4f}", lr=f"{optimizer.param_groups[0]['lr']:.2e}")

    return round(total_loss / max(n_samples, 1), 4)


def parse_args():
    default_data_dir = os.path.join(REPO_ROOT, "公开数据集", "HAM10000")
    p = argparse.ArgumentParser(description="HAM10000 7-class dermatology classifier training")

    # Data & output
    p.add_argument("--data-dir", type=str, default=default_data_dir, help="Path to HAM10000 folder containing images/ and cleaned/")
    p.add_argument("--output-dir", type=str, default=os.path.join(REPO_ROOT, "outputs"), help="Directory for checkpoints and logs")
    p.add_argument("--exp-name", type=str, default=None, help="Experiment subfolder name (default: model + timestamp)")
    p.add_argument("--fold", type=int, default=None, choices=[0, 1, 2, 3, 4], help="Optional 5-fold CV index; omit for 60/20/20 split")

    # Model
    p.add_argument("--model", type=str, default="convnext_small", choices=SUPPORTED_MODELS)
    p.add_argument("--pretrained-path", type=str, default=None, help="Local path to PanDerm .pth checkpoint")
    p.add_argument("--no-pretrained", action="store_true", help="Disable pretrained weights (for quick debug only)")
    p.add_argument("--linear-probe", action="store_true", help="Freeze backbone and train classification head only")
    p.add_argument("--grad-checkpointing", action="store_true", help="Enable gradient checkpointing (saves VRAM for ViT-Large)")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--drop-path", type=float, default=0.2)

    # Optimization (tuned defaults for 16 GB VRAM Windows GPU)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--grad-accum", type=int, default=2, help="Gradient accumulation steps (effective batch = batch_size * grad_accum)")
    p.add_argument("--lr", type=float, default=1e-4, help="Backbone learning rate")
    p.add_argument("--head-lr-mult", type=float, default=10.0, help="Classifier head LR multiplier")
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--warmup-epochs", type=int, default=3)
    p.add_argument("--label-smoothing", type=float, default=0.05)
    p.add_argument("--patience", type=int, default=10, help="Early stopping patience on selection metric (0 to disable)")
    p.add_argument("--select-metric", type=str, default="bacc_mf1", choices=["bacc_mf1", "bacc", "macro_f1", "weighted_f1"],
                   help="Validation metric for saving best.pt & early stopping (default: 0.5*BACC + 0.5*MacroF1)")

    # Imbalance handling
    p.add_argument("--imbalance-mode", type=str, default="sampler", choices=["sampler", "weighted_loss", "both", "none"],
                   help="sampler=WeightedRandomSampler (PanDerm style), weighted_loss=class-weighted CE")
    p.add_argument("--sampler-power", type=float, default=0.5, help="Inverse-frequency exponent for sampler (0.5=sqrt balanced, 1.0=full)")

    # Hardware / runtime
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--no-amp", action="store_true", help="Disable automatic mixed precision")
    p.add_argument("--tta", type=str, default="4x", choices=["none", "4x", "8x"], help="Test-time augmentation on final test eval")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--debug", action="store_true", help="Fast CPU/GPU smoke test (64 train / 32 val / 32 test, 1 epoch)")
    return p.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (not args.no_amp) and (device.type == "cuda")

    if args.debug:
        args.epochs = 1
        args.warmup_epochs = 0
        args.batch_size = min(args.batch_size, 16)
        args.grad_accum = 1
        args.num_workers = 0
        args.tta = "none"

    exp_name = args.exp_name or f"{args.model}_{time.strftime('%Y%m%d_%H%M%S')}"
    if args.fold is not None:
        exp_name += f"_fold{args.fold}"
    if args.debug:
        exp_name = f"debug_{exp_name}"
    run_dir = os.path.join(args.output_dir, exp_name)
    os.makedirs(run_dir, exist_ok=True)

    print(f"=== HAM10000 Training | exp={exp_name} ===", flush=True)
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else " (CPU)"), flush=True)
    print(f"AMP: {use_amp} | Model: {args.model} | ImgSize: {args.img_size} | EffBatch: {args.batch_size * args.grad_accum}", flush=True)

    # Save run config
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)

    # Load cleaned splits
    train_df, val_df, test_df = load_splits(args.data_dir, fold=args.fold)
    if args.debug:
        # Stratified-like small subset ensuring multiple classes appear
        train_df = train_df.groupby("dx", group_keys=False).head(10).head(64).reset_index(drop=True)
        val_df = val_df.groupby("dx", group_keys=False).head(5).head(32).reset_index(drop=True)
        test_df = test_df.groupby("dx", group_keys=False).head(5).head(32).reset_index(drop=True)
        print(f"[DEBUG MODE] Subset sizes: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}", flush=True)
    else:
        print(f"Dataset sizes: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}", flush=True)

    train_ds = HAM10000Dataset(train_df, args.data_dir, transform=build_transforms(args.img_size, is_train=True))
    val_ds = HAM10000Dataset(val_df, args.data_dir, transform=build_transforms(args.img_size, is_train=False))
    test_ds = HAM10000Dataset(test_df, args.data_dir, transform=build_transforms(args.img_size, is_train=False))

    use_sampler = args.imbalance_mode in ("sampler", "both")
    sampler = make_weighted_sampler(train_ds.labels, power=args.sampler_power) if use_sampler else None

    pin_mem = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=pin_mem,
        drop_last=len(train_ds) > args.batch_size,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_mem,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_mem,
    )

    # Build model
    model = build_model(
        model_name=args.model,
        num_classes=len(CLASS_NAMES),
        pretrained=(not args.no_pretrained),
        pretrained_path=args.pretrained_path,
        img_size=args.img_size,
        drop_path_rate=args.drop_path,
        grad_checkpointing=args.grad_checkpointing,
        linear_probe=args.linear_probe,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    print(f"Params: {total_params:.2f}M total | {trainable_params:.2f}M trainable", flush=True)

    # Loss function
    class_weights = None
    if args.imbalance_mode in ("weighted_loss", "both"):
        class_weights = compute_class_weights(train_ds.labels, num_classes=len(CLASS_NAMES), power=0.5).to(device)
        print(f"Class weights: {[round(float(w), 3) for w in class_weights]}", flush=True)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)

    # Optimizer & Cosine LR scheduler
    param_groups = build_optimizer_param_groups(
        model, lr=args.lr, weight_decay=args.weight_decay, head_lr_mult=args.head_lr_mult
    )
    optimizer = torch.optim.AdamW(param_groups)
    updates_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_steps = max(1, updates_per_epoch * args.epochs)
    warmup_steps = updates_per_epoch * args.warmup_epochs
    scheduler = make_cosine_warmup_scheduler(optimizer, warmup_steps=warmup_steps, total_steps=total_steps)

    # Training loop
    best_score = -1.0
    best_ckpt = os.path.join(run_dir, "best.pt")
    history = []
    no_improve = 0

    def get_sel_score(m):
        if args.select_metric == "bacc":
            return m["bacc"]
        if args.select_metric == "macro_f1":
            return m["macro_f1"]
        if args.select_metric == "weighted_f1":
            return m["weighted_f1"]
        return round(0.5 * m["bacc"] + 0.5 * m["macro_f1"], 4)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, scheduler, device,
            use_amp=use_amp, grad_accum=args.grad_accum,
        )
        val_metrics, _, _, _ = evaluate(model, val_loader, device, use_amp=use_amp, tta="none")
        elapsed = time.time() - t0
        sel_score = get_sel_score(val_metrics)

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "val_acc": val_metrics["accuracy"],
            "val_bacc": val_metrics["bacc"],
            "val_wf1": val_metrics["weighted_f1"],
            "val_mf1": val_metrics["macro_f1"],
            "val_score": sel_score,
            "val_auc": val_metrics["macro_auc"],
            "val_mel_r": val_metrics["mel_recall"],
            "val_bcc_r": val_metrics["bcc_recall"],
            "sec": round(elapsed, 1),
        }
        history.append(row)
        pd.DataFrame(history).to_csv(os.path.join(run_dir, "history.csv"), index=False)

        improved = sel_score > best_score
        mark = " *BEST*" if improved else ""
        print(
            f"Epoch {epoch:02d}/{args.epochs} ({elapsed:.1f}s) | "
            f"tr_loss={train_loss:.4f} val_loss={val_metrics['loss']:.4f} | "
            f"BACC={val_metrics['bacc']:.4f} wF1={val_metrics['weighted_f1']:.4f} "
            f"mF1={val_metrics['macro_f1']:.4f} score={sel_score:.4f} melR={val_metrics['mel_recall']:.4f}{mark}",
            flush=True,
        )

        if improved:
            best_score = sel_score
            no_improve = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_name": args.model,
                    "img_size": args.img_size,
                    "class_names": CLASS_NAMES,
                    "model_state_dict": model.state_dict(),
                    "val_metrics": val_metrics,
                    "args": vars(args),
                },
                best_ckpt,
            )
        else:
            no_improve += 1
            if args.patience > 0 and no_improve >= args.patience:
                print(f"Early stopping triggered at epoch {epoch} (no {args.select_metric} improvement for {args.patience} epochs).", flush=True)
                break

    # Final evaluation on test split using best checkpoint
    print(f"\n=== Final Test Evaluation (best {args.select_metric}={best_score:.4f}, tta={args.tta}) ===", flush=True)
    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    test_metrics, y_true, probs, img_ids = evaluate(model, test_loader, device, use_amp=use_amp, tta=args.tta)
    print(format_metrics_table(test_metrics), flush=True)

    save_metrics_json(test_metrics, os.path.join(run_dir, "test_metrics.json"))
    save_confusion_matrix_plot(
        test_metrics["confusion_matrix"],
        os.path.join(run_dir, "confusion_matrix.png"),
        title=f"{args.model} Test Confusion Matrix (BACC={test_metrics['bacc']:.4f}, wF1={test_metrics['weighted_f1']:.4f})",
    )

    # Save per-image predictions + top error analysis table
    pred_idx = np.argmax(probs, axis=1)
    pred_df = pd.DataFrame({
        "image_id": img_ids,
        "true_dx": [CLASS_NAMES[i] for i in y_true],
        "pred_dx": [CLASS_NAMES[i] for i in pred_idx],
        "correct": [int(a == b) for a, b in zip(y_true, pred_idx)],
        "pred_conf": np.max(probs, axis=1).round(4),
        "true_prob": [round(float(probs[r, y]), 4) for r, y in enumerate(y_true)],
    })
    for ci, cname in enumerate(CLASS_NAMES):
        pred_df[f"prob_{cname}"] = probs[:, ci].round(4)
    pred_df.to_csv(os.path.join(run_dir, "test_predictions.csv"), index=False, encoding="utf-8-sig")

    errors_df = pred_df[pred_df["correct"] == 0].sort_values("pred_conf", ascending=False)
    errors_df.to_csv(os.path.join(run_dir, "test_errors_sorted.csv"), index=False, encoding="utf-8-sig")
    print(f"\nAll outputs saved to: {run_dir}", flush=True)


if __name__ == "__main__":
    main()
