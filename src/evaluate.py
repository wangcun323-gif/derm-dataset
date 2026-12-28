import os
import sys
import argparse
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.dataset import CLASS_NAMES, HAM10000Dataset, build_transforms, load_splits
from src.models import build_model
from src.metrics import format_metrics_table, save_confusion_matrix_plot, save_metrics_json
from src.train import evaluate


def parse_args():
    default_data_dir = os.path.join(REPO_ROOT, "公开数据集", "HAM10000")
    p = argparse.ArgumentParser(description="Standalone evaluation / TTA inference for trained HAM10000 checkpoint")
    p.add_argument("--checkpoint", type=str, required=True, help="Path to best.pt")
    p.add_argument("--data-dir", type=str, default=default_data_dir)
    p.add_argument("--split", type=str, default="test", choices=["val", "test"])
    p.add_argument("--fold", type=int, default=None, choices=[0, 1, 2, 3, 4])
    p.add_argument("--tta", type=str, default="8x", choices=["none", "4x", "8x"])
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--max-samples", type=int, default=0, help="Limit eval samples for quick smoke test (0 = full split)")
    p.add_argument("--out-dir", type=str, default=None, help="Output folder (default: checkpoint directory)")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)

    model_name = ckpt["model_name"]
    img_size = ckpt.get("img_size", 224)
    out_dir = args.out_dir or os.path.dirname(os.path.abspath(args.checkpoint))
    os.makedirs(out_dir, exist_ok=True)

    _, val_df, test_df = load_splits(args.data_dir, fold=args.fold)
    eval_df = val_df if args.split == "val" else test_df
    if args.max_samples > 0:
        eval_df = eval_df.head(args.max_samples).reset_index(drop=True)

    ds = HAM10000Dataset(eval_df, args.data_dir, transform=build_transforms(img_size, is_train=False))
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))

    model = build_model(model_name=model_name, num_classes=len(CLASS_NAMES), pretrained=False, img_size=img_size).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    metrics, y_true, probs, img_ids = evaluate(model, loader, device, use_amp=(device.type == "cuda"), tta=args.tta)
    print(f"=== Evaluation ({model_name}, split={args.split}, tta={args.tta}) ===")
    print(format_metrics_table(metrics))

    tag = f"{args.split}_tta_{args.tta}"
    save_metrics_json(metrics, os.path.join(out_dir, f"metrics_{tag}.json"))
    save_confusion_matrix_plot(
        metrics["confusion_matrix"],
        os.path.join(out_dir, f"cm_{tag}.png"),
        title=f"{model_name} ({args.split}, TTA={args.tta}) BACC={metrics['bacc']:.4f}",
    )

    pred_idx = np.argmax(probs, axis=1)
    pred_df = pd.DataFrame({
        "image_id": img_ids,
        "true_dx": [CLASS_NAMES[i] for i in y_true],
        "pred_dx": [CLASS_NAMES[i] for i in pred_idx],
        "correct": [int(a == b) for a, b in zip(y_true, pred_idx)],
        "pred_conf": np.max(probs, axis=1).round(4),
    })
    for ci, cname in enumerate(CLASS_NAMES):
        pred_df[f"prob_{cname}"] = probs[:, ci].round(4)
    pred_df.to_csv(os.path.join(out_dir, f"predictions_{tag}.csv"), index=False, encoding="utf-8-sig")
    print(f"Saved evaluation results to: {out_dir}")


if __name__ == "__main__":
    main()
