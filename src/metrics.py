import os
import json
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
    confusion_matrix,
)
from src.dataset import CLASS_NAMES


def compute_metrics(y_true, probs, class_names=CLASS_NAMES):
    y_true = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    y_pred = np.argmax(probs, axis=1)
    labels_all = list(range(len(class_names)))

    acc = float(accuracy_score(y_true, y_pred))
    bacc = float(balanced_accuracy_score(y_true, y_pred))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=labels_all, zero_division=0
    )

    try:
        present = np.unique(y_true)
        if len(present) == len(class_names):
            macro_auc = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
        else:
            macro_auc = None
    except ValueError:
        macro_auc = None

    cm = confusion_matrix(y_true, y_pred, labels=labels_all)

    per_class = {}
    for i, cname in enumerate(class_names):
        per_class[cname] = {
            "precision": round(float(prec[i]), 4),
            "recall": round(float(rec[i]), 4),
            "f1": round(float(f1[i]), 4),
            "support": int(sup[i]),
        }

    return {
        "accuracy": round(acc, 4),
        "bacc": round(bacc, 4),
        "weighted_f1": round(weighted_f1, 4),
        "macro_f1": round(macro_f1, 4),
        "macro_auc": round(macro_auc, 4) if macro_auc is not None else None,
        "mel_recall": per_class["mel"]["recall"],
        "bcc_recall": per_class["bcc"]["recall"],
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def save_confusion_matrix_plot(cm, out_png, class_names=CLASS_NAMES, title="Confusion Matrix"):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    cm = np.asarray(cm, dtype=np.float64)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, np.maximum(row_sums, 1.0))

    fig, ax = plt.subplots(figsize=(8, 6.8), dpi=150)
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, fontsize=10)
    ax.set_yticklabels(class_names, fontsize=10)
    ax.set_xlabel("Predicted", fontsize=11)
    ax.set_ylabel("Ground Truth", fontsize=11)
    ax.set_title(title, fontsize=12)

    for i in range(len(class_names)):
        for j in range(len(class_names)):
            val = cm_norm[i, j]
            cnt = int(cm[i, j])
            color = "white" if val > 0.55 else "black"
            ax.text(j, i, f"{cnt}\n({val*100:.1f}%)", ha="center", va="center", color=color, fontsize=8)

    plt.tight_layout()
    plt.savefig(out_png)
    plt.close(fig)


def format_metrics_table(metrics):
    lines = [
        f"  Accuracy    : {metrics['accuracy']:.4f}",
        f"  BACC (MacroR): {metrics['bacc']:.4f}",
        f"  Weighted F1 : {metrics['weighted_f1']:.4f}",
        f"  Macro F1    : {metrics['macro_f1']:.4f}",
        f"  Macro AUC   : {metrics['macro_auc'] if metrics['macro_auc'] is not None else 'N/A'}",
        "  --- Per-class ---",
    ]
    for cname, d in metrics["per_class"].items():
        lines.append(
            f"    {cname:6s} | P={d['precision']:.4f}  R={d['recall']:.4f}  F1={d['f1']:.4f}  (n={d['support']})"
        )
    return "\n".join(lines)


def save_metrics_json(metrics, out_json):
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
