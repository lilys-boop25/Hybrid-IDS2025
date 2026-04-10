"""
training/evaluator.py
─────────────────────
Helper đánh giá mô hình:
  - evaluate()              → metrics + lưu report .txt
  - plot_confusion()        → lưu confusion matrix .png
  - plot_feature_importance() → bar chart .png
  - plot_training_history() → loss/accuracy curve .png (dùng cho Keras)
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datetime import datetime

from sklearn.metrics import (
    classification_report, confusion_matrix,
    f1_score, roc_auc_score, accuracy_score,
    ConfusionMatrixDisplay,
)

from .config import log, CYAN, BOLD, GREEN, RESET, REPORTS_DIR


def evaluate(name, y_true, y_pred, y_prob=None, class_names_list=None, suffix=""):
    """In metrics + lưu classification report ra file text."""
    acc = accuracy_score(y_true, y_pred)
    f1  = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    print(f"\n  {BOLD}▶ {name} {suffix}{RESET}")
    print(f"    Accuracy  : {acc*100:.2f}%")
    print(f"    F1 (W-avg): {f1*100:.2f}%")

    if y_prob is not None and len(np.unique(y_true)) == 2:
        auc = roc_auc_score(y_true, y_prob)
        print(f"    ROC-AUC   : {auc:.4f}")

    if class_names_list:
        report = classification_report(
            y_true, y_pred,
            target_names=class_names_list,
            zero_division=0
        )
    else:
        report = classification_report(y_true, y_pred, zero_division=0)

    safe_name   = name.replace(" ", "_").replace("/", "_")
    report_path = REPORTS_DIR / f"{safe_name}{suffix}_report.txt"
    timestamp   = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"Model: {name}  |  {timestamp}\n")
        f.write("=" * 60 + "\n")
        f.write(report)
    log(f"  Report lưu: {report_path}", CYAN)
    return acc, f1


def plot_confusion(name, y_true, y_pred, class_labels=None, suffix=""):
    """Vẽ confusion matrix và lưu PNG."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(max(8, len(np.unique(y_true)) * 0.9),
                                    max(6, len(np.unique(y_true)) * 0.7)))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_labels)
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=45, colorbar=False)
    ax.set_title(f"Confusion Matrix — {name} {suffix}", fontsize=13, pad=12)
    plt.tight_layout()

    safe_name = name.replace(" ", "_").replace("/", "_")
    fpath = REPORTS_DIR / f"{safe_name}{suffix}_cm.png"
    plt.savefig(fpath, dpi=120, bbox_inches="tight")
    plt.close()
    log(f"  Confusion matrix lưu: {fpath}", CYAN)


def plot_feature_importance(feat_names, importances, model_name, top_k=20):
    """Bar chart feature importance, trả về tên top-k features."""
    idx        = np.argsort(importances)[::-1][:top_k]
    top_feats  = [feat_names[i] for i in idx]
    top_scores = importances[idx]

    fig, ax = plt.subplots(figsize=(10, max(5, top_k * 0.35)))
    colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, top_k))
    bars = ax.barh(top_feats[::-1], top_scores[::-1], color=colors[::-1])
    ax.set_xlabel("Importance Score", fontsize=11)
    ax.set_title(f"Top-{top_k} Feature Importance — {model_name}", fontsize=13)
    ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=8)
    plt.tight_layout()

    fpath = REPORTS_DIR / f"{model_name.replace(' ', '_')}_feature_importance.png"
    plt.savefig(fpath, dpi=120, bbox_inches="tight")
    plt.close()
    log(f"  Feature importance plot lưu: {fpath}", CYAN)
    return [feat_names[i] for i in idx]


def plot_training_history(hist, name, suffix=""):
    """Vẽ Loss / Accuracy training curve cho Keras model."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, metric in zip(axes, ["loss", "accuracy"]):
        ax.plot(hist.history[metric], label="Train")
        val_key = f"val_{metric}"
        if val_key in hist.history:
            ax.plot(hist.history[val_key], label="Val")
        ax.set_title(f"{name} — {metric.capitalize()}")
        ax.set_xlabel("Epoch")
        ax.legend()
    plt.tight_layout()
    fpath = REPORTS_DIR / f"{name}{suffix}_training_curve.png"
    plt.savefig(fpath, dpi=110, bbox_inches="tight")
    plt.close()
    log(f"  Training curve lưu: {fpath}", CYAN)
