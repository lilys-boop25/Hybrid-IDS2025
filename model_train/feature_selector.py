"""
training/feature_selector.py
──────────────────────────────
Chọn Top-K features dựa trên ensemble importance từ RF + XGBoost.
"""

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import log, section, CYAN, MODELS_DIR, REPORTS_DIR


def select_top_features(feat_names: list, rf_imp: np.ndarray,
                        xgb_imp: np.ndarray, top_k: int = 15) -> list:
    """
    Tính trung bình importance (chuẩn hóa) từ RF và XGBoost.
    Lưu top_features.json + plot ensemble importance.
    Trả về danh sách tên top-k features.
    """
    section(f"Chọn Top-{top_k} Features (RF + XGBoost ensemble importance)")

    # Chuẩn hóa 0-1
    rf_norm  = rf_imp  / rf_imp.max()
    xgb_norm = xgb_imp / xgb_imp.max()
    combined = (rf_norm + xgb_norm) / 2.0

    idx       = np.argsort(combined)[::-1][:top_k]
    top_feats = [feat_names[i] for i in idx]
    scores    = combined[idx]

    log(f"Top-{top_k} Features được chọn:")
    for rank, (feat, score) in enumerate(zip(top_feats, scores), 1):
        print(f"  {rank:>2}.  {feat:<50}  score={score:.4f}")

    # Plot
    fig, ax = plt.subplots(figsize=(10, max(5, top_k * 0.38)))
    palette = plt.cm.coolwarm(np.linspace(0.2, 0.9, top_k))
    bars = ax.barh(
        [f[:45] for f in top_feats[::-1]],
        scores[::-1],
        color=palette[::-1]
    )
    ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=8)
    ax.set_xlabel("Ensemble Importance Score", fontsize=11)
    ax.set_title(f"Top-{top_k} Features — RF + XGBoost Ensemble", fontsize=13)
    plt.tight_layout()
    fpath = REPORTS_DIR / f"top{top_k}_features_ensemble.png"
    plt.savefig(fpath, dpi=120, bbox_inches="tight")
    plt.close()
    log(f"  Feature plot lưu: {fpath}", CYAN)

    # Lưu danh sách JSON
    top_dict = [{"rank": i + 1, "feature": f, "score": float(s)}
                for i, (f, s) in enumerate(zip(top_feats, scores))]
    out_path = MODELS_DIR / "top_features.json"
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump({"top_k": top_k, "features": top_dict}, fp, indent=2)
    log(f"  Top features lưu: {out_path}", CYAN)

    return top_feats
