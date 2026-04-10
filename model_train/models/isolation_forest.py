"""
training/models/isolation_forest.py
─────────────────────────────────────
Model 3: Isolation Forest (Unsupervised anomaly detection)
"""

import numpy as np
import joblib
from sklearn.ensemble import IsolationForest

from ..config    import log, section, MODELS_DIR
from ..evaluator import evaluate, plot_confusion


def train_isolation_forest(X_train, X_test, y_bin_test, feat_names,
                           top_features=None, suffix=""):
    """
    Train Isolation Forest (unsupervised, chỉ dùng binary label để evaluate).
    Trả về results_dict.
    """
    section(f"Isolation Forest (Unsupervised){suffix}")

    feats    = top_features if top_features else feat_names
    idx      = [feat_names.index(f) for f in feats] if top_features else None
    Xi_train = X_train[:, idx] if idx else X_train
    Xi_test  = X_test[:, idx]  if idx else X_test

    # Ước lượng contamination từ phân phối test
    contamination = float(np.mean(y_bin_test))
    log(f"  Contamination: {contamination:.3f}")

    iforest = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        max_samples="auto",
        random_state=42,
        n_jobs=-1
    )
    iforest.fit(Xi_train)

    # -1 → attack=1, 1 → benign=0
    y_pred_iso = (iforest.predict(Xi_test) == -1).astype(int)

    acc, f1 = evaluate("Isolation_Forest", y_bin_test, y_pred_iso, suffix=suffix)
    plot_confusion("Isolation_Forest", y_bin_test, y_pred_iso,
                   ["BENIGN", "ATTACK"], suffix)

    model_path = MODELS_DIR / f"isolation_forest{suffix}.pkl"
    joblib.dump(iforest, model_path)
    log(f"  Model lưu: {model_path}")

    return {"IsolationForest": {"acc": acc, "f1": f1}}
