"""
training/models/random_forest.py
─────────────────────────────────
Model 1: Random Forest (Binary + Multi-class)
"""

import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier

from ..config   import log, section, MODELS_DIR
from ..evaluator import evaluate, plot_confusion


def train_random_forest(X_train, X_test, y_bin_train, y_bin_test,
                        y_mul_train, y_mul_test, feat_names, class_names,
                        top_features=None, suffix=""):
    """
    Train Random Forest cho cả binary và multi-class task.
    Trả về (results_dict, importances_array, feats_used)
    """
    section(f"Random Forest{suffix}")

    feats    = top_features if top_features else feat_names
    idx      = [feat_names.index(f) for f in feats] if top_features else None
    Xi_train = X_train[:, idx] if idx else X_train
    Xi_test  = X_test[:, idx]  if idx else X_test

    results = {}
    importances_combined = None

    for task, (y_tr, y_te) in [("binary", (y_bin_train, y_bin_test)),
                                ("multi",  (y_mul_train, y_mul_test))]:
        log(f"  RF — {task}-class classification ...")
        rf = RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            min_samples_leaf=2,
            class_weight="balanced",
            n_jobs=-1,
            random_state=42
        )
        rf.fit(Xi_train, y_tr)
        y_pred = rf.predict(Xi_test)
        y_prob = rf.predict_proba(Xi_test)[:, 1] if task == "binary" else None

        cnames = (["BENIGN", "ATTACK"] if task == "binary"
                  else [class_names[i] for i in sorted(class_names)])
        acc, f1 = evaluate(f"RF_{task}", y_te, y_pred, y_prob, cnames, suffix)
        plot_confusion(f"RF_{task}", y_te, y_pred,
                       ["BENIGN", "ATTACK"] if task == "binary" else None, suffix)

        model_path = MODELS_DIR / f"rf_{task}{suffix}.pkl"
        joblib.dump(rf, model_path)
        log(f"  Model lưu: {model_path}")
        results[f"RF_{task}"] = {"acc": acc, "f1": f1}

        if task == "multi" and importances_combined is None:
            importances_combined = rf.feature_importances_

    return results, importances_combined, feats
