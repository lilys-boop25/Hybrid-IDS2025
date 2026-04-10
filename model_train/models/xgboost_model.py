"""
training/models/xgboost_model.py
─────────────────────────────────
Model 2: XGBoost (Binary + Multi-class)
"""

import numpy as np
import joblib
import xgboost as xgb

from ..config    import log, section, MODELS_DIR
from ..evaluator import evaluate, plot_confusion


def train_xgboost(X_train, X_test, y_bin_train, y_bin_test,
                  y_mul_train, y_mul_test, feat_names, class_names,
                  top_features=None, suffix=""):
    """
    Train XGBoost cho cả binary và multi-class task.
    Trả về (results_dict, importances_array)
    """
    section(f"XGBoost{suffix}")

    feats    = top_features if top_features else feat_names
    idx      = [feat_names.index(f) for f in feats] if top_features else None
    Xi_train = X_train[:, idx] if idx else X_train
    Xi_test  = X_test[:, idx]  if idx else X_test

    results = {}
    xgb_importances = None

    for task, (y_tr, y_te) in [("binary", (y_bin_train, y_bin_test)),
                                ("multi",  (y_mul_train, y_mul_test))]:
        log(f"  XGB — {task}-class classification ...")
        n_classes = len(np.unique(y_tr))
        objective = "binary:logistic" if task == "binary" else "multi:softprob"
        params = dict(
            n_estimators=300,
            max_depth=8,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            use_label_encoder=False,
            eval_metric="logloss" if task == "binary" else "mlogloss",
            random_state=42,
            n_jobs=-1,
            tree_method="hist",
        )
        if task == "multi":
            params["num_class"] = n_classes
            params["objective"] = objective

        model = xgb.XGBClassifier(**params)
        model.fit(Xi_train, y_tr, eval_set=[(Xi_test, y_te)], verbose=False)

        y_pred = model.predict(Xi_test)
        y_prob = model.predict_proba(Xi_test)[:, 1] if task == "binary" else None

        cnames = (["BENIGN", "ATTACK"] if task == "binary"
                  else [class_names[i] for i in sorted(class_names)])
        acc, f1 = evaluate(f"XGB_{task}", y_te, y_pred, y_prob, cnames, suffix)
        plot_confusion(f"XGB_{task}", y_te, y_pred,
                       ["BENIGN", "ATTACK"] if task == "binary" else None, suffix)

        model_path = MODELS_DIR / f"xgb_{task}{suffix}.pkl"
        joblib.dump(model, model_path)
        log(f"  Model lưu: {model_path}")
        results[f"XGB_{task}"] = {"acc": acc, "f1": f1}

        if task == "multi":
            xgb_importances = model.feature_importances_

    return results, xgb_importances
