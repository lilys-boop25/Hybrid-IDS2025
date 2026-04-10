"""
=============================================================================
  CICIDS2017 - Model Training + Feature Selection + Evaluation
  File: 2_train_model.py
=============================================================================
  Models:
    [1] Random Forest         → training/models/random_forest.py
    [2] XGBoost               → training/models/xgboost_model.py
    [3] Isolation Forest      → training/models/isolation_forest.py
    [4] Deep MLP (Keras)      → training/models/deep_mlp.py

  Feature Selection:
    - Ensemble importance RF + XGBoost → training/feature_selector.py

  Output:
    models/         ← .pkl + .h5 files
    reports/        ← classification reports, confusion matrix, plots
=============================================================================
"""

import sys
import warnings
import argparse
import joblib

warnings.filterwarnings("ignore")

from model_train.config          import log, warn, section, GREEN, CYAN, TF_AVAILABLE, MODELS_DIR
from model_train.data_loader     import load_data
from model_train.evaluator       import plot_feature_importance
from model_train.feature_selector import select_top_features
from model_train.summary         import print_summary
from model_train.models.random_forest    import train_random_forest
from model_train.models.xgboost_model   import train_xgboost
from model_train.models.isolation_forest import train_isolation_forest
from model_train.models.deep_mlp        import train_deep_mlp


def main():
    parser = argparse.ArgumentParser(description="CICIDS2017 Model Training")
    parser.add_argument("--top-k", type=int, default=15,
                        help="Số features top-k để re-train (default: 15)")
    parser.add_argument("--skip-full", action="store_true",
                        help="Bỏ qua giai đoạn train với ALL features (chỉ chạy Top-K)")
    args = parser.parse_args()

    print(f"\n{'='*65}")
    print(f"  CICIDS2017 Model Training  (Top-K = {args.top_k})")
    print(f"  TensorFlow: {'✓ Available' if TF_AVAILABLE else '✗ Not found'}")
    print(f"{'='*65}")

    # ── Load data
    (X_train, X_test, y_bin_train, y_bin_test,
     y_mul_train, y_mul_test, feat_names, class_names) = load_data()

    all_results     = {}
    rf_importances  = None
    xgb_importances = None

    # ══════════════════════════════════════════════════════
    #  PHASE A: Train với TẤT CẢ features
    # ══════════════════════════════════════════════════════
    if not args.skip_full:
        section("PHASE A — Train với TẤT CẢ features")

        rf_res, rf_imp, _ = train_random_forest(
            X_train, X_test, y_bin_train, y_bin_test,
            y_mul_train, y_mul_test, feat_names, class_names,
            top_features=None, suffix="_full"
        )
        rf_importances = rf_imp
        all_results.update(rf_res)

        if rf_imp is not None:
            plot_feature_importance(feat_names, rf_imp, "RandomForest_full", top_k=25)

        xgb_res, xgb_imp = train_xgboost(
            X_train, X_test, y_bin_train, y_bin_test,
            y_mul_train, y_mul_test, feat_names, class_names,
            top_features=None, suffix="_full"
        )
        xgb_importances = xgb_imp
        all_results.update(xgb_res)

        if xgb_imp is not None:
            plot_feature_importance(feat_names, xgb_imp, "XGBoost_full", top_k=25)

        iso_res = train_isolation_forest(
            X_train, X_test, y_bin_test, feat_names,
            top_features=None, suffix="_full"
        )
        all_results.update(iso_res)

        mlp_res = train_deep_mlp(
            X_train, X_test, y_bin_train, y_bin_test,
            y_mul_train, y_mul_test, feat_names, class_names,
            top_features=None, suffix="_full"
        )
        all_results.update(mlp_res)

    # ══════════════════════════════════════════════════════
    #  PHASE B: Feature Selection → Re-train với Top-K
    # ══════════════════════════════════════════════════════
    section("PHASE B — Feature Selection & Re-train với Top-K features")

    # Nếu bỏ qua Phase A thì load importance từ model đã lưu
    if rf_importances is None or xgb_importances is None:
        log("Tải RF/XGB models để lấy feature importance ...", CYAN)
        try:
            rf_full  = joblib.load(MODELS_DIR / "rf_multi_full.pkl")
            xgb_full = joblib.load(MODELS_DIR / "xgb_multi_full.pkl")
            rf_importances  = rf_full.feature_importances_
            xgb_importances = xgb_full.feature_importances_
        except FileNotFoundError:
            warn("Không tìm thấy full models. Chạy lại không có --skip-full.")
            sys.exit(1)

    top_features = select_top_features(
        feat_names, rf_importances, xgb_importances, top_k=args.top_k
    )

    # Re-train tất cả models với top features
    rf_res2, _, _ = train_random_forest(
        X_train, X_test, y_bin_train, y_bin_test,
        y_mul_train, y_mul_test, feat_names, class_names,
        top_features=top_features, suffix=f"_top{args.top_k}"
    )
    all_results.update({f"{k}_TopK": v for k, v in rf_res2.items()})

    xgb_res2, _ = train_xgboost(
        X_train, X_test, y_bin_train, y_bin_test,
        y_mul_train, y_mul_test, feat_names, class_names,
        top_features=top_features, suffix=f"_top{args.top_k}"
    )
    all_results.update({f"{k}_TopK": v for k, v in xgb_res2.items()})

    iso_res2 = train_isolation_forest(
        X_train, X_test, y_bin_test, feat_names,
        top_features=top_features, suffix=f"_top{args.top_k}"
    )
    all_results.update({f"{k}_TopK": v for k, v in iso_res2.items()})

    mlp_res2 = train_deep_mlp(
        X_train, X_test, y_bin_train, y_bin_test,
        y_mul_train, y_mul_test, feat_names, class_names,
        top_features=top_features, suffix=f"_top{args.top_k}"
    )
    all_results.update({f"{k}_TopK": v for k, v in mlp_res2.items()})

    # ── Tổng kết
    print_summary(all_results)

    print(f"\n{'='*65}")
    log("TRAINING HOÀN TẤT!", GREEN)
    log(f"  Models lưu tại : {MODELS_DIR}/", CYAN)
    log(f"  Reports lưu tại: {MODELS_DIR.parent / 'reports'}/", CYAN)
    print(f"{'='*65}\n")


if __name__ == "__main__":
    main()
