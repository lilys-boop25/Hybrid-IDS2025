"""
training/data_loader.py
───────────────────────
Load train.csv / test.csv / metadata.json từ processed_data/.
"""

import sys
import json
import numpy as np
import pandas as pd

from .config import log, err, section, CYAN, PROCESSED_DIR


def load_data():
    """
    Đọc dữ liệu đã xử lý từ processed_data/.
    Trả về:
      (X_train, X_test, y_bin_train, y_bin_test,
       y_multi_train, y_multi_test, feature_cols, class_names)
    """
    section("Đọc dữ liệu đã xử lý")

    for fname in ["train.csv", "test.csv", "metadata.json"]:
        if not (PROCESSED_DIR / fname).exists():
            err(f"Không tìm thấy {PROCESSED_DIR / fname}")
            print("        → Chạy: python 1_preprocess.py   trước!")
            sys.exit(1)

    train_df = pd.read_csv(PROCESSED_DIR / "train.csv")
    test_df  = pd.read_csv(PROCESSED_DIR / "test.csv")

    with open(PROCESSED_DIR / "metadata.json", encoding="utf-8") as f:
        meta = json.load(f)

    feature_cols = meta["feature_cols"]
    class_names  = {int(k): v for k, v in meta["class_names"].items()}

    X_train = train_df[feature_cols].values.astype(np.float32)
    X_test  = test_df[feature_cols].values.astype(np.float32)

    y_bin_train   = train_df["label_binary"].values
    y_bin_test    = test_df["label_binary"].values
    y_multi_train = train_df["label_multi"].values
    y_multi_test  = test_df["label_multi"].values

    log(f"Train: {X_train.shape} | Test: {X_test.shape}")
    log(f"Features: {len(feature_cols)} | Classes: {len(class_names)}")

    dist = pd.Series(y_multi_train).map(class_names).value_counts()
    log("Phân phối nhãn (Train):", CYAN)
    for cls, cnt in dist.items():
        print(f"  {cls:<45} {cnt:>8,}")

    return (X_train, X_test, y_bin_train, y_bin_test,
            y_multi_train, y_multi_test, feature_cols, class_names)
