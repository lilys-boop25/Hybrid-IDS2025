"""
preprocess/saver.py
───────────────────
Step 6: Chuẩn hóa (StandardScaler)
Step 7: Stratified Train/Test split 80/20
Step 8: Lưu processed_data/ + metadata.json + scaler.pkl + label_encoder.pkl
"""

import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .config import log, PROCESSED_DIR


def split_and_save(df: pd.DataFrame, feature_cols: list, scaler: StandardScaler,
                   label_encoder, class_names: dict):
    """
    - Scale features bằng StandardScaler (fit trên train)
    - Split 80/20 stratified theo label_multi
    - Lưu train.csv, test.csv, metadata.json, scaler.pkl, label_encoder.pkl
    Trả về (train_df, test_df, feature_cols)
    """
    log("Train/Test split 80/20 stratified ...")

    X = df[feature_cols]
    y_bin   = df["label_binary"]
    y_multi = df["label_multi"]

    X_train, X_test, y_bin_train, y_bin_test, y_mul_train, y_mul_test = train_test_split(
        X, y_bin, y_multi,
        test_size=0.2,
        random_state=42,
        stratify=y_multi
    )
    log(f"  Train: {len(X_train):,} | Test: {len(X_test):,}")

    # Scale (fit chỉ trên train)
    scaler.fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_test_s  = scaler.transform(X_test)

    # Gộp lại thành DataFrame
    train_df = pd.DataFrame(X_train_s, columns=feature_cols)
    train_df["label_binary"] = y_bin_train.values
    train_df["label_multi"]  = y_mul_train.values

    test_df = pd.DataFrame(X_test_s, columns=feature_cols)
    test_df["label_binary"] = y_bin_test.values
    test_df["label_multi"]  = y_mul_test.values

    # Lưu CSV
    train_path = PROCESSED_DIR / "train.csv"
    test_path  = PROCESSED_DIR / "test.csv"
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    log(f"  Lưu: {train_path}")
    log(f"  Lưu: {test_path}")

    # Lưu metadata
    meta = {
        "feature_cols": feature_cols,
        "class_names": class_names,
        "n_features": len(feature_cols),
        "n_classes": len(class_names),
        "train_size": len(train_df),
        "test_size": len(test_df),
    }
    meta_path = PROCESSED_DIR / "metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    log(f"  Lưu metadata: {meta_path}")

    # Lưu scaler + label_encoder
    joblib.dump(scaler,         PROCESSED_DIR / "scaler.pkl")
    joblib.dump(label_encoder,  PROCESSED_DIR / "label_encoder.pkl")
    log("  Lưu scaler.pkl + label_encoder.pkl")

    return train_df, test_df, feature_cols
