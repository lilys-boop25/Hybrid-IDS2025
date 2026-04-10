"""
preprocess/cleaner.py
─────────────────────
Step 3: Làm sạch dữ liệu
  - Chuẩn hóa tên cột
  - Tìm & đổi tên cột label
  - Xóa duplicates
  - Thay Infinity → NaN, fill NaN bằng median
  - Drop cột constant
"""

import sys
import numpy as np
import pandas as pd

from .config import log, warn, err, CYAN


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    log("Bắt đầu làm sạch dữ liệu ...")

    # 3.1 Chuẩn hóa tên cột: strip, lower, replace space → underscore
    df.columns = (
        df.columns
          .str.strip()
          .str.lower()
          .str.replace(r"[\s/]+", "_", regex=True)
          .str.replace(r"[^a-z0-9_]", "", regex=True)
    )
    log(f"  Cột sau chuẩn hóa tên: {list(df.columns[:5])} ...", CYAN)

    # 3.2 Tìm cột label
    label_col = None
    for c in df.columns:
        if "label" in c:
            label_col = c
            break
    if label_col is None:
        err("Không tìm thấy cột Label!")
        sys.exit(1)
    df = df.rename(columns={label_col: "label"})
    log(f"  Cột label: '{label_col}' → 'label'", CYAN)

    # 3.3 Drop cột _source_file nếu có
    if "_source_file" in df.columns:
        df = df.drop(columns=["_source_file"])

    # 3.4 Xóa duplicate rows
    before = len(df)
    df = df.drop_duplicates()
    log(f"  Xóa duplicates: {before:,} → {len(df):,} rows")

    # 3.5 Xử lý Infinity → NaN
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan)
    inf_count = df[num_cols].isnull().sum().sum()
    log(f"  Thay thế Inf bằng NaN: {inf_count} giá trị")

    # 3.6 Xử lý NaN: các cột numeric → fill bằng median
    nan_before = df[num_cols].isnull().sum().sum()
    for col in num_cols:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())
    log(f"  Fill NaN (median): {nan_before} giá trị")

    # 3.7 Drop cột toàn NaN hoặc constant
    nunique = df.nunique()
    const_cols = nunique[nunique <= 1].index.tolist()
    if const_cols:
        warn(f"  Drop {len(const_cols)} cột constant: {const_cols}")
        df = df.drop(columns=const_cols)

    log(f"  Sau làm sạch: {len(df):,} rows × {len(df.columns)} cols")
    return df
