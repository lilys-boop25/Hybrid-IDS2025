"""
preprocess/feature_selection.py
────────────────────────────────
Step 5: Feature Selection
  - Loại bỏ features có variance ≈ 0 (VarianceThreshold)
  - Loại bỏ cặp features tương quan > 0.98
"""

import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold

from .config import log, warn


def select_features(df: pd.DataFrame, label_cols: list):
    """
    Trả về:
      - df_clean: DataFrame chỉ gồm features đã lọc + label_cols
      - feature_cols: list tên feature còn lại
    """
    log("Feature Selection ...")
    feature_cols = [c for c in df.columns if c not in label_cols and df[c].dtype != object]
    X = df[feature_cols].copy()

    # 5.1 Variance threshold
    vt = VarianceThreshold(threshold=1e-5)
    vt.fit(X)
    low_var = [c for c, keep in zip(feature_cols, vt.get_support()) if not keep]
    if low_var:
        warn(f"  Drop {len(low_var)} cột variance thấp: {low_var}")
    X = X[X.columns[vt.get_support()]]

    # 5.2 Correlation matrix — drop cột tương quan > 0.98
    log("  Tính correlation matrix ...")
    corr_matrix = X.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop_corr = [col for col in upper.columns if any(upper[col] > 0.98)]
    if to_drop_corr:
        warn(f"  Drop {len(to_drop_corr)} cột tương quan cao (>0.98)")
    X = X.drop(columns=to_drop_corr, errors='ignore')

    log(f"  Sau feature selection: {len(X.columns)} features")
    df_clean = pd.concat([X, df[label_cols]], axis=1)
    return df_clean, list(X.columns)
