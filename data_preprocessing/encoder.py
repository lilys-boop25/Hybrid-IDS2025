"""
preprocess/encoder.py
─────────────────────
Step 4: Encode Labels
  - label_binary: 0 = BENIGN, 1 = ATTACK
  - label_multi:  0..N integer (LabelEncoder)
"""

from collections import Counter
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from .config import log, CYAN


def encode_labels(df: pd.DataFrame):
    """
    Trả về:
      - df với cột 'label_binary' (0=BENIGN, 1=ATTACK)
      - df với cột 'label_multi'  (0..N integer)
      - label_encoder: LabelEncoder đã fit cho multi-class
      - class_names: dict {int: str}
    """
    log("Encode labels ...")

    # Chuẩn hóa text: strip + upper
    df["label"] = df["label"].astype(str).str.strip().str.upper()

    # Binary
    df["label_binary"] = (df["label"] != "BENIGN").astype(int)
    n_benign = (df["label_binary"] == 0).sum()
    n_attack = (df["label_binary"] == 1).sum()
    log(f"  Binary  — BENIGN: {n_benign:,}  |  ATTACK: {n_attack:,}")

    # Multi-class
    le = LabelEncoder()
    df["label_multi"] = le.fit_transform(df["label"])
    class_names = {int(i): str(n) for i, n in enumerate(le.classes_)}
    log(f"  Multi   — {len(class_names)} classes:")
    counter = Counter(df["label"])
    for cls, count in sorted(counter.items(), key=lambda x: -x[1]):
        log(f"    [{cls}]: {count:,}", CYAN)

    return df, le, class_names
