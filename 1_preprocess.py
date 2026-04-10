"""
=============================================================================
  CICIDS2017 - Data Preprocessing Pipeline
  File: 1_preprocess.py
=============================================================================
  Bước 1: Giải nén MachineLearningCSV.zip      → preprocess/loader.py
  Bước 2: Load & merge tất cả CSV files        → preprocess/loader.py
  Bước 3: Làm sạch dữ liệu                     → preprocess/cleaner.py
  Bước 4: Encode labels (binary + multi-class) → preprocess/encoder.py
  Bước 5: Loại bỏ features variance/corr cao   → preprocess/feature_selection.py
  Bước 6-8: Chuẩn hóa, split, lưu             → preprocess/saver.py
=============================================================================
"""

import sys
import warnings
import argparse
from pathlib import Path
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

from data_preprocessing.config  import log, warn, err, CYAN, YELLOW, GREEN, PROCESSED_DIR
from data_preprocessing.config  import ZIP_ML_CSV, EXTRACTED_DIR
from data_preprocessing.loader          import extract_zip, load_all_csvs
from data_preprocessing.cleaner         import clean_data
from data_preprocessing.encoder         import encode_labels
from data_preprocessing.feature_selection import select_features
from data_preprocessing.saver           import split_and_save


def main():
    parser = argparse.ArgumentParser(description="CICIDS2017 Preprocessing Pipeline")
    parser.add_argument("--skip-extract", action="store_true",
                        help="Bỏ qua bước giải nén nếu đã có CSV sẵn")
    parser.add_argument("--csv-dir", type=str, default=None,
                        help="Đường dẫn thư mục CSV tùy chỉnh")
    args, _ = parser.parse_known_args()

    print(f"\n{'='*65}")
    print(f"  CICIDS2017 Data Preprocessing Pipeline")
    print(f"{'='*65}\n")

    # ── Bước 1: Giải nén
    if args.csv_dir:
        csv_root = Path(args.csv_dir)
        log(f"Dùng CSV dir tùy chỉnh: {csv_root}", CYAN)
    elif args.skip_extract:
        csv_root = EXTRACTED_DIR
        log("Bỏ qua giải nén, dùng thư mục extracted sẵn.", YELLOW)
    else:
        if not ZIP_ML_CSV.exists():
            err(f"Không tìm thấy {ZIP_ML_CSV}")
            err("Hãy đảm bảo file MachineLearningCSV.zip tồn tại trong thư mục CSVs/")
            sys.exit(1)
        extract_zip(ZIP_ML_CSV, EXTRACTED_DIR)
        csv_root = EXTRACTED_DIR

    # ── Bước 2: Load CSV
    df = load_all_csvs(csv_root)

    # ── Bước 3: Làm sạch
    df = clean_data(df)

    # ── Bước 4: Encode labels
    df, label_encoder, class_names = encode_labels(df)

    # ── Bước 5: Feature selection
    label_cols = ["label", "label_binary", "label_multi"]
    df_sel, feature_cols = select_features(df, label_cols)

    # ── Bước 6+7+8: Scale, split, save
    scaler = StandardScaler()
    train_df, test_df, feature_cols = split_and_save(
        df_sel, feature_cols, scaler, label_encoder, class_names
    )

    # ── Summary
    print(f"\n{'='*65}")
    log("PREPROCESSING HOÀN TẤT!", GREEN)
    log(f"  Features: {len(feature_cols)} cột", CYAN)
    log(f"  Train: {len(train_df):,} samples", CYAN)
    log(f"  Test : {len(test_df):,} samples", CYAN)
    log(f"  Output: {PROCESSED_DIR}/", CYAN)
    print(f"{'='*65}\n")
    print("  Bước tiếp theo: python 2_train_model.py\n")


if __name__ == "__main__":
    main()
