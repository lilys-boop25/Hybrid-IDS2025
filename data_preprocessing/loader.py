"""
preprocess/loader.py
────────────────────
Step 1: Giải nén MachineLearningCSV.zip
Step 2: Load & merge tất cả CSV files thành 1 DataFrame
"""

import sys
import zipfile
import pandas as pd
from pathlib import Path

from .config import log, warn, err, CYAN


def extract_zip(zip_path: Path, extract_to: Path):
    """Giải nén file ZIP với progress. Bỏ qua nếu CSV đã tồn tại."""
    if extract_to.exists() and any(extract_to.rglob("*.csv")):
        log(f"Đã tìm thấy CSV trong {extract_to} — bỏ qua giải nén.", CYAN)
        return
    extract_to.mkdir(parents=True, exist_ok=True)
    log(f"Đang giải nén {zip_path.name} → {extract_to} ...")
    with zipfile.ZipFile(zip_path, 'r') as z:
        members = z.namelist()
        for i, member in enumerate(members, 1):
            z.extract(member, extract_to)
            print(f"\r  {i}/{len(members)} files ...", end="", flush=True)
    print()
    log("Giải nén hoàn tất!")


def load_all_csvs(root_dir: Path) -> pd.DataFrame:
    """Load tất cả file CSV trong thư mục (đệ quy) và merge thành 1 DataFrame."""
    csv_files = sorted(root_dir.rglob("*.csv"))
    if not csv_files:
        err(f"Không tìm thấy CSV nào trong {root_dir}")
        sys.exit(1)

    log(f"Tìm thấy {len(csv_files)} file CSV:")
    dfs = []
    for f in csv_files:
        size_mb = f.stat().st_size / 1024 / 1024
        log(f"  Loading: {f.name}  ({size_mb:.1f} MB)", CYAN)
        try:
            df = pd.read_csv(f, encoding='utf-8', low_memory=False)
            df["_source_file"] = f.name   # giữ nguồn để debug
            dfs.append(df)
            log(f"    → {len(df):,} rows, {len(df.columns)} cols", CYAN)
        except Exception as e:
            warn(f"    Bỏ qua {f.name}: {e}")

    combined = pd.concat(dfs, ignore_index=True)
    log(f"Tổng hợp: {len(combined):,} rows × {len(combined.columns)} cols")
    return combined
