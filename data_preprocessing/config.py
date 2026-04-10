"""
preprocess/config.py
────────────────────
Đường dẫn mặc định, màu terminal, và helper log/warn/err.
"""

from pathlib import Path

# ─── Đường dẫn ────────────────────────────────────────────────────────────────
BASE_DIR      = Path('D:/project2')
DATASET_DIR   = BASE_DIR / "datasets" / "CIC-IDS-2017" / "CSVs"
ZIP_ML_CSV    = DATASET_DIR / "MachineLearningCSV.zip"
EXTRACTED_DIR = DATASET_DIR / "extracted"
PROCESSED_DIR = BASE_DIR / "processed_data"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# ─── Màu Terminal ─────────────────────────────────────────────────────────────
GREEN  = "\033[92m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
RED    = "\033[91m"
BOLD   = "\033[1m"
RESET  = "\033[0m"


def log(msg, color=GREEN):
    print(f"{color}{BOLD}[INFO]{RESET} {msg}")


def warn(msg):
    print(f"{YELLOW}{BOLD}[WARN]{RESET} {msg}")


def err(msg):
    print(f"{RED}{BOLD}[ERR ]{RESET} {msg}")
