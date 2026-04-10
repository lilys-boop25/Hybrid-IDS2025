"""
training/config.py
──────────────────
Đường dẫn, màu terminal, helper log/section dùng chung trong toàn bộ package training.
"""

import os
from pathlib import Path

# ─── TensorFlow / Keras ────────────────────────────────────────────────────────
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, callbacks
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

# ─── Đường dẫn ────────────────────────────────────────────────────────────────
BASE_DIR      = Path(__file__).parent.parent   # thư mục gốc project2/
PROCESSED_DIR = BASE_DIR / "processed_data"
MODELS_DIR    = BASE_DIR / "models"
REPORTS_DIR   = BASE_DIR / "reports"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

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


def section(title):
    print(f"\n{BOLD}{CYAN}{'─'*60}")
    print(f"  {title}")
    print(f"{'─'*60}{RESET}")
