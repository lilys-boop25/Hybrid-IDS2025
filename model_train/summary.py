"""
training/summary.py
────────────────────
In và lưu bảng tổng kết kết quả tất cả models.
"""

import pandas as pd

from .config import log, section, BOLD, GREEN, RESET, CYAN, REPORTS_DIR


def print_summary(all_results: dict):
    """In bảng Accuracy / F1 cho tất cả models và lưu summary.csv."""
    section("📊  TỔNG KẾT KẾT QUẢ")

    rows = [
        {
            "Model": model,
            "Accuracy (%)": f"{metrics['acc'] * 100:.2f}",
            "F1 Score (%)": f"{metrics['f1'] * 100:.2f}",
        }
        for model, metrics in all_results.items()
    ]
    df = pd.DataFrame(rows).set_index("Model")
    print(df.to_string())

    # Best model theo F1
    best = max(all_results.items(), key=lambda x: x[1]["f1"])
    print(f"\n  {BOLD}{GREEN}★  Best Model: {best[0]}  "
          f"(F1={best[1]['f1']*100:.2f}%){RESET}")

    out_path = REPORTS_DIR / "summary.csv"
    df.to_csv(out_path)
    log(f"Summary lưu: {out_path}", CYAN)
