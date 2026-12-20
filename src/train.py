"""Model training for refund risk (Part B tasks 2-4). Run: python -m src.train"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.features import DISTANCE_LABELS
from src.report_utils import write_section

MODEL_TABLE_PATH = os.path.join("data", "processed", "orders_model.csv")
FEATURE_COLUMNS_PATH = os.path.join("models", "feature_columns.json")
REPORT_PATH = os.path.join("docs", "modelling_report.md")
SEGMENT_IDS = [0, 1, 2]
TARGET = "refund_requested"
DROP_COLS = ["order_id", "customer_id", TARGET]
RANDOM_STATE = 42


def get_feature_matrix(df):
    """Model matrix from orders_model rows: fixed one-hot for distance_band and segment, int 0/1."""
    X = df.drop(columns=[c for c in DROP_COLS if c in df.columns] + ["distance_band", "segment"]).copy()
    X["is_high_value_order"] = X["is_high_value_order"].astype(int)
    for b in DISTANCE_LABELS:
        X[f"distance_band_{b}"] = (df["distance_band"] == b).astype(int)
    for s in SEGMENT_IDS:
        X[f"segment_{s}"] = (df["segment"] == s).astype(int)
    return X


def load_split():
    df = pd.read_csv(MODEL_TABLE_PATH)
    X, y = get_feature_matrix(df), df[TARGET]
    return train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)


def split_section(y_tr, y_te):
    rows = []
    for name, y in [("train", y_tr), ("test", y_te)]:
        rows.append({"part": name, "rows": len(y), "no_refund (0)": int((y == 0).sum()),
                     "refund (1)": int((y == 1).sum()), "refund_rate_pct": f"{y.mean() * 100:.3f}"})
    t = pd.DataFrame(rows)
    md = ("## Train/test split\n\n80/20 split with random_state=42, stratified on refund_requested.\n\n"
          + t.to_markdown(index=False, disable_numparse=True) + "\n")
    return md, t


def main():
    X_tr, X_te, y_tr, y_te = load_split()
    os.makedirs("models", exist_ok=True)
    with open(FEATURE_COLUMNS_PATH, "w", encoding="utf-8") as f:
        json.dump(list(X_tr.columns), f, indent=2)
    md, t = split_section(y_tr, y_te)
    write_section(REPORT_PATH, "split", md)
    print(t.to_string(index=False))
    print("features:", X_tr.shape[1])


if __name__ == "__main__":
    main()
