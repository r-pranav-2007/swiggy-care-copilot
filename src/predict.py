"""Prediction helpers for the refund-risk model: load_model, predict_one, predict_batch.

Run `python -m src.predict` to print the consistency checks.
"""
import json
import os

import joblib
import numpy as np
import pandas as pd

from src.features import build_features
from src.segments import SEGMENTER_PATH, SEGMENTS_PATH
from src.train import FEATURE_COLUMNS_PATH, get_feature_matrix

RISK_THRESHOLD = 0.2  # cheapest threshold under FP=INR 15, FN=INR 120 (set by src.train)

MODEL_PATHS = {"v1": os.path.join("models", "model_v1.pkl"), "v2": os.path.join("models", "model_v2.pkl")}
STATS_PATH = os.path.join("models", "preprocess_stats.json")

_cache = {}


def load_model(version):
    """Load model_v1.pkl or model_v2.pkl ("v1" / "v2"); ValueError for anything else."""
    if version not in MODEL_PATHS:
        raise ValueError(f"unknown model version {version!r}; use one of {sorted(MODEL_PATHS)}")
    return joblib.load(MODEL_PATHS[version])


def _get(key, loader):
    if key not in _cache:
        _cache[key] = loader()
    return _cache[key]


def _model(version):
    if version not in MODEL_PATHS:
        raise ValueError(f"unknown model version {version!r}; use one of {sorted(MODEL_PATHS)}")
    return _get(("model", version), lambda: load_model(version))


def _stats():
    return _get("stats", lambda: json.load(open(STATS_PATH, encoding="utf-8")))


def _columns():
    return _get("columns", lambda: json.load(open(FEATURE_COLUMNS_PATH, encoding="utf-8")))


def _segment_map():
    return _get("segments", lambda: dict(zip(*pd.read_csv(SEGMENTS_PATH)[["customer_id", "segment"]].values.T)))


def _segmenter():
    return _get("segmenter", lambda: joblib.load(SEGMENTER_PATH))


def _parse_dates(col):
    if pd.api.types.is_datetime64_any_dtype(col):
        return col
    try:
        return pd.to_datetime(col, format="%d-%m-%Y")
    except ValueError:  # the cleaned CSV stores ISO dates
        return pd.to_datetime(col, format="%Y-%m-%d")


def _segments_for(df):
    """Segment from customer_segments.csv; unknown customers are assigned with segmenter.pkl."""
    lookup = _segment_map()
    seg = df["customer_id"].map(lookup)
    unknown = seg.isna()
    if unknown.any():
        sg = _segmenter()
        raw = df.loc[unknown, sg["features"]]
        seg.loc[unknown] = sg["kmeans"].predict(sg["scaler"].transform(raw))
    return seg.astype(int)


def _prepare(df_cleaned):
    """Cleaned-order columns (no refund_requested) -> model matrix in the saved training column order."""
    df = df_cleaned.drop(columns=["refund_requested"], errors="ignore").copy().reset_index(drop=True)
    st = _stats()
    df["order_date"] = _parse_dates(df["order_date"])
    for c, v in st["fill_values"].items():  # same fill values as clean_orders
        df[c] = df[c].fillna(v)
    if "is_high_value_order" not in df.columns:
        fence = st["order_value_iqr"]
        df["is_high_value_order"] = ((df["order_value_inr"] < fence["lower_fence"])
                                     | (df["order_value_inr"] > fence["upper_fence"]))
    feats = build_features(df)
    feats["segment"] = _segments_for(df).to_numpy()
    X = get_feature_matrix(feats)
    return X.reindex(columns=_columns(), fill_value=0)


def _predict_frame(df_cleaned, version="v2"):
    return _model(version).predict_proba(_prepare(df_cleaned))[:, 1]


def predict_one(order_dict, version="v2"):
    """Risk probability (float) for one cleaned order given as a dict (customer_id included)."""
    return float(_predict_frame(pd.DataFrame([order_dict]), version)[0])


def predict_batch(input_csv, output_csv, version="v2"):
    """Score a CSV of cleaned orders; writes order_id, risk_probability, is_risky and returns it."""
    df = pd.read_csv(input_csv)
    proba = _predict_frame(df, version)
    out = pd.DataFrame({"order_id": df["order_id"], "risk_probability": proba,
                        "is_risky": (proba >= RISK_THRESHOLD).astype(int)})
    out.to_csv(output_csv, index=False)
    return out


def run_checks(n=20):
    """Return (list of result lines, all_ok)."""
    lines, ok = [], True
    for v in ["v1", "v2"]:
        m = load_model(v)
        lines.append(f"load_model('{v}') loaded: {type(m).__name__}")
    try:
        load_model("v3")
        ok = False
        lines.append("load_model('v3') did not raise: FAIL")
    except ValueError:
        lines.append("load_model('v3') raises ValueError: OK")
    orders = pd.read_csv(os.path.join("data", "processed", "orders_clean.csv")).sample(n, random_state=42)
    for v in ["v1", "v2"]:
        batch = _predict_frame(orders, v)
        single = np.array([predict_one(r, v) for r in orders.drop(columns=["refund_requested"]).to_dict("records")])
        d = float(np.max(np.abs(batch - single)))
        ok &= d <= 1e-9
        lines.append(f"{v}: max |predict_batch - predict_one| over {n} orders = {d:.2e} "
                     f"({'OK' if d <= 1e-9 else 'FAIL'}, tolerance 1e-9)")
    row = orders.iloc[0].drop("refund_requested").to_dict()
    no_flag = {k: x for k, x in row.items() if k != "is_high_value_order"}
    d = abs(predict_one(row) - predict_one(no_flag))
    ok &= d <= 1e-9
    lines.append(f"is_high_value_order recomputed from IQR fences when missing: diff {d:.2e} "
                 f"({'OK' if d <= 1e-9 else 'FAIL'})")
    dmy = dict(row, order_date=pd.to_datetime(row["order_date"]).strftime("%d-%m-%Y"))
    d = abs(predict_one(row) - predict_one(dmy))
    ok &= d <= 1e-9
    lines.append(f"order_date as DD-MM-YYYY string equals ISO string: diff {d:.2e} ({'OK' if d <= 1e-9 else 'FAIL'})")
    new = dict(row, customer_id="C9999")
    p = predict_one(new)
    seg = int(_segments_for(pd.DataFrame([new])).iloc[0])
    good = 0.0 <= p <= 1.0
    ok &= good
    lines.append(f"unknown customer_id C9999: segment assigned by segmenter = {seg}, probability = {p:.4f} "
                 f"({'OK' if good else 'FAIL'})")
    return lines, bool(ok)


if __name__ == "__main__":
    out, all_ok = run_checks()
    print("\n".join(out))
    print("ALL CHECKS PASSED" if all_ok else "SOME CHECKS FAILED")
