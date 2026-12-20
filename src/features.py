"""Feature engineering for cleaned orders (Part A task 6). No scaling, nothing learned from data."""
import os

import pandas as pd

from src.data import AUDIT_REPORT, CLEAN_PATH, RAW_ORDERS, STATS_PATH, clean_orders, read_orders

FEATURES_PATH = os.path.join("data", "processed", "orders_features.csv")

DISTANCE_EDGES = [0, 2, 4, 6, 9, 14]
DISTANCE_LABELS = ["0-2km", "2-4km", "4-6km", "6-9km", "9-14km"]
MEMBERSHIP_MAP = {"Basic": 0, "Silver": 1, "Gold": 2}
ONEHOT_CATEGORIES = {
    "city_tier": ["Metro", "Tier-2"],
    "cuisine_category": ["North Indian", "South Indian", "Biryani", "Fast Food", "Desserts", "Chinese"],
    "payment_mode": ["UPI", "Card", "Cash on Delivery", "Wallet"],
    "weather": ["Clear", "Rain"],
}
ID_COLS = ["order_id", "customer_id"]
NUMERIC_COLS = ["order_hour", "items_count", "order_value_inr", "delivery_distance_km",
                "promised_eta_min", "actual_delivery_min", "restaurant_rating", "customer_age",
                "customer_tenure_days", "orders_last_90d", "avg_order_value_inr", "is_high_value_order"]
DERIVED_COLS = ["order_month", "order_dayofweek", "is_weekend", "delay_min", "delay_ratio",
                "value_per_item", "distance_band", "membership_level_code"]
ONEHOT_COLS = [f"{c}_{v}" for c, vals in ONEHOT_CATEGORIES.items() for v in vals]
TARGET = "refund_requested"


def build_features(df):
    """Return the feature table for cleaned orders (row-wise only: works on a single row)."""
    d = pd.to_datetime(df["order_date"])
    out = df[ID_COLS + NUMERIC_COLS].copy()
    out["order_month"] = d.dt.month
    out["order_dayofweek"] = d.dt.day_of_week
    out["is_weekend"] = (d.dt.day_of_week >= 5).astype(int)
    out["delay_min"] = df["actual_delivery_min"] - df["promised_eta_min"]
    out["delay_ratio"] = out["delay_min"] / df["promised_eta_min"]
    out["value_per_item"] = df["order_value_inr"] / df["items_count"]
    band = pd.cut(df["delivery_distance_km"], bins=DISTANCE_EDGES, labels=DISTANCE_LABELS,
                  include_lowest=True)
    assert band.notna().all(), "distance_band has missing values"
    out["distance_band"] = band.astype(str)
    out["membership_level_code"] = df["membership_level"].map(MEMBERSHIP_MAP)
    assert out["membership_level_code"].notna().all(), "unknown membership_level"
    for col, cats in ONEHOT_CATEGORIES.items():
        for v in cats:
            out[f"{col}_{v}"] = (df[col] == v).astype(int)
    cols = ID_COLS + NUMERIC_COLS + DERIVED_COLS + ONEHOT_COLS
    if TARGET in df.columns:
        out[TARGET] = df[TARGET]
        cols = cols + [TARGET]
    return out[cols]


def cleaning_decisions_markdown(raw, clean, feats):
    """Build the 'Cleaning decisions' section; every number is computed here."""
    import json
    st = json.load(open(STATS_PATH, encoding="utf-8"))
    fills, fence = st["fill_values"], st["order_value_iqr"]
    n_dup = int(raw.duplicated().sum())
    dedup = raw.drop_duplicates()
    flagged = clean[clean["is_high_value_order"]]
    n_flag = len(flagged)
    inj = int((clean["order_value_inr"] >= 4500).sum())
    high_aov = int((flagged["avg_order_value_inr"] > clean["avg_order_value_inr"].median()).sum())
    sk = {c: dedup[c].skew() for c in ["restaurant_rating", "customer_age"]}
    miss = {c: int(dedup[c].isna().sum()) for c in sk}
    bands = feats["distance_band"].value_counts().reindex(DISTANCE_LABELS).rename("rows")
    bands = bands.rename_axis("distance_band").reset_index()
    alpha = {k: i for i, k in enumerate(sorted(MEMBERSHIP_MAP))}
    return "\n".join([
        "## Cleaning decisions\n",
        "### Duplicates\n",
        f"Exact duplicate rows removed (first occurrence kept): {n_dup}. Rows {len(raw)} -> {len(clean)}.\n",
        "### Missing values (median imputation)\n",
        f"- restaurant_rating: {miss['restaurant_rating']} missing after dedup "
        f"({miss['restaurant_rating'] / len(dedup) * 100:.2f}% of rows), filled with the median "
        f"{fills['restaurant_rating']} (skewness {sk['restaurant_rating']:.3f}). Ratings are bounded "
        "to 2.5-5.0 and slightly skewed, so the median is a typical value that outliers cannot pull.",
        f"- customer_age: {miss['customer_age']} missing after dedup "
        f"({miss['customer_age'] / len(dedup) * 100:.2f}% of rows), filled with the median "
        f"{fills['customer_age']} (skewness {sk['customer_age']:.3f}). Only a small share is missing, "
        "so a single central value changes the column little, and the median stays an actual age-like "
        "value and is robust to any extreme ages.\n",
        "The medians are computed after deduplication.\n",
        "### High-value orders (IQR rule, flagged not deleted)\n",
        f"Q1 = {fence['q1']:.0f}, Q3 = {fence['q3']:.0f}, IQR = {fence['iqr']:.0f}; lower fence = "
        f"{fence['lower_fence']:.0f} INR, upper fence = {fence['upper_fence']:.0f} INR. "
        f"Orders flagged in is_high_value_order: {n_flag} of {len(clean)} ({n_flag / len(clean) * 100:.2f}%).\n",
        f"Of the {n_flag} flagged orders, {high_aov} belong to customers whose usual average order value "
        f"(avg_order_value_inr) is above the overall median of {clean['avg_order_value_inr'].median():.0f} "
        f"INR; only {inj} orders are the injected extremes (4,500 INR or more). Most flagged orders are "
        "therefore genuine high-spend customers, a real segment, and deleting them would bias the model "
        "toward low-spend customers. The injected extremes are kept too but remain flagged.\n",
        "### Distance bands\n",
        f"Edges {DISTANCE_EDGES} with labels {DISTANCE_LABELS} (pd.cut, include_lowest=True). "
        "Every row lands in a band (no missing values).\n",
        bands.to_markdown(index=False) + "\n",
        "### Membership encoding\n",
        "membership_level_code uses the explicit mapping "
        f"{MEMBERSHIP_MAP}. An alphabetical integer encoding would give "
        f"Basic={alpha['Basic']}, Gold={alpha['Gold']}, Silver={alpha['Silver']}, which breaks the real order "
        "Basic < Silver < Gold. It would also tell a model that Gold sits between Basic and Silver.\n",
        "### No scaling in build_features\n",
        "No scaling is done here: the scaler is fitted on the training split only in Part B, so statistics "
        "from the test rows never leak into it. Known simplification: the cleaning medians, the IQR fences "
        f"and the later segmentation are computed on all {len(clean)} rows by design.\n",
    ])


def update_audit_report(raw, clean, feats, path=AUDIT_REPORT):
    text = open(path, encoding="utf-8").read()
    head = text.split("## Cleaning decisions")[0]
    with open(path, "w", encoding="utf-8") as f:
        f.write(head + cleaning_decisions_markdown(raw, clean, feats))


def main():
    raw = read_orders(RAW_ORDERS)
    clean = clean_orders(raw)
    clean.to_csv(CLEAN_PATH, index=False)
    feats = build_features(clean)
    feats.to_csv(FEATURES_PATH, index=False)
    print("clean shape:", clean.shape, "| features shape:", feats.shape)
    # checks
    assert len(clean) == 4000 and clean.isna().sum().sum() == 0 and clean["order_id"].is_unique
    assert feats.isna().sum().sum() == 0 and feats["distance_band"].isin(DISTANCE_LABELS).all()
    one = build_features(clean.iloc[[0]])
    pd.testing.assert_frame_equal(one.reset_index(drop=True), feats.iloc[[0]].reset_index(drop=True))
    print("checks: 4000 rows, no missing values, unique order_id: OK")
    print("checks: no missing values in features, every row in a distance band: OK")
    print("checks: features of row 0 alone == row 0 of full table: OK")
    print("is_high_value_order flagged:", int(clean["is_high_value_order"].sum()))
    update_audit_report(raw, clean, feats)
    print("updated", AUDIT_REPORT)


if __name__ == "__main__":
    main()
