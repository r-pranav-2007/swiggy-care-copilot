"""Exploratory analysis of the raw orders (Part A task 4). Writes docs/eda_findings.md."""
import os

import pandas as pd

from src.data import RAW_ORDERS, read_orders

EDA_REPORT = os.path.join("docs", "eda_findings.md")
COLS = ["order_value_inr", "delivery_distance_km", "actual_delivery_min", "restaurant_rating"]


def five_number(df):
    q = df[COLS].quantile([0, 0.25, 0.5, 0.75, 1]).T
    q.columns = ["min", "Q1", "median", "Q3", "max"]
    q["skewness"] = df[COLS].skew()
    return q


def iqr_table(df):
    rows = []
    for c in COLS:
        s = df[c].dropna()
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        rows.append({"column": c, "Q1": q1, "Q3": q3, "IQR": iqr, "lower_fence": lo,
                     "upper_fence": hi, "outliers": int(((s < lo) | (s > hi)).sum())})
    return pd.DataFrame(rows)


def correlations(df):
    num = df.select_dtypes("number").drop(columns=["refund_requested"])
    c = num.corrwith(df["refund_requested"])  # pairwise, skips missing values
    out = c.rename("correlation").to_frame()
    out["abs_correlation"] = out["correlation"].abs()
    return out.sort_values("abs_correlation", ascending=False).rename_axis("column").reset_index()


def refund_rate(df, by):
    g = df.groupby(by)["refund_requested"].agg(orders="count", refunds="sum", mean="mean")
    g["refund_rate_pct"] = (g["mean"] * 100).round(2)
    return g[["orders", "refunds", "refund_rate_pct"]].reset_index()


def fmt2(t):
    t = t.copy()
    t["refund_rate_pct"] = t["refund_rate_pct"].map(lambda v: f"{v:.2f}")
    return t


def describe_rate(t, by):
    hi, lo = t.loc[t.refund_rate_pct.idxmax()], t.loc[t.refund_rate_pct.idxmin()]
    return (f"By {by}, the refund rate is highest for {hi[by]} ({hi.refund_rate_pct:.2f}%) "
            f"and lowest for {lo[by]} ({lo.refund_rate_pct:.2f}%).")


def main():
    raw = read_orders(RAW_ORDERS)
    n_raw = len(raw)
    df = raw.drop_duplicates()
    fn = five_number(df)
    skew_col = fn["skewness"].abs().idxmax()
    iq = iqr_table(df)
    parts = [
        "# EDA Findings\n",
        f"EDA uses the raw orders with exact duplicate rows removed ({len(df)} of {n_raw} rows), "
        "and each statistic skips missing values in its own column.\n",
        "## (a) Five-number summary and skewness\n",
        fn.round(3).rename_axis("column").reset_index().to_markdown(index=False) + "\n",
        f"The most skewed column is {skew_col} (skewness {fn.loc[skew_col, 'skewness']:.3f}); "
        + {"order_value_inr": "a few very large orders far above the typical value stretch its right tail.",
           "delivery_distance_km": "a few long distances stretch its right tail.",
           "actual_delivery_min": "a small share of very late deliveries stretches its right tail.",
           "restaurant_rating": "ratings are capped at 5.0 so the tail extends to the low side."}[skew_col] + "\n",
        "## (b) Outliers by the 1.5 x IQR rule\n",
        iq.round(3).to_markdown(index=False) + "\n",
        "## (c) Correlation with refund_requested (sorted by absolute value)\n",
        correlations(df).round(4).to_markdown(index=False) + "\n",
        "## (d) Refund rate by group\n",
    ]
    for by in ["city_tier", "payment_mode", "weather"]:
        t = refund_rate(df, by)
        parts += [f"### By {by}\n", fmt2(t).to_markdown(index=False, disable_numparse=True) + "\n", describe_rate(t, by) + "\n"]
    with open(EDA_REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))
    print("wrote", EDA_REPORT)


if __name__ == "__main__":
    main()
