"""Data loading and auditing helpers for the Swiggy Care Copilot (Part A)."""
import json
import os

import pandas as pd

RAW_ORDERS = os.path.join("data", "raw", "orders.csv")
AUDIT_REPORT = os.path.join("docs", "data_audit.md")
CLEAN_PATH = os.path.join("data", "processed", "orders_clean.csv")
STATS_PATH = os.path.join("models", "preprocess_stats.json")


def read_orders(path):
    """Read the raw orders CSV and return a DataFrame."""
    return pd.read_csv(path)


def read_tickets(path):
    """Read the raw tickets CSV and return a DataFrame."""
    return pd.read_csv(path)


def clean_orders(df, stats_path=STATS_PATH):
    """Dedup, parse dates, median-impute rating and age, flag high-value orders (IQR rule).

    Fill values and IQR fences are saved to stats_path so a single row can be preprocessed later.
    """
    out = df.drop_duplicates(keep="first").reset_index(drop=True)
    out["order_date"] = pd.to_datetime(out["order_date"], format="%d-%m-%Y")
    fills = {c: float(out[c].median()) for c in ["restaurant_rating", "customer_age"]}
    out = out.fillna(fills)
    q1, q3 = out["order_value_inr"].quantile(0.25), out["order_value_inr"].quantile(0.75)
    iqr = q3 - q1
    lo, hi = float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr)
    out["is_high_value_order"] = (out["order_value_inr"] < lo) | (out["order_value_inr"] > hi)
    assert len(out) == 4000, len(out)
    assert out.isna().sum().sum() == 0
    assert out["order_id"].is_unique
    if stats_path:
        os.makedirs(os.path.dirname(stats_path), exist_ok=True)
        with open(stats_path, "w", encoding="utf-8") as f:
            json.dump({"fill_values": fills,
                       "order_value_iqr": {"q1": float(q1), "q3": float(q3), "iqr": float(iqr),
                                           "lower_fence": lo, "upper_fence": hi}}, f, indent=2)
    return out


def audit_orders(df):
    """Return shape, dtypes, missing counts, duplicate-row count and numeric describe()."""
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "duplicate_rows": int(df.duplicated().sum()),
        "describe": df.describe(),
    }


def write_audit_report(df, out_path=AUDIT_REPORT):
    """Write the raw-data audit as Markdown tables."""
    a = audit_orders(df)
    dtypes = a["dtypes"].rename("dtype").rename_axis("column").reset_index()
    missing = a["missing"].rename("missing_count").rename_axis("column").reset_index()
    parts = [
        "# Data Audit\n",
        "## Raw shape\n",
        f"The raw orders file has {a['shape'][0]} rows and {a['shape'][1]} columns.\n",
        "## Column dtypes\n",
        dtypes.to_markdown(index=False) + "\n",
        "## Missing values per column\n",
        missing.to_markdown(index=False) + "\n",
        "## Duplicate rows\n",
        f"Number of fully duplicated rows: {a['duplicate_rows']}\n",
        "## Numeric summary\n",
        a["describe"].round(3).to_markdown() + "\n",
        "## Cleaning decisions\n",
        "To be completed in task 5\n",
    ]
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))


if __name__ == "__main__":
    orders = read_orders(RAW_ORDERS)
    write_audit_report(orders)
    print("wrote", AUDIT_REPORT)
