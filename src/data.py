"""Data loading and auditing helpers for the Swiggy Care Copilot (Part A)."""
import os

import pandas as pd

RAW_ORDERS = os.path.join("data", "raw", "orders.csv")
AUDIT_REPORT = os.path.join("docs", "data_audit.md")


def read_orders(path):
    """Read the raw orders CSV and return a DataFrame."""
    return pd.read_csv(path)


def read_tickets(path):
    """Read the raw tickets CSV and return a DataFrame."""
    return pd.read_csv(path)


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
