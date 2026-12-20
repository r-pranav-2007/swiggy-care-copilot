"""Customer segmentation with K-Means (Part B task 1)."""
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.report_utils import write_section

CLEAN_PATH = os.path.join("data", "processed", "orders_clean.csv")
FEATURES_PATH = os.path.join("data", "processed", "orders_features.csv")
SEGMENTS_PATH = os.path.join("data", "processed", "customer_segments.csv")
MODEL_TABLE_PATH = os.path.join("data", "processed", "orders_model.csv")
SEGMENTER_PATH = os.path.join("models", "segmenter.pkl")
REPORT_PATH = os.path.join("docs", "modelling_report.md")
SEG_FEATURES = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]
K_RANGE = range(2, 7)
RANDOM_STATE = 42

_segment_lookup = None


def build_customer_table(orders):
    """One row per customer_id; the three columns are constant per customer, so first() is exact."""
    g = orders.groupby("customer_id")
    assert (g[SEG_FEATURES].nunique() == 1).all().all(), "segment inputs vary within a customer"
    cust = g[SEG_FEATURES].first().reset_index()
    assert len(cust) == 1048, len(cust)
    return cust


def evaluate_k(X):
    rows = []
    for k in K_RANGE:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10).fit(X)
        rows.append({"K": k, "inertia": km.inertia_, "silhouette": silhouette_score(X, km.labels_)})
    return pd.DataFrame(rows)


def choose_k(kt):
    """Best silhouette, cross-checked with the elbow (largest second difference of inertia)."""
    k_sil = int(kt.loc[kt["silhouette"].idxmax(), "K"])
    inertia = kt.set_index("K")["inertia"]
    second = {k: inertia[k - 1] - 2 * inertia[k] + inertia[k + 1] for k in range(3, 6)}
    k_elbow = max(second, key=second.get)
    return k_sil, k_elbow, second


def name_segments(profile):
    """Business names from the centroid profile (z-scores of segment means), not from cluster numbers."""
    mu, sd = profile[SEG_FEATURES].mean(), profile[SEG_FEATURES].std(ddof=0)
    names = {}
    for seg, row in profile.iterrows():
        z = (row[SEG_FEATURES] - mu) / sd
        if z["avg_order_value_inr"] > 0.5:
            names[seg] = "Premium frequent" if z["orders_last_90d"] > 0.5 else "Premium occasional"
        elif z["customer_tenure_days"] < -0.5 and z["orders_last_90d"] <= 0.5:
            names[seg] = "New low-tenure"
        elif z["orders_last_90d"] > 0.5:
            names[seg] = "Loyal frequent"
        else:
            names[seg] = "Core regular"
    assert len(set(names.values())) == len(names), f"segment names not unique: {names}"
    return names


def assign_segment(customer_id, path=SEGMENTS_PATH):
    """Look up the segment of a customer in customer_segments.csv (KeyError if unknown)."""
    global _segment_lookup
    if _segment_lookup is None or _segment_lookup[0] != path:
        seg = pd.read_csv(path)
        _segment_lookup = (path, dict(zip(seg["customer_id"], seg["segment"])))
    return int(_segment_lookup[1][customer_id])


def main():
    orders = pd.read_csv(CLEAN_PATH)
    cust = build_customer_table(orders)
    scaler = StandardScaler().fit(cust[SEG_FEATURES])
    X = scaler.transform(cust[SEG_FEATURES])

    kt = evaluate_k(X)
    k_sil, k_elbow, second = choose_k(kt)
    k = k_sil
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10).fit(X)
    cust["segment"] = km.labels_

    profile = cust.groupby("segment").agg(customers=("customer_id", "count"),
                                          **{c: (c, "mean") for c in SEG_FEATURES})
    orders_seg = orders.merge(cust[["customer_id", "segment"]], on="customer_id", how="left")
    orr = orders_seg.groupby("segment")["refund_requested"].agg(orders="count", refunds="sum")
    profile = profile.join(orr)
    profile["refund_rate_pct"] = profile["refunds"] / profile["orders"] * 100
    names = name_segments(profile)
    cust["segment_name"] = cust["segment"].map(names)
    profile.insert(0, "segment_name", pd.Series(names))

    cust[["customer_id", "segment", "segment_name"]].to_csv(SEGMENTS_PATH, index=False)
    feats = pd.read_csv(FEATURES_PATH)
    model_tbl = feats.merge(cust[["customer_id", "segment"]], on="customer_id", how="left")
    assert len(model_tbl) == 4000 and model_tbl["segment"].notna().all()
    model_tbl.to_csv(MODEL_TABLE_PATH, index=False)
    os.makedirs("models", exist_ok=True)
    joblib.dump({"scaler": scaler, "kmeans": km, "features": SEG_FEATURES,
                 "name_mapping": {int(s): n for s, n in names.items()}, "k": k}, SEGMENTER_PATH)

    # --- report section
    kt_md = kt.copy()
    kt_md["inertia"] = kt_md["inertia"].map(lambda v: f"{v:.2f}")
    kt_md["silhouette"] = kt_md["silhouette"].map(lambda v: f"{v:.4f}")
    sil = kt.set_index("K")["silhouette"]
    ine = kt.set_index("K")["inertia"]
    agree = ("the elbow also points to the same K" if k_elbow == k_sil
             else f"the elbow in inertia points to K={k_elbow}, so silhouette is used as the tie-breaker")
    just = (f"K={k} has the highest silhouette score ({sil[k]:.4f}; the next best is "
            f"{sil.drop(k).idxmax()} with {sil.drop(k).max():.4f}). "
            f"Inertia falls from {ine[k - 1]:.2f} at K={k - 1} to {ine[k]:.2f} at K={k}, then only to "
            f"{ine[k + 1]:.2f} at K={k + 1}" if k < 6 else
            f"K={k} has the highest silhouette score ({sil[k]:.4f}).")
    just += f"; the largest second difference of inertia (the elbow) is at K={k_elbow}, so {agree}. "
    just += f"The final model uses K={k} with {profile['customers'].min()} to {profile['customers'].max()} customers per segment."
    pf = profile.rename_axis("segment").reset_index()
    for c in SEG_FEATURES:
        pf[c] = pf[c].map(lambda v: f"{v:.2f}")
    pf["refund_rate_pct"] = pf["refund_rate_pct"].map(lambda v: f"{v:.2f}")
    md = "\n".join([
        "## Customer segments\n",
        f"Customers: {len(cust)} (one row per customer_id). Inputs: {', '.join(SEG_FEATURES)}, "
        "standardised with StandardScaler; K-Means with random_state=42, n_init=10.\n",
        "### K selection (K = 2 to 6)\n",
        kt_md.to_markdown(index=False, disable_numparse=True) + "\n",
        "### Choice of K\n",
        just + "\n",
        "### Segment profiles\n",
        "Means are per customer; refund rate is order-level (refund_requested = 1 as a percent of the "
        "segment's orders).\n",
        pf.drop(columns=["refunds"]).to_markdown(index=False, disable_numparse=True) + "\n",
    ])
    write_section(REPORT_PATH, "segments", md)
    print(kt.round(4).to_string(index=False))
    print("chosen K:", k, "| elbow K:", k_elbow)
    print(pf.to_string(index=False))


if __name__ == "__main__":
    main()
