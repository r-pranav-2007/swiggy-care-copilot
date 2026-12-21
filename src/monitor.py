"""Drift monitor: compare a new batch of orders (and tickets) with the training baseline (Part F).

Run: python -m src.monitor   (writes the "monitoring" section of docs/api_log.md)
Library use: table, retrain = monitor("new_orders.csv", "new_tickets.csv")
"""
import os
import tempfile

import numpy as np
import pandas as pd

from src.predict import RISK_THRESHOLD, _predict_frame
from src.report_utils import write_section
from src.text import classify_ticket
from src.text import load_split as ticket_split
from src.train import load_split as order_split

REPORT_PATH = os.path.join("docs", "api_log.md")
ORDERS_PATH = os.path.join("data", "processed", "orders_clean.csv")
MODEL_TABLE_PATH = os.path.join("data", "processed", "orders_model.csv")
TICKETS_PATH = os.path.join("data", "raw", "tickets.csv")

# Retraining triggers. Shares and rates are in percent; "points" means percentage points.
REFUND_RATE_BAND = (8.0, 13.0)
MAX_DELAY_SHIFT_MIN = 5.0
MAX_PSI = 0.2
MAX_RISKY_SHARE_SHIFT = 5.0
MAX_CATEGORY_SHIFT = 10.0
MIN_CONFIDENCE = 0.8
MIN_PRECISION = 0.25
_baseline_cache = None


def _split_orders():
    """Cleaned train-part and test-part orders (same split as src.train)."""
    X_tr, X_te = order_split()[:2]
    ids = pd.read_csv(MODEL_TABLE_PATH)["order_id"]
    orders = pd.read_csv(ORDERS_PATH).set_index("order_id", drop=False)
    return tuple(orders.loc[ids.loc[X.index]].reset_index(drop=True) for X in (X_tr, X_te))


def _delay(orders):
    return (orders["actual_delivery_min"] - orders["promised_eta_min"]).to_numpy(dtype=float)


def _bin_shares(values, edges):
    counts = np.histogram(values, bins=edges)[0]
    return np.clip(counts / counts.sum(), 1e-4, None)  # an empty bin must not give log(0)


def psi(expected_shares, values, edges):
    """Population stability index of values against the training bin shares."""
    actual = _bin_shares(values, edges)
    return float(np.sum((actual - expected_shares) * np.log(actual / expected_shares)))


def baseline():
    """Training reference values. Confidence comes from the test tickets, because the model has fitted the train ones."""
    global _baseline_cache
    if _baseline_cache is None:
        train = _split_orders()[0]
        delay = _delay(train)
        edges = np.unique(np.quantile(delay, np.linspace(0, 1, 11)))
        edges[0], edges[-1] = -np.inf, np.inf
        tickets = pd.read_csv(TICKETS_PATH)
        in_train, in_test = ticket_split(tickets)
        conf = [classify_ticket(t)[1] for t in tickets.loc[in_test, "ticket_text"]]
        _baseline_cache = {
            "refund_rate": float(train["refund_requested"].mean() * 100),
            "delay_mean": float(delay.mean()), "delay_std": float(delay.std(ddof=1)),
            "edges": edges, "delay_shares": _bin_shares(delay, edges),
            "risky_share": float((_predict_frame(train) >= RISK_THRESHOLD).mean() * 100),
            "category_shares": (tickets.loc[in_train, "category"].value_counts(normalize=True) * 100).sort_index(),
            "confidence": float(np.median(conf)), "n_test_tickets": len(conf),
        }
    return _baseline_cache


def monitor(new_orders_csv, new_tickets_csv=None):
    """Return (table, retrain_recommended). Orders must be cleaned orders; refund_requested is optional.

    Signals that the batch cannot support (no labels, no tickets) show "n/a" and never trigger.
    """
    b = baseline()
    orders = pd.read_csv(new_orders_csv)
    rows = []

    def add(signal, value, base, rule, triggered, digits=2):
        fmt = lambda v: "n/a" if v is None else f"{v:.{digits}f}"
        rows.append({"signal": signal, "value": fmt(value), "baseline": fmt(base), "trigger rule": rule,
                     "triggered": "n/a" if value is None else ("yes" if triggered else "no")})

    labels = orders["refund_requested"] if "refund_requested" in orders else None
    rate = None if labels is None else float(labels.mean() * 100)
    lo, hi = REFUND_RATE_BAND
    add("refund rate (%)", rate, b["refund_rate"], f"outside {lo:.0f} to {hi:.0f}",
        rate is not None and not lo <= rate <= hi, 3)

    delay = _delay(orders)
    add("mean delay_min", float(delay.mean()), b["delay_mean"], f"differs by more than {MAX_DELAY_SHIFT_MIN:.0f} min",
        abs(delay.mean() - b["delay_mean"]) > MAX_DELAY_SHIFT_MIN)
    value = psi(b["delay_shares"], delay, b["edges"])
    add("PSI of delay_min", value, 0.0, f"above {MAX_PSI}", value > MAX_PSI, 4)

    risky = _predict_frame(orders) >= RISK_THRESHOLD
    share = float(risky.mean() * 100)
    add(f"share predicted risky at {RISK_THRESHOLD} (%)", share, b["risky_share"],
        f"moves by more than {MAX_RISKY_SHARE_SHIFT:.0f} points",
        abs(share - b["risky_share"]) > MAX_RISKY_SHARE_SHIFT)

    shares, confidence = None, None
    if new_tickets_csv is not None:
        predicted = [classify_ticket(t) for t in pd.read_csv(new_tickets_csv)["ticket_text"]]
        shares = pd.Series([c for c, _ in predicted]).value_counts(normalize=True) * 100
        confidence = float(np.median([p for _, p in predicted]))
    for category, base in b["category_shares"].items():
        share = None if shares is None else float(shares.get(category, 0.0))
        add(f"ticket share {category} (%)", share, float(base), f"moves by more than {MAX_CATEGORY_SHIFT:.0f} points",
            share is not None and abs(share - base) > MAX_CATEGORY_SHIFT)
    add("median classify_ticket confidence", confidence, b["confidence"], f"below {MIN_CONFIDENCE}",
        confidence is not None and confidence < MIN_CONFIDENCE, 4)

    precision = None if labels is None or not risky.any() else float(labels.to_numpy()[risky].mean())
    add("live precision at the threshold", precision, None, f"below {MIN_PRECISION}",
        precision is not None and precision < MIN_PRECISION, 4)

    table = pd.DataFrame(rows)
    return table, bool((table["triggered"] == "yes").any())


def main():
    test = _split_orders()[1]
    tickets = pd.read_csv(TICKETS_PATH)
    in_test = ticket_split(tickets)[1]
    # drifted deliveries: 15 minutes slower; their refund outcomes are not known yet, so no label column
    drift = test.drop(columns=["refund_requested"]).assign(actual_delivery_min=test["actual_delivery_min"] + 15)
    with tempfile.TemporaryDirectory() as tmp:
        paths = {n: os.path.join(tmp, f"{n}.csv") for n in ["test", "drift", "tickets"]}
        test.to_csv(paths["test"], index=False)
        drift.to_csv(paths["drift"], index=False)
        tickets.loc[in_test].to_csv(paths["tickets"], index=False)
        batches = [(f"(a) test split: {len(test)} orders and {int(in_test.sum())} tickets", "test"),
                   (f"(b) simulated drift: the same orders with actual_delivery_min + 15, no refund labels yet, "
                    f"and the same tickets", "drift")]
        out, results = [], {}
        for title, name in batches:
            table, retrain = monitor(paths[name], paths["tickets"])
            results[name] = (table, retrain)
            flag = f"Retrain recommended: {'yes' if retrain else 'no'}"
            out += [f"### {title}\n", table.to_markdown(index=False, disable_numparse=True) + "\n", flag + "\n"]
            print(f"\n{title}\n{table.to_string(index=False)}\n{flag}")

    assert not results["test"][1], "a trigger fired on the test split"
    fired = results["drift"][0].set_index("signal")["triggered"]
    assert results["drift"][1] and fired["mean delay_min"] == "yes" and fired["PSI of delay_min"] == "yes"
    write_section(REPORT_PATH, "monitoring", "\n".join(
        ["## Monitoring\n",
         "Written by src/monitor.py (`python -m src.monitor`). Baselines come from the train part; the confidence "
         "baseline comes from the test tickets, so batch (a) matches it by construction. Each batch is judged as one "
         "window. The script computes the signals when it is run; no scheduler is set up.\n"] + out))


if __name__ == "__main__":
    main()
