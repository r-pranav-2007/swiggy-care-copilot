"""Agent tools (Part E). Each tool has a docstring, returns a dict and never raises."""
import os
import re

import pandas as pd

ORDERS_PATH = os.path.join("data", "processed", "orders_clean.csv")
_ORDER_ID = re.compile(r"^ORD\d{6}$")
_orders = None


def _load_orders():
    """Load orders_clean.csv once and cache it as {order_id: row dict}."""
    global _orders
    if _orders is None:
        df = pd.read_csv(ORDERS_PATH)
        _orders = {r["order_id"]: r for r in df.to_dict("records")}
    return _orders


def _lookup(order_id):
    """Return (row, None) or (None, error dict)."""
    if not isinstance(order_id, str) or not _ORDER_ID.match(order_id):
        return None, {"error": f"malformed order id {order_id!r}: it must be ORD followed by exactly six digits"}
    row = _load_orders().get(order_id)
    if row is None:
        return None, {"error": f"order not found: {order_id}"}
    return row, None


def get_order_details(order_id):
    """Look up an order in data/processed/orders_clean.csv.

    Returns order_id, city, payment_mode, promised_eta_min, actual_delivery_min, delay_min, order_value_inr
    and membership_level, or {"error": ...} for a malformed or unknown order ID.
    """
    try:
        row, err = _lookup(order_id)
        if err:
            return err
        return {"order_id": row["order_id"], "city": str(row["city"]), "payment_mode": str(row["payment_mode"]),
                "promised_eta_min": int(row["promised_eta_min"]),
                "actual_delivery_min": int(row["actual_delivery_min"]),
                "delay_min": int(row["actual_delivery_min"]) - int(row["promised_eta_min"]),
                "order_value_inr": int(row["order_value_inr"]), "membership_level": str(row["membership_level"])}
    except Exception as exc:  # tools never raise
        return {"error": f"get_order_details failed: {exc}"}


def check_delay_compensation(order_id):
    """Apply policy P01: delay >= 60 min gives INR 100, delay >= 30 min gives INR 50, otherwise INR 0.

    Returns order_id, delay_min, compensation_inr and policy_id ("P01"), or {"error": ...}.
    """
    try:
        d = get_order_details(order_id)
        if "error" in d:
            return d
        delay = d["delay_min"]
        amount = 100 if delay >= 60 else 50 if delay >= 30 else 0
        return {"order_id": d["order_id"], "delay_min": delay, "compensation_inr": amount, "policy_id": "P01"}
    except Exception as exc:
        return {"error": f"check_delay_compensation failed: {exc}"}


def predict_refund_risk(order_id):
    """Score the order with the refund-risk model (model_v2) built on the Part A/B feature code.

    Returns order_id, risk_probability, is_high_risk (probability >= RISK_THRESHOLD) and threshold,
    or {"error": ...}.
    """
    try:
        row, err = _lookup(order_id)
        if err:
            return err
        from src.predict import RISK_THRESHOLD, predict_one
        p = predict_one({k: v for k, v in row.items() if k != "refund_requested"}, version="v2")
        return {"order_id": order_id, "risk_probability": p, "is_high_risk": bool(p >= RISK_THRESHOLD),
                "threshold": RISK_THRESHOLD}
    except Exception as exc:
        return {"error": f"predict_refund_risk failed: {exc}"}


def search_policy(query):
    """Retrieve the top-3 policy chunks for a question (Part D retrieval).

    Returns {"results": [{chunk_id, policy_id, text, score}, ...]} or {"error": ...}.
    """
    try:
        from src.rag import retrieve
        if not isinstance(query, str) or not query.strip():
            return {"error": "empty query"}
        return {"results": retrieve(query, k=3)}
    except Exception as exc:
        return {"error": f"search_policy failed: {exc}"}


if __name__ == "__main__":
    for oid in ["ORD000266", "ORD000047", "ORD000009", "ORD000001", "ORD000002", "ORD999999", "ORD00026", None]:
        print(oid, get_order_details(oid), check_delay_compensation(oid))
    print(predict_refund_risk("ORD000266"))
    print([(r["policy_id"], round(r["score"], 3)) for r in search_policy("How long does a card refund take?")["results"]])
