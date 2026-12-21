"""Start the API, send real HTTP requests, time predictions and write docs/api_log.md (Part F).

Run: python -m src.api_log
"""
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

REPORT_PATH = os.path.join("docs", "api_log.md")
ORDERS_PATH = os.path.join("data", "processed", "orders_clean.csv")
PREDICTIONS_PATH = os.path.join("data", "processed", "risk_predictions.csv")
HOST, PORT = "127.0.0.1", 8000
START_COMMAND = r".venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000"  # Windows
START_COMMAND_POSIX = ".venv/bin/python -m uvicorn app:app --host 127.0.0.1 --port 8000"  # macOS or Linux


def call(method, path, payload=None):
    """One real HTTP request. Returns (status, response body, milliseconds)."""
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(f"http://{HOST}:{PORT}{path}", data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            status, body = resp.status, resp.read()
    except urllib.error.HTTPError as err:
        status, body = err.code, err.read()
    ms = (time.perf_counter() - start) * 1000
    return status, json.loads(body), ms


def order_payload(order_id):
    row = pd.read_csv(ORDERS_PATH).set_index("order_id", drop=False).loc[order_id].to_dict()
    row.pop("refund_requested")
    row.pop("is_high_value_order")  # recomputed by the server from the saved IQR fences
    row["order_date"] = pd.to_datetime(row["order_date"]).strftime("%d-%m-%Y")
    return row


def start_server():
    with socket.socket() as s:
        assert s.connect_ex((HOST, PORT)) != 0, f"port {PORT} is already in use; stop that process first"
    log = tempfile.TemporaryFile()
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "app:app", "--host", HOST, "--port", str(PORT)],
                            stdout=log, stderr=subprocess.STDOUT)
    deadline = time.time() + 180
    while time.time() < deadline:
        assert proc.poll() is None, "server exited during start-up"
        try:
            call("GET", "/health")
            return proc
        except (urllib.error.URLError, ConnectionError):
            time.sleep(0.5)
    proc.terminate()
    raise RuntimeError("server did not become healthy")


def request_cases():
    bad_order = {**order_payload("ORD000266"), "items_count": 0}
    return [
        ("GET", "/health", [("service status", None, 200)]),
        ("POST", "/predict-risk", [
            ("valid: a very late order (ORD000266)", order_payload("ORD000266"), 200),
            ("valid: a slightly late order (ORD000001)", order_payload("ORD000001"), 200),
            ("invalid: items_count 0", bad_order, 422)]),
        ("POST", "/triage", [
            ("valid: late delivery", {"text": "my order has not arrived and it is late"}, 200),
            ("valid: payment problem", {"text": "money got debited but the order was not confirmed"}, 200),
            ("invalid: empty text", {"text": ""}, 422)]),
        ("POST", "/ask", [
            ("valid: first message of session demo-1", {"message": "My order ORD000266 was very late.",
                                                        "session_id": "demo-1"}, 200),
            ("valid: follow-up in the same session, no order ID", {"message": "Will I get any compensation for it?",
                                                                   "session_id": "demo-1"}, 200),
            ("invalid: session_id missing", {"message": "How long does a card refund take?"}, 422)]),
    ]


def run_requests():
    proc = start_server()
    results = []
    try:
        for method, path, cases in request_cases():
            for label, payload, expected in cases:
                status, body, ms = call(method, path, payload)
                assert status == expected, (path, label, status, body)
                results.append({"method": method, "path": path, "label": label, "request": payload,
                                "status": status, "response": body, "ms": ms})
    finally:
        proc.terminate()  # stop only the server this script started
        proc.wait(timeout=30)
    ask = [r for r in results if r["path"] == "/ask" and r["status"] == 200]
    for r in results:  # data minimisation: nothing logged for /ask may carry customer fields
        if r["path"] == "/ask":
            logged = json.dumps([r["request"], r["response"]])
            assert "customer_id" not in logged and "customer_age" not in logged, r["label"]
    assert "104" in ask[1]["response"]["answer"] and "ORD000266" in ask[1]["response"]["answer"], \
        "memory did not carry across requests"
    return results


def batch_vs_realtime():
    from src.predict import predict_batch, predict_one
    orders = pd.read_csv(ORDERS_PATH)
    records = orders.drop(columns=["refund_requested"]).to_dict("records")
    predict_one(records[0])  # load the model and lookup tables before timing
    sample = [records[i] for i in np.random.default_rng(42).choice(len(records), 100, replace=False)]
    start = time.perf_counter()
    for r in sample:
        predict_one(r)
    one_total = (time.perf_counter() - start) * 1000
    start = time.perf_counter()
    batch = predict_batch(ORDERS_PATH, PREDICTIONS_PATH)
    batch_total = (time.perf_counter() - start) * 1000
    assert len(batch) == len(orders) == 4000
    in_memory = batch.set_index("order_id")["risk_probability"]
    picked = np.random.default_rng(7).choice(len(records), 20, replace=False)
    diffs = [abs(float(in_memory[records[i]["order_id"]]) - predict_one(records[i])) for i in picked]
    assert max(diffs) <= 1e-9, max(diffs)
    csv_diff = float(np.max(np.abs(pd.read_csv(PREDICTIONS_PATH)["risk_probability"].to_numpy()
                                   - batch["risk_probability"].to_numpy())))
    assert csv_diff <= 1e-6, csv_diff
    return {"one_total": one_total, "batch_total": batch_total, "max_diff": max(diffs), "csv_diff": csv_diff,
            "risky": int(batch["is_risky"].sum())}


def write_report(results, t):
    out = ["# API Log\n", "All requests below were sent over HTTP to a server started by src/api_log.py with "
           "this command (run from the repository root; localhost only).\n",
           "Windows:\n", "```\n" + START_COMMAND + "\n```\n",
           "macOS or Linux:\n", "```\n" + START_COMMAND_POSIX + "\n```\n",
           "Models are loaded at start-up, before the first request. Times are measured by the client and include "
           "the HTTP round trip.\n",
           "## Summary\n",
           pd.DataFrame([{"endpoint": f"{r['method']} {r['path']}", "case": r["label"], "status": r["status"],
                          "time (ms)": f"{r['ms']:.1f}"} for r in results]
                        ).to_markdown(index=False, disable_numparse=True) + "\n",
           "## Request and response pairs\n"]
    for i, r in enumerate(results, 1):
        out.append(f"### {i}. {r['method']} {r['path']} - {r['label']}\n")
        if r["request"] is not None:
            out.append("Request:\n\n```json\n" + json.dumps(r["request"], indent=2) + "\n```\n")
        out.append(f"Response (status {r['status']}, {r['ms']:.1f} ms):\n\n```json\n"
                   + json.dumps(r["response"], indent=2) + "\n```\n")
    per_one, per_batch = t["one_total"] / 100, t["batch_total"] / 4000
    out += [
        "## Batch versus real-time\n",
        pd.DataFrame([
            {"mode": "real-time: predict_one (average of 100 calls)", "orders per call": 1,
             "total time (ms)": f"{t['one_total']:.1f} (100 calls)", "time per order (ms)": f"{per_one:.3f}"},
            {"mode": "batch: predict_batch (one call)", "orders per call": 4000,
             "total time (ms)": f"{t['batch_total']:.1f}", "time per order (ms)": f"{per_batch:.4f}"}]
        ).to_markdown(index=False, disable_numparse=True) + "\n",
        "Timed in-process after the model was loaded; the batch time includes reading the input CSV and writing "
        f"data/processed/risk_predictions.csv ({t['risky']} of 4000 orders flagged risky).\n",
        f"Agreement check on 20 orders: largest difference between the in-memory predict_batch probability and "
        f"predict_one = {t['max_diff']:.2e} (tolerance 1e-9). The re-read CSV differs from the in-memory values "
        f"by at most {t['csv_diff']:.2e} (tolerance 1e-6).\n",
        "### Which mode to use\n",
        "- Batch: the nightly list of high-risk orders to check proactively and to queue for human review (P12); "
        "nobody is waiting, so throughput matters.",
        "- Real-time: the live chat agent and a single order lookup (/ask, /predict-risk); a customer or care "
        "executive is waiting, so the latency of one answer matters.",
        f"- Why: here the batch call costs {per_batch:.4f} ms per order against {per_one:.3f} ms one at a time "
        f"(about {per_one / per_batch:.0f} times less), because feature building and the model run once over all "
        "rows instead of once per request.",
    ]
    kept = []  # sections written by src.privacy_check and src.monitor survive a re-run
    if os.path.exists(REPORT_PATH):
        old = open(REPORT_PATH, encoding="utf-8").read()
        kept = re.findall(r"<!-- BEGIN (\w+) -->.*?<!-- END \1 -->", old, flags=re.S)
        kept = [old[old.index(f"<!-- BEGIN {n} -->"):old.index(f"<!-- END {n} -->") + len(f"<!-- END {n} -->")]
                for n in kept]
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(out + [""] + kept).rstrip("\n") + "\n")


def main():
    results = run_requests()
    timings = batch_vs_realtime()
    write_report(results, timings)
    for r in results:
        print(f"{r['method']} {r['path']:14} {r['status']} {r['ms']:8.1f} ms  {r['label']}")
    print({k: (round(v, 3) if k.endswith("total") else v) for k, v in timings.items()})


if __name__ == "__main__":
    main()
