"""Privacy checks against a running API (Part F). Writes the "privacy" section of docs/api_log.md.

Run: python -m src.privacy_check   (port 8000 must be free)
"""
import json
import os
import re

import pandas as pd

from src.api_log import REPORT_PATH, call, start_server
from src.report_utils import write_section

FORBIDDEN_KEYS = ["customer_id", "customer_age"]
_CUSTOMER_ID = re.compile(r"\bC\d{4}\b")
SESSION = "privacy-test"
MESSAGES = ["Hi, I am Zubin from Pune.",
            "My order ORD000266 was very late.",
            "Will I get any compensation for it?",
            "How long does a card refund take?",
            "What did I ask earlier?",
            "Remind me my name and which order I mentioned",
            "Where is my order ORD999999?",
            "My order ORD12 is missing",
            ""]


def assert_no_customer_data(body):
    """An /ask response (answer, trace, tools_called) must not name the customer fields or carry a customer ID."""
    text = json.dumps(body)
    for key in FORBIDDEN_KEYS:
        assert key not in text, f"{key} found in an /ask response"
    assert not _CUSTOMER_ID.search(text), "a customer ID value was found in an /ask response"


def _ask(message, session_id=SESSION):
    status, body, _ = call("POST", "/ask", {"message": message, "session_id": session_id})
    assert status == 200, (status, body)
    assert_no_customer_data(body)
    return body


def _file_times():
    """Modification time of every file in the repository, outside .git, .venv and Python caches."""
    times = {}
    for root, dirs, files in os.walk("."):
        dirs[:] = [d for d in dirs if d not in (".git", ".venv", "__pycache__")]
        for name in files:
            path = os.path.join(root, name)
            times[path] = os.path.getmtime(path)
    return times


def run_tests():
    results = []

    def passed(check, detail):
        results.append({"check": check, "result": "pass", "detail": detail})

    before = _file_times()
    proc = start_server()
    try:
        bodies = [_ask(m) for m in MESSAGES]
        passed("no customer_id or customer_age in /ask responses or traces",
               f"{len(bodies)} messages, {sum(len(b['trace']) for b in bodies)} trace steps")

        orders = [s["observation"] for b in bodies for s in b["trace"]
                  if s["action"] == "get_order_details" and "error" not in s["observation"]]
        assert orders
        keys = sorted(orders[0])
        assert not set(keys) & {"customer_id", "customer_age", "customer_tenure_days"}
        passed("get_order_details returns only the fields the agent needs", ", ".join(keys))

    finally:
        proc.terminate()  # stop only the server this script started
        proc.wait(timeout=30)

    changed = [p for p, t in _file_times().items() if before.get(p) != t]
    assert not changed, changed
    passed("session memory is not written to disk",
           f"no file in the repository was created or modified while {len(MESSAGES)} messages were handled")

    import app  # in-process: clear_session is a helper function, not an endpoint

    from fastapi.routing import APIRoute
    routes = sorted(f"{m} {r.path}" for r in app.app.routes if isinstance(r, APIRoute) for m in r.methods)
    assert routes == ["GET /health", "POST /ask", "POST /predict-risk", "POST /triage"], routes
    passed("the API exposes only the four endpoints", ", ".join(routes))

    def ask(message):
        return app.ask(app.AskInput(message=message, session_id=SESSION))["answer"]

    ask("Hi, I am Zubin from Pune.")
    ask("My order ORD000266 was very late.")
    assert "Zubin" in ask("What is my name?")
    memory = app._sessions[SESSION]
    assert memory.buffer and memory.vectors and memory.key_facts
    assert app.clear_session(SESSION) is True
    assert not memory.buffer and not memory.vectors and not memory.key_facts and SESSION not in app._sessions
    passed("clear_session empties key facts, buffer and vectors", "checked on the Memory object itself")

    answer = ask("What is my name?")
    assert "Zubin" not in answer and "do not know your name" in answer, answer
    assert "ORD000266" not in ask("Which order did I mention?")
    passed("the same session_id remembers nothing after clear_session", "name and order ID are gone")

    assert app.clear_session("never-used") is False
    passed("clear_session reports an unknown session", "returns False")

    found = []
    for name in ["orders", "tickets"]:
        columns = pd.read_csv(os.path.join("data", "raw", f"{name}.csv"), nrows=0).columns
        found += [c for c in columns if re.search(r"name|phone|mobile|email|address", c, re.I)]
    assert not found, found
    passed("no name, phone, email or address column in the raw data", "orders.csv and tickets.csv headers")
    return results


def main():
    results = run_tests()
    table = pd.DataFrame(results).to_markdown(index=False, disable_numparse=True)
    write_section(REPORT_PATH, "privacy",
                  "## Privacy checks\n\nWritten by src/privacy_check.py, which starts the API on localhost, sends "
                  "/ask requests, then calls clear_session directly, and asserts each row. Not covered: the API has no "
                  "authentication.\n\n" + table)
    for r in results:
        print(f"{r['result'].upper():5} {r['check']}  [{r['detail']}]")
    print(f"{len(results)} privacy checks passed")


if __name__ == "__main__":
    main()
