"""Run the scripted memory session and the scenario evaluation, writing docs/agent_report.md (Part E).

Run: python -m src.run_agent_eval
"""
import re

import pandas as pd

from src.agent import REPORT_PATH, RULES, TOOL_FUNCS, perceive, run_agent
from src.memory import MAX_CONTEXT_TOKENS, Memory
from src.report_utils import write_section

SESSION = [
    "Hi, I am Aarav from Pune.",
    "My order ORD000266 was very late.",
    "Will I get any compensation for it?",
    "Also what is the refund timeline for UPI?",
    "Can I use two promo codes next time?",
    "How do I change my registered mobile number?",
    "Do Gold members get free delivery?",
    "The app freezes on the cart page.",
    "What is the cancellation fee after the restaurant accepts?",
    "Is Cash on Delivery allowed for a 2500 rupee order?",
    "Remind me which order I complained about and what is my name?",
    "What did I ask earlier about changing my number?",
]
EXPECTED_CITES = {4: "P02", 5: "P08", 6: "P09", 7: "P11", 8: "P10", 9: "P07", 10: "P06"}


def cited(answer):
    m = re.search(r"\[([A-Za-z0-9_]+)\]\s*$", answer)
    return m.group(1) if m else None


def run_session():
    mem, rows = Memory(), []
    for i, msg in enumerate(SESSION, 1):
        r = run_agent(msg, mem)
        rows.append({"turn": i, "user": msg, "answer": r["answer"], "rule": r["rule"],
                     "tools": ", ".join(r["tools_called"]) or "none", "buffer_tokens": r["buffer_tokens"],
                     "dropped": r["dropped"], "recalled": r["recalled"], "category": r["category"]})
    return mem, rows


def check_session(mem, rows):
    by = {r["turn"]: r for r in rows}
    assert len(rows) == 12
    assert all(r["buffer_tokens"] <= MAX_CONTEXT_TOKENS for r in rows), [r["buffer_tokens"] for r in rows]
    assert by[11]["dropped"] is True, "older turns are not dropped by turn 11"
    a3 = by[3]["answer"]
    assert "104" in a3 and "100" in a3 and "ORD000266" in a3, a3
    a11 = by[11]["answer"]
    assert "ORD000266" in a11 and "Aarav" in a11, a11
    a12, rec12 = by[12]["answer"], by[12]["recalled"]
    assert "registered mobile number" in a12 and rec12 and rec12[0]["turn"] == 6, (a12, rec12)
    for t, pid in EXPECTED_CITES.items():
        assert cited(by[t]["answer"]) == pid, (t, pid, by[t]["answer"])
    assert len(mem.buffer) == 24 and len(mem.vectors) == 12, "nothing may be deleted from storage"
    return rec12[0]["score"]


def session_section(mem, rows, score12):
    first_drop = next(r["turn"] for r in rows if r["dropped"])
    t = pd.DataFrame([{
        "turn": r["turn"], "user": r["user"], "answer": r["answer"], "rule": r["rule"], "tools called": r["tools"],
        "buffer tokens": r["buffer_tokens"], "dropped": "yes" if r["dropped"] else "no",
        "recalled turns": "; ".join(f"turn {x['turn']} ({x['score']:.2f})" for x in r["recalled"]) or "-"}
        for r in rows])
    by = {r["turn"]: r for r in rows}
    comp = pd.DataFrame([
        {"turn": 3, "question": by[3]["user"], "component": "key facts: last_order_id (ORD000266)",
         "evidence": f"rule {by[3]['rule']}; no order ID in the message, so the remembered one was used"},
        {"turn": 11, "question": by[11]["user"], "component": "key facts: name + last_order_id",
         "evidence": f"rule {by[11]['rule']}; no tool called; answered after older turns were dropped from the "
                     "buffer view (dropped = yes), so the buffer could not have supplied it"},
        {"turn": 12, "question": by[12]["user"], "component": "vector memory recall",
         "evidence": f"rule {by[12]['rule']}; top recalled turn {by[12]['recalled'][0]['turn']} with "
                     f"similarity {score12:.4f}"}])
    md = "\n".join([
        "## Scripted 12-turn session\n",
        "One Memory session, turns run in order. \"Buffer tokens\" is the size of the buffer view put in that "
        f"turn's prompt (whitespace-separated words, user and AI turns counted; limit {MAX_CONTEXT_TOKENS}); "
        "\"dropped\" says whether older turns were left out of that view.\n",
        t.to_markdown(index=False, disable_numparse=True) + "\n",
        f"The buffer view never exceeded {MAX_CONTEXT_TOKENS} tokens (maximum {max(r['buffer_tokens'] for r in rows)}). "
        f"Older turns were first dropped from the view at turn {first_drop}. The full buffer ({len(mem.buffer)} "
        f"entries), the vector memory ({len(mem.vectors)} user turns) and the key facts "
        f"({mem.key_facts}) were never trimmed.\n",
        "### Which memory component supplied each answer\n",
        comp.to_markdown(index=False, disable_numparse=True) + "\n",
        f"Turn 12 recalled turn {by[12]['recalled'][0]['turn']} (\"{by[12]['recalled'][0]['text']}\") with cosine "
        f"similarity {score12:.4f}. Turns 4 to 10 cite " + ", ".join(f"{EXPECTED_CITES[k]}" for k in range(4, 11))
        + " respectively (asserted).\n",
    ])
    return md


SCENARIOS = [
    (1, "ORD000266 was delivered so late, what do I get?", "delay 104, INR 100, policy P01"),
    (2, "Order ORD000047 arrived late", "delay 58, INR 50, policy P01"),
    (3, "ORD000009 reached after a long wait", "delay 30, INR 50, policy P01"),
    (4, "ORD000001 was a bit late", "delay 29, INR 0"),
    (5, "ORD000002 was fine, just checking the status", "delay 8, INR 0"),
    (6, "ORD999999 never reached me", "only get_order_details called (not-found error), then a polite refusal"),
    (7, "Where is ORD00026?", "malformed ID rejected, no tool called"),
    (8, "How long does a card refund take?", "no order ID, search_policy used, policy P02 cited"),
]
EXPECT_NUM = {1: (104, 100, "P01"), 2: (58, 50, "P01"), 3: (30, 50, "P01"), 4: (29, 0, None), 5: (8, 0, None)}


def run_scenarios():
    rows = []
    for n, msg, expected in SCENARIOS:
        r = run_agent(msg, Memory())
        comp = next((t["observation"] for t in r["trace"] if t["action"] == "check_delay_compensation"), None)
        delay = comp["delay_min"] if comp else None
        inr = comp["compensation_inr"] if comp else None
        pol = cited(r["answer"])
        if n in EXPECT_NUM:
            d, a, p = EXPECT_NUM[n]
            ok = delay == d and inr == a and (p is None or pol == p)
            if n in (1, 2, 3):
                ok = ok and f"{a} INR" in r["answer"]
            if n in (4, 5):
                ok = ok and "no credit applies" in r["answer"]
        elif n == 6:
            ok = r["tools_called"] == ["get_order_details"] and r["answer"].startswith("Sorry") \
                and "could not find" in r["answer"]
        elif n == 7:
            ok = r["tools_called"] == [] and "not a valid order ID" in r["answer"]
        else:
            ok = (perceive(msg)["order_id"] is None and r["tools_called"] == ["search_policy"] and pol == "P02")
        assert ok, (n, msg, r)
        rows.append({"#": n, "message": msg, "rule": r["rule"], "tools called": ", ".join(r["tools_called"]) or "none",
                     "delay (min)": "-" if delay is None else delay,
                     "compensation (INR)": "-" if inr is None else inr, "cited policy": pol or "-",
                     "expected": expected, "match": "yes" if ok else "no", "answer": r["answer"]})
    return rows


def invalid_cases():
    cases = [("malformed order ID", "Where is ORD00026?"), ("empty message", "   "),
             ("unknown order ID", "ORD999999 never reached me")]
    rows = []
    for label, msg in cases:
        r = run_agent(msg, Memory())
        rows.append({"case": label, "message": repr(msg), "rule": r["rule"],
                     "tools called": ", ".join(r["tools_called"]) or "none", "answer": r["answer"]})
    assert rows[0]["tools called"] == "none" and rows[1]["tools called"] == "none"
    assert rows[2]["tools called"] == "get_order_details"
    return rows


def scenarios_section(rows, invalid):
    shown = pd.DataFrame(rows).drop(columns=["answer"])
    n_ok = sum(r["match"] == "yes" for r in rows)
    md = "\n".join([
        "## Scenario evaluation\n",
        "Eight single-message scenarios, each with a fresh Memory session.\n",
        shown.to_markdown(index=False, disable_numparse=True) + "\n",
        f"{n_ok} of {len(rows)} scenarios match the expected result (all asserted).\n",
        "### Answers\n",
        pd.DataFrame([{"#": r["#"], "answer": r["answer"]} for r in rows]).to_markdown(index=False,
                                                                                      disable_numparse=True) + "\n",
        "### Invalid input handling\n",
        "A malformed order ID and an empty message are refused with no tool call; a well-formed ID that is not "
        "found calls get_order_details exactly once and no other tool before the polite refusal.\n",
        pd.DataFrame(invalid).to_markdown(index=False, disable_numparse=True) + "\n",
    ])
    return md


def single_vs_multi_section(n_session, n_scen):
    lines = [
        f"1. One agent is enough here: the tool set is small and fixed ({len(TOOL_FUNCS)} tools) and an explicit "
        f"{len(RULES)}-rule table chooses between them deterministically, so there is no open-ended planning "
        "that would need a second agent.",
        f"2. All stages share one Memory session (key facts, buffer view, vector recall); a single loop reads "
        f"it in every one of the {n_session} scripted turns, while several agents would have to pass that state "
        "between them.",
        f"3. A single loop is easy to trace and test: every trace entry carries thought, action, action_input and "
        f"observation, and the {n_session}-turn session and {n_scen} scenarios are checked with asserts.",
        "4. One agent also avoids hand-off errors, such as an order ID or a remembered fact getting lost between agents.",
        "5. I would split it when the system grows to many more tools or domains (billing, restaurant partners, "
        "riders), so that one rule table or prompt becomes too long to test as a whole.",
        "6. I would also split for long-running or parallel work (for example scoring risk while retrieving policy), "
        "or when tools need separate permissions, such as a human-review workflow for high-risk orders (policy P12).",
        "7. If split, the agents would be: a Triage agent (classifies the ticket and validates the order ID; hands "
        "over the category and the order ID), an Order/Compensation agent (get_order_details, "
        "check_delay_compensation, predict_refund_risk; hands over the tool results), a Policy agent "
        "(search_policy; hands over the retrieved chunks with scores) and a Responder (build_prompt and mock_llm).",
        "8. The Responder receives the final context only: the most relevant chunk first, then the key facts, the "
        "buffer view and the recalled turns, and it alone writes the customer-facing answer.",
    ]
    return "## Single agent or several\n\n" + "\n".join(lines) + "\n"


def main():
    mem, rows = run_session()
    score12 = check_session(mem, rows)
    write_section(REPORT_PATH, "session", session_section(mem, rows, score12))
    for r in rows:
        print(r["turn"], r["rule"], r["tools"], r["buffer_tokens"], r["dropped"], "|", r["answer"][:110])
    print("turn 12 recalled:", rows[11]["recalled"][0]["turn"], round(score12, 4))
    print("session asserts passed")
    sc, inv = run_scenarios(), invalid_cases()
    write_section(REPORT_PATH, "scenarios", scenarios_section(sc, inv))
    for r in sc:
        print(r["#"], r["rule"], r["tools called"], r["delay (min)"], r["compensation (INR)"], r["cited policy"],
              r["match"])
    print("scenario asserts passed")
    write_section(REPORT_PATH, "single_vs_multi", single_vs_multi_section(len(SESSION), len(SCENARIOS)))


if __name__ == "__main__":
    main()
