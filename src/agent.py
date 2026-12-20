"""Rule-based care agent with Perceive / Reason / Act / Observe stages (Part E). Run: python -m src.agent"""
import os
import re

from src import tools
from src.llm import REFUSAL, build_prompt, mock_llm
from src.memory import Memory, extract_facts

REPORT_PATH = os.path.join("docs", "agent_report.md")
_ORD_TOKEN = re.compile(r"ORD\d+", re.I)
_WELL_FORMED = re.compile(r"ORD\d{6}", re.I)
_LATE = re.compile(r"\blate\b|\bdelay|compensat|\bwait|\bcredit|get anything", re.I)
_MEMORY_Q = re.compile(r"remind|my name|which order|what did i ask|earlier", re.I)
_RECALL_Q = re.compile(r"what did i ask|\bearlier\b", re.I)

TOOL_FUNCS = {"get_order_details": tools.get_order_details,
              "check_delay_compensation": tools.check_delay_compensation,
              "predict_refund_risk": tools.predict_refund_risk,
              "search_policy": tools.search_policy}

# The rule table (also written to docs/agent_report.md). Rules are tried in this order; the first match wins.
RULES = [
    ("R0", "Empty or whitespace-only message", "none", "Polite refusal asking for a message"),
    ("R1", "A token ORD<digits> that is not exactly ORD + 6 digits", "none",
     "Polite refusal naming the bad order ID"),
    ("R2", "A well-formed order ID in the message", "get_order_details",
     "If it returns an error (not found): polite refusal, no other tool"),
    ("R3", "R2 found the order (any ticket category)", "check_delay_compensation, predict_refund_risk",
     "Compensation answer from P01 using the tool results"),
    ("R4", "No ID in the message, the session remembers last_order_id, and the message is about lateness or "
           "compensation (late, delay, compensat, wait, credit, get anything)",
     "get_order_details, check_delay_compensation (on the remembered ID)", "Compensation answer from P01"),
    ("R5", "Memory question (remind, my name, which order, what did I ask, earlier)", "none",
     "Answer from key facts, or from vector recall for what-did-I-ask questions, tagged MEMORY"),
    ("R6", "Introduction only (name or city found, no question)", "none", "Acknowledge, tagged MEMORY"),
    ("R7", "Anything else (policy question)", "search_policy",
     "Answer from the retrieved policy chunk, or refuse if top-1 score < MIN_SCORE"),
]


def rule_table_markdown():
    lines = ["| Rule | Condition | Tools called | Outcome |", "|:--|:--|:--|:--|"]
    lines += [f"| {r} | {c} | {t} | {o} |" for r, c, t, o in RULES]
    return "\n".join(lines)


def perceive(message):
    from src.text import classify_ticket
    text = message if isinstance(message, str) else ""
    m = _ORD_TOKEN.search(text)
    category = classify_ticket(text)[0] if text.strip() else None
    return {"text": text, "order_id": m.group(0) if m else None, "category": category}


def _compensation_text(order, comp):
    oid, d, a, p = order["order_id"], comp["delay_min"], order["actual_delivery_min"], order["promised_eta_min"]
    amt = comp["compensation_inr"]
    if d <= 0:
        return (f"Order {oid} arrived on time or early (promised {p}, actual {a} min), so no credit applies "
                "under policy P01.")
    if amt == 0:
        return (f"Order {oid} arrived {d} minutes after the promised time (promised {p}, actual {a} min), which is "
                "below the 30-minute limit in policy P01, so no credit applies.")
    return (f"Order {oid} arrived {d} minutes after the promised time (promised {p}, actual {a} min), so under "
            f"policy P01 you get a {amt} INR wallet credit, added automatically within 24 hours.")


def _history_strings(session, recalled):
    facts = "Key facts: " + "; ".join(f"{k}={session.get(k, 'unknown')}" for k in ["name", "city", "last_order_id"])
    view = session.history_for_prompt()
    lines = [facts, f"Buffer view ({view['tokens']} tokens, older turns dropped: {view['dropped']}):"]
    lines += view["lines"]
    lines += [f"Recalled turn {r['turn']} (similarity {r['score']:.2f}): {r['text']}" for r in recalled]
    return lines, view


def _call(name, arg, thought, trace, called):
    obs = TOOL_FUNCS[name](arg)
    called.append(name)
    trace.append({"thought": thought, "action": name, "action_input": arg, "observation": obs})
    return obs


def run_agent(message, session):
    """Perceive -> Reason (rule table) -> Act (tools) -> Observe (build_prompt + mock_llm); updates the memory."""
    trace, called, chunks, rule = [], [], [], None
    p = perceive(message)
    text, token = p["text"], p["order_id"]
    cur_turn = session.turn + 1
    recalled = session.recall(text, k=2, exclude_turn=cur_turn) if text.strip() else []
    history, view = _history_strings(session, recalled)
    facts_now = {k: v for k, v in extract_facts(text).items() if k in ("name", "city")}
    answer = None
    sufficient = True

    if not text.strip():  # R0
        rule, thought = "R0", "The message is empty, so there is nothing to act on; no tool is needed."
        answer = "I did not receive a message. Could you please tell me how I can help you?"
    elif token is not None and not _WELL_FORMED.fullmatch(token):  # R1
        rule, thought = "R1", f"{token} is not ORD followed by exactly six digits, so I will not call any tool."
        answer = (f"Sorry, \"{token}\" is not a valid order ID. An order ID looks like ORD000123 (ORD followed by "
                  "six digits). Could you please check it and send it again?")
    elif token is not None or (session.get("last_order_id") and _LATE.search(text)):  # R2 / R3 / R4
        oid = token.upper() if token else session.get("last_order_id")
        rule = "R2" if token else "R4"
        thought = (f"The message has the well-formed order ID {oid}; look it up first." if token else
                   f"No ID in the message, but it is about lateness and the session remembers {oid}; look it up.")
        order = _call("get_order_details", oid, thought, trace, called)
        if "error" in order:
            answer = (f"Sorry, I could not find order {oid}. Please check the order ID and try again.")
            thought = f"get_order_details returned an error for {oid}, so I stop and refuse politely."
        else:
            comp = _call("check_delay_compensation", oid,
                         "Apply policy P01 to the delay of this order, whatever the ticket category.", trace, called)
            chunks = [{"tag": "P01", "text": _compensation_text(order, comp)}]
            if token:  # R3 also scores the refund risk
                rule = "R3"
                risk = _call("predict_refund_risk", oid,
                             "A valid order ID is present, so also score its refund risk.", trace, called)
                if "error" not in risk:
                    chunks.append({"tag": "RISK", "text": (
                        f"Refund-risk model: probability {risk['risk_probability']:.2f} "
                        f"({'high' if risk['is_high_risk'] else 'not high'} at threshold {risk['threshold']}).")})
            thought = (f"Order {oid} found (delay {comp['delay_min']} min); P01 gives {comp['compensation_inr']} INR"
                       + ("; refund risk also scored." if token else "."))
    elif _MEMORY_Q.search(text):  # R5
        rule = "R5"
        if _RECALL_Q.search(text):
            thought = "A what-did-I-ask question: use vector recall over earlier user turns, no tool."
            if recalled:
                r = recalled[0]
                chunks = [{"tag": "MEMORY", "text": f"In turn {r['turn']} you asked: '{r['text']}' "
                                                    f"(similarity {r['score']:.2f})."}]
            else:
                chunks = [{"tag": "MEMORY", "text": "I do not have any earlier question from you in this session."}]
        else:
            thought = "A memory question about the customer's own details: answer from key facts, no tool."
            parts = []
            if re.search(r"my name|remind", text, re.I):
                parts.append(f"your name is {session.get('name')}" if session.get("name") else
                             "I do not know your name yet")
            if re.search(r"which order|remind", text, re.I):
                parts.append(f"the order you mentioned last is {session.get('last_order_id')}"
                             if session.get("last_order_id") else "you have not mentioned an order yet")
            chunks = [{"tag": "MEMORY", "text": "From what you told me, " + " and ".join(parts) + "."}]
    elif facts_now and "?" not in text:  # R6
        rule, thought = "R6", "The customer introduced themselves; acknowledge and remember it, no tool."
        who = facts_now.get("name", "there")
        where = f" I have noted that you are from {facts_now['city']}." if "city" in facts_now else ""
        chunks = [{"tag": "MEMORY", "text": f"Hello {who}, nice to meet you.{where}"}]
    else:  # R7
        rule = "R7"
        thought = "A policy question without an order ID: search the policy handbook."
        from src.rag import MIN_SCORE
        res = _call("search_policy", text, thought, trace, called)
        results = res.get("results", [])
        sufficient = bool(results) and results[0]["score"] >= MIN_SCORE
        chunks = [{"tag": r["policy_id"], "text": r["text"]} for r in results]

    if answer is None:  # Observe: build the prompt and let the mock LLM answer from the first chunk
        prompt = build_prompt(text, chunks, history=history, sufficient=sufficient)
        answer = mock_llm(prompt)
    if not trace:
        trace.append({"thought": thought, "action": "respond_without_tools", "action_input": {},
                      "observation": f"rule {rule}: no tool was called"})
    session.add_turn("user", text)
    session.add_turn("AI", answer)
    return {"answer": answer, "trace": trace, "tools_called": called, "thought": thought, "rule": rule,
            "category": p["category"], "buffer_tokens": view["tokens"], "dropped": view["dropped"],
            "recalled": recalled}


def self_test():
    cases = [("Where is ORD00026?", []), ("   ", []), ("ORD999999 never reached me", ["get_order_details"]),
             ("ORD000266 was delivered so late, what do I get?",
              ["get_order_details", "check_delay_compensation", "predict_refund_risk"])]
    out = []
    for msg, expected in cases:
        r = run_agent(msg, Memory())
        assert r["tools_called"] == expected, (msg, r["tools_called"])
        assert all({"thought", "action", "action_input", "observation"} <= set(t) for t in r["trace"])
        out.append((msg, r))
        print(f"{msg!r}\n  rule={r['rule']} tools_called={r['tools_called']}\n  answer: {r['answer']}")
    last = out[-1][1]
    comp = next(t["observation"] for t in last["trace"] if t["action"] == "check_delay_compensation")
    assert comp["delay_min"] == 104 and comp["compensation_inr"] == 100 and last["answer"].endswith("[P01]")
    print("self-test passed: delay 104, INR 100, answer ends [P01]")


def main():
    from src.report_utils import write_section
    write_section(REPORT_PATH, "rules", "## Rule table\n\nRules are tried in order; the first match wins. The ticket "
                  "category from classify_ticket is recorded in Perceive but only the rules below choose the tools.\n\n"
                  + rule_table_markdown() + "\n")
    self_test()


if __name__ == "__main__":
    main()
