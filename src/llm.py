"""Prompt builder and deterministic mock LLM (Part D). No network, no API key.

A context chunk is a dict {"tag": "P05" or "MEMORY", "text": "..."}.
Run `python -m src.llm` to (re)write prompts/system_prompt.md and run the self-tests.
"""
import os
import re

SYSTEM_PROMPT_PATH = os.path.join("prompts", "system_prompt.md")
REFUSAL = "No policy found for this question."
INSUFFICIENT_LINE = "CONTEXT: INSUFFICIENT"
NEWLINE_MARK = " | "  # a newline inside a chunk is shown on one Context line with this separator

STATIC_PROMPT = """# System prompt (static part)

## Goal
You are the Swiggy Care assistant. Answer the customer's question using only the policy text or the remembered facts given in the Context section.

## Constraint
- Answer only from the Context; do not use outside knowledge and do not invent rules, amounts or time limits.
- Cite the source tag of the context line you used: the policy ID (for example P05) or MEMORY.
- If the Context does not contain the answer, say so plainly with exactly: No policy found for this question.
- Keep the answer under 80 words.

## Format
Reply with exactly this layout and nothing else:
<answer sentence(s)> [<TAG>]
where <TAG> is the policy ID (for example P05) or MEMORY of the context line used.

## Example
Example 1 (answers with a citation)
Context: [P05] If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours.
Question: My money was debited but the order failed, what happens?
Answer: If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. [P05]

Example 2 (refuses because no policy applies)
Context: CONTEXT: INSUFFICIENT
Question: What is the capital of Australia?
Answer: No policy found for this question.
"""


def write_system_prompt(path=SYSTEM_PROMPT_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(STATIC_PROMPT)


def _static_sections(path=SYSTEM_PROMPT_PATH):
    if not os.path.exists(path):
        write_system_prompt(path)
    text = open(path, encoding="utf-8").read()
    parts = re.split(r"^## ", text, flags=re.M)[1:]
    return {p.split("\n", 1)[0].strip(): p.split("\n", 1)[1].strip("\n") for p in parts}


def _one_line(text):
    return NEWLINE_MARK.join(line.strip() for line in str(text).strip().splitlines() if line.strip())


def build_prompt(query, chunks, history=None, sufficient=True):
    """One prompt string: Goal, Context, Constraint, Format, Example, Question (in that order)."""
    sec = _static_sections()
    if sufficient and chunks:
        ctx = [f"[{c['tag']}] {_one_line(c['text'])}" for c in chunks]
    else:
        ctx = [INSUFFICIENT_LINE]
    if history and ctx != [INSUFFICIENT_LINE]:
        ctx.append("Conversation so far:")
        ctx += [f"- {h}" for h in history]
    return "\n".join([
        "## Goal", sec["Goal"], "",
        "## Context", *ctx, "",
        "## Constraint", sec["Constraint"], "",
        "## Format", sec["Format"], "",
        "## Example", sec["Example"], "",
        "## Question", str(query).strip(),
    ])


def _context_lines(prompt):
    lines, inside = [], False
    for line in prompt.splitlines():
        if line.startswith("## "):
            inside = line.strip() == "## Context"
            continue
        if inside and line.strip():
            lines.append(line.strip())
    return lines


def mock_llm(prompt):
    """Deterministic answer built only from the first context line, ending with its source tag."""
    ctx = _context_lines(prompt)
    if not ctx or INSUFFICIENT_LINE in ctx:
        return REFUSAL
    m = re.match(r"\[([A-Za-z0-9_]+)\]\s*(.*)$", ctx[0])
    if not m:
        return REFUSAL
    tag, body = m.group(1), m.group(2)
    segments = [s for s in body.split(NEWLINE_MARK.strip()) if s.strip()]
    segments = [s.strip() for s in segments if not re.match(r"##\s*P\d{2}\s*-", s.strip())]
    text = " ".join(segments)
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    answer = " ".join(sentences[:2]).strip()
    words = answer.split()
    if len(words) > 78:  # keep the whole reply, tag included, under 80 words
        answer = " ".join(words[:78]).rstrip(",;:") + "..."
    return f"{answer} [{tag}]"


def _self_test():
    chunks = [{"tag": "P05", "text": "## P05 - Failed Payments with Amount Deducted\nIf money is deducted but the "
               "order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has "
               "not appeared after 48 hours, the customer should contact care with the transaction reference."},
              {"tag": "P02", "text": "## P02 - Refund Timelines\nApproved refunds go back to the original payment method."}]
    p = build_prompt("Amount debited but order failed", chunks)
    assert [h for h in re.findall(r"^## (\w+)", p, flags=re.M)] == ["Goal", "Context", "Constraint", "Format",
                                                                     "Example", "Question"]
    a1, a2 = mock_llm(p), mock_llm(p)
    assert a1 == a2, "mock_llm is not deterministic"
    assert a1.endswith("[P05]") and "##" not in a1 and "Failed Payments" not in a1, a1
    assert mock_llm(build_prompt("What is the capital of Australia?", chunks, sufficient=False)) == REFUSAL
    mem = mock_llm(build_prompt("q", [{"tag": "MEMORY", "text": "Order ORD000266 was 104 minutes late."}, *chunks]))
    assert mem == "Order ORD000266 was 104 minutes late. [MEMORY]", mem
    long_chunk = [{"tag": "P01", "text": " ".join(["word"] * 200) + "."}]
    assert len(mock_llm(build_prompt("q", long_chunk)).split()) < 80
    h = build_prompt("q", chunks, history=["User: hello", "Assistant: hi"])
    assert h.index("[P02]") < h.index("Conversation so far:") < h.index("- User: hello")
    return p, a1


if __name__ == "__main__":
    write_system_prompt()
    prompt, ans = _self_test()
    print("self-test passed; wrote", SYSTEM_PROMPT_PATH)
    print(prompt)
    print("\nmock_llm ->", ans)
