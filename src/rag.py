"""Policy chunking, embeddings, retrieval and retrieval evaluation (Part D). Run: python -m src.rag"""
import json
import math
import os
import re

import numpy as np
import pandas as pd

from src.report_utils import write_section

POLICIES_PATH = os.path.join("data", "raw", "policies.md")
REPORT_PATH = os.path.join("docs", "rag_report.md")
_HEADING = re.compile(r"^## (P\d{2}) - .+$", re.M)


def read_handbook(path=POLICIES_PATH):
    """Handbook text with universal newlines (offsets below refer to this text)."""
    with open(path, encoding="utf-8") as f:
        return f.read()


def section_chunks(text):
    """One chunk per '## Pxx - Title' section: heading + body, with character offsets in the handbook."""
    heads = list(_HEADING.finditer(text))
    chunks = []
    for i, m in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        body = text[m.start():end].rstrip()
        chunks.append({"chunk_id": m.group(1), "policy_id": m.group(1), "text": body,
                       "start": m.start(), "end": m.start() + len(body)})
    assert len(chunks) == 12, len(chunks)
    assert [c["policy_id"] for c in chunks] == [f"P{i:02d}" for i in range(1, 13)]
    return chunks


def fixed_chunks(text, size=200):
    """Consecutive size-character slices of the whole handbook, no overlap."""
    return [{"chunk_id": f"F{i:02d}", "start": s, "end": min(s + size, len(text)), "text": text[s:s + size]}
            for i, s in enumerate(range(0, len(text), size))]


def _alnum(ch):
    return ch.isalnum()


def cut_info(chunk, text):
    """Whether the chunk starts or ends in the middle of a word (letter/digit on both sides of the cut)."""
    s, e = chunk["start"], chunk["end"]
    starts_mid = s > 0 and _alnum(text[s - 1]) and _alnum(text[s])
    ends_mid = e < len(text) and _alnum(text[e - 1]) and _alnum(text[e])
    return starts_mid, ends_mid


def policies_overlapping(chunk, sections):
    return [c["policy_id"] for c in sections if chunk["start"] < c["end"] and c["start"] < chunk["end"]]


def chunking_section(text):
    sec, fix = section_chunks(text), fixed_chunks(text)
    info = [(c, *cut_info(c, text)) for c in fix]
    mid = [(c, a, b) for c, a, b in info if a or b]
    spans = [len(policies_overlapping(c, sec)) for c in fix]
    n_two = sum(1 for n in spans if n > 1)
    shown = mid[:3]
    ex = []
    for c, a, b in shown:
        how = " and ".join(x for x, f in [("starts", a), ("ends", b)] if f)
        ex.append(f"{c['chunk_id']} (chars {c['start']}-{c['end']}; {how} mid-word; overlaps "
                  f"{', '.join(policies_overlapping(c, sec))})\n\n```\n{c['text']}\n```\n")
    md = "\n".join([
        "## Chunking\n",
        f"Handbook length: {len(text)} characters (newline-normalised text of data/raw/policies.md).\n",
        pd.DataFrame([{"chunker": "section (one per policy)", "chunks": len(sec)},
                      {"chunker": "fixed-size (200 characters, no overlap)", "chunks": len(fix)}]
                     ).to_markdown(index=False) + "\n",
        f"Of the {len(fix)} fixed-size chunks, {len(mid)} start or end in the middle of a word "
        f"(a letter or digit on both sides of the cut), and {n_two} contain text from more than one policy "
        "section. Three real examples:\n",
        "\n".join(ex),
        "A cut in the middle of a word leaves fragments such as half a number or half a keyword, which an "
        "embedding model cannot read as the original term. Because the slices ignore policy boundaries, a "
        "chunk can also hold the end of one policy and the start of the next, mixing two rules in one vector, "
        "and a policy's amount can end up in a different chunk from the condition it belongs to.\n",
    ])
    return md


# ---------------------------------------------------------------- embeddings and similarity
STORE_PATH = os.path.join("data", "processed", "policy_store.json")
FIXED_STORE_PATH = os.path.join("data", "processed", "policy_store_fixed.json")


def cosine_sim(a, b):
    """dot(a, b) / (norm(a) * norm(b)) with numpy."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def build_stores(text=None):
    """Embed both chunk sets (384 columns asserted) and write the two JSON stores."""
    from src.text import embed
    text = read_handbook() if text is None else text
    sec, fix = section_chunks(text), fixed_chunks(text)
    v_sec, v_fix = embed([c["text"] for c in sec]), embed([c["text"] for c in fix])
    assert v_sec.shape[1] == 384 and v_fix.shape[1] == 384
    sec_store = [{"chunk_id": c["chunk_id"], "policy_id": c["policy_id"], "text": c["text"],
                  "vector": v.tolist()} for c, v in zip(sec, v_sec)]
    fix_store = [{"chunk_id": c["chunk_id"], "start": c["start"], "end": c["end"], "text": c["text"],
                  "vector": v.tolist()} for c, v in zip(fix, v_fix)]
    os.makedirs(os.path.dirname(STORE_PATH), exist_ok=True)
    for path, store in [(STORE_PATH, sec_store), (FIXED_STORE_PATH, fix_store)]:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(store, f)
    return sec_store, fix_store, v_sec, v_fix


def load_store(path=STORE_PATH):
    """Load a store written by build_stores (list of dicts with chunk_id, text and vector)."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


_default_store = None


def _get_default_store():
    global _default_store
    if _default_store is None:
        if not os.path.exists(STORE_PATH):
            build_stores()
        _default_store = load_store(STORE_PATH)
    return _default_store


def retrieve(query, k=3, store=None):
    """Top-k chunks by cosine similarity to the query: [{chunk_id, policy_id, text, score}], descending."""
    from src.text import embed
    store = _get_default_store() if store is None else store
    q = embed([query])[0]
    scored = [{"chunk_id": c["chunk_id"], "policy_id": c.get("policy_id", c["chunk_id"]),
               "text": c["text"], "score": cosine_sim(q, c["vector"])} for c in store]
    return sorted(scored, key=lambda r: -r["score"])[:k]


def embeddings_section(v_sec, v_fix, sec_store, fix_store):
    from sklearn.metrics.pairwise import cosine_similarity
    rng = np.random.default_rng(42)
    allv = np.vstack([v_sec, v_fix])
    pairs = [tuple(rng.choice(len(allv), 2, replace=False)) for _ in range(30)]
    diffs = [abs(cosine_sim(allv[i], allv[j]) - float(cosine_similarity(allv[i:i + 1], allv[j:j + 1])[0, 0]))
             for i, j in pairs]
    assert max(diffs) < 1e-6, max(diffs)
    # retrieval sanity test: results are sorted by descending score
    res = retrieve("My food reached after an hour, do I get anything for the wait?", k=5, store=sec_store)
    scores = [r["score"] for r in res]
    assert scores == sorted(scores, reverse=True) and len(res) == 5
    md = "\n".join([
        "## Embeddings, cosine similarity and the policy store\n",
        "Model: all-MiniLM-L6-v2 (reused from src/text.py, get_embedder/embed).\n",
        pd.DataFrame([{"chunk set": "section chunks", "matrix shape": str(v_sec.shape)},
                      {"chunk set": "fixed-size chunks", "matrix shape": str(v_fix.shape)}]
                     ).to_markdown(index=False) + "\n",
        "Both matrices have 384 columns (asserted).\n",
        "cosine_sim(a, b) = dot(a, b) / (norm(a) x norm(b)), implemented with numpy. It was compared with "
        f"sklearn.metrics.pairwise.cosine_similarity on {len(pairs)} random vector pairs (seed 42) drawn from "
        f"all {len(allv)} chunk vectors. Largest absolute difference: {max(diffs):.3e} (asserted < 1e-6).\n",
        "### Stores\n",
        f"- {STORE_PATH.replace(os.sep, '/')}: {len(sec_store)} section chunks, each with chunk_id, policy_id, text and vector.",
        f"- {FIXED_STORE_PATH.replace(os.sep, '/')}: {len(fix_store)} fixed-size chunks, each with chunk_id, start, end, text and "
        "vector.\n",
        "retrieve(query, k=3, store=None) embeds the query with the same model, scores every chunk with "
        "cosine_sim and returns the top k as {chunk_id, policy_id, text, score}, sorted by descending score "
        "(the sorting is asserted on a test query). With store=None it uses the section store, loaded once and cached.\n",
    ])
    return md


# ---------------------------------------------------------------- retrieval evaluation
QUESTIONS = [
    (1, "My food reached after an hour, do I get anything for the wait?", "P01"),
    (2, "How long until the money is back in my bank account after cancelling?", "P02"),
    (3, "They forgot to include my raita", "P03"),
    (4, "The biryani was stone cold and soggy when it arrived", "P04"),
    (5, "Amount debited from my UPI but the order did not go through", "P05"),
    (6, "Can I pay by cash for a 3000 rupee order?", "P06"),
    (7, "I changed my mind right after placing the order, any charge?", "P07"),
    (8, "Can I use two coupons together?", "P08"),
    (9, "I got a new SIM and need to update my registered number", "P09"),
    (10, "The app freezes whenever I open the cart", "P10"),
    (11, "Do Gold members pay delivery fee on small orders?", "P11"),
    (12, "Nobody solved my issue for three days, who do I talk to?", "P12"),
]


def _words(s):
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    return [w for w in re.sub(r"[^a-z0-9\s]", " ", s.lower()).split() if w not in ENGLISH_STOP_WORDS]


def keyword_retrieve(query, k=3, store=None):
    """Score = number of distinct query words (stop words removed) found in the chunk's words.

    Ties are broken by policy order (P01 first), because the sort is stable over the policy-ordered store.
    """
    store = _get_default_store() if store is None else store
    q = set(_words(query))
    scored = [{"chunk_id": c["chunk_id"], "policy_id": c["policy_id"], "text": c["text"],
               "score": len(q & set(_words(c["text"])))} for c in store]
    return sorted(scored, key=lambda r: -r["score"])[:k]


def evaluate(sec_store, fix_store, sections):
    span = {c["policy_id"]: (c["start"], c["end"]) for c in sections}
    fixed_meta = {c["chunk_id"]: c for c in fix_store}
    rows = []
    for n, q, correct in QUESTIONS:
        a, b = span[correct]
        sem = retrieve(q, 3, sec_store)
        fx = retrieve(q, 3, fix_store)
        kw = keyword_retrieve(q, 3, sec_store)
        fx_ok = [fixed_meta[r["chunk_id"]]["start"] < b and a < fixed_meta[r["chunk_id"]]["end"] for r in fx]
        rows.append({
            "n": n, "question": q, "correct": correct,
            "sem_top1": sem[0]["policy_id"], "sem_score": sem[0]["score"],
            "sem_hit1": sem[0]["policy_id"] == correct, "sem_hit3": correct in [r["policy_id"] for r in sem],
            "fix_top1": fx[0]["chunk_id"], "fix_score": fx[0]["score"],
            "fix_hit1": fx_ok[0], "fix_hit3": any(fx_ok),
            "kw_top1": kw[0]["policy_id"], "kw_score": kw[0]["score"],
            "kw_hit1": kw[0]["policy_id"] == correct, "kw_hit3": correct in [r["policy_id"] for r in kw],
            "sem_top3": [r["policy_id"] for r in sem], "kw_top3": [r["policy_id"] for r in kw],
        })
    return pd.DataFrame(rows)


# Written by reading the results: question number -> vocabulary gap (keyword fails, semantic succeeds at hit@1).
VOCAB_GAPS = {
    2: "\"money ... back in my bank account\" vs the policy's \"refunds go back to the original payment method\"",
    3: "\"forgot to include my raita\" vs \"missing or incorrect item\" (no shared word at all)",
    5: "\"debited ... did not go through\" vs \"deducted ... not confirmed\"",
    6: "\"3000 rupee\" vs \"2000 INR\", and \"order\" vs \"Orders\" (plural), so only \"cash\" matched and six chunks tied at 1",
    8: "\"two coupons together\" vs \"one promo code ... not combinable\" (no shared word at all)",
}
# Likely reasons for semantic failures at hit@1.
SEMANTIC_REASONS = {
    1: "\"food reached after an hour\" overlaps P04's \"food ... within 1 hour of delivery\", while P01 states its "
       "limits in minutes (\"30 minutes or more after the promised ETA\") and never mentions food; the correct "
       "policy is still second (hit@3).",
    12: "\"three days ... who do I talk to\" has no counterpart in P12, which says \"48 hours\" and \"senior care "
        "executive\"; the days-vs-hours unit mismatch and the generic complaint wording let P03 (care handling a "
        "reported problem) score higher, and P12 is not in the top 3.",
}


def _mark(hit):
    return "hit" if hit else "miss"


def evaluation_section(df):
    n = len(df)
    summ = pd.DataFrame([
        {"method": m, "hit@1": f"{int(df[a].sum())}/{n} ({df[a].mean() * 100:.1f}%)",
         "hit@3": f"{int(df[b].sum())}/{n} ({df[b].mean() * 100:.1f}%)"}
        for m, a, b in [("semantic, section chunks", "sem_hit1", "sem_hit3"),
                        ("semantic, fixed-size chunks", "fix_hit1", "fix_hit3"),
                        ("keyword baseline, section chunks", "kw_hit1", "kw_hit3")]])
    detail = pd.DataFrame([{
        "#": r.n, "question": r.question, "correct": r.correct,
        "semantic (section) top-1": f"{r.sem_top1} {r.sem_score:.3f} {_mark(r.sem_hit1)}",
        "semantic (fixed) top-1": f"{r.fix_top1} {r.fix_score:.3f} {_mark(r.fix_hit1)}",
        "keyword top-1": f"{r.kw_top1} {int(r.kw_score)} {_mark(r.kw_hit1)}"} for r in df.itertuples()])
    gap_rows = df[(~df.kw_hit1) & df.sem_hit1]
    fail_rows = df[~df.sem_hit1]
    assert set(gap_rows["n"]) == set(VOCAB_GAPS), (set(gap_rows["n"]), set(VOCAB_GAPS))
    assert set(fail_rows["n"]) == set(SEMANTIC_REASONS), (set(fail_rows["n"]), set(SEMANTIC_REASONS))
    gaps = pd.DataFrame([{"#": r.n, "question": r.question, "correct": r.correct, "keyword top-1": r.kw_top1,
                          "vocabulary gap": VOCAB_GAPS[r.n]} for r in gap_rows.itertuples()])
    fails = pd.DataFrame([{"#": r.n, "question": r.question, "correct": r.correct,
                           "semantic top-1": r.sem_top1, "correct policy in top 3": "yes" if r.sem_hit3 else "no",
                           "likely reason": SEMANTIC_REASONS[r.n]} for r in fail_rows.itertuples()])
    md = "\n".join([
        "## Retrieval evaluation (12 labelled questions)\n",
        "Methods: semantic retrieval on the section chunks; semantic retrieval on the fixed-size chunks (a chunk "
        "is correct if its [start, end) character range overlaps the correct policy's section, so a fixed chunk "
        "that also contains part of a neighbouring policy still counts); and a keyword baseline on the section "
        "chunks. The keyword score is the number of distinct query words found in the chunk after lowercasing, "
        "removing punctuation and removing scikit-learn English stop words (exact word match, no stemming). "
        "Ties are broken by policy order (P01 first), including the all-zero case.\n",
        summ.to_markdown(index=False) + "\n",
        "### Every question, top-1 result of each method\n",
        "Cells show the top-1 chunk, its score (cosine similarity, or number of matched query words for the "
        "keyword baseline) and whether it is correct.\n",
        detail.to_markdown(index=False, disable_numparse=True) + "\n",
        "### Where keyword search fails and semantic (section) retrieval succeeds (hit@1)\n",
        gaps.to_markdown(index=False, disable_numparse=True) + "\n",
        "### Where semantic (section) retrieval misses at hit@1\n",
        fails.to_markdown(index=False, disable_numparse=True) + "\n",
    ])
    return md


MIN_SCORE = 0.21  # set by the hallucination check (python -m src.rag)


def answer(query):
    """retrieve(k=3) -> sufficient = top-1 score >= MIN_SCORE -> build_prompt -> mock_llm."""
    from src.llm import build_prompt, mock_llm
    top = retrieve(query, k=3)
    sufficient = top[0]["score"] >= MIN_SCORE
    chunks = [{"tag": r["policy_id"], "text": r["text"]} for r in top]
    prompt = build_prompt(query, chunks, sufficient=sufficient)
    return {"answer": mock_llm(prompt), "top1_policy": top[0]["policy_id"], "top1_score": top[0]["score"],
            "sufficient": bool(sufficient)}


def prompt_section():
    from src.llm import REFUSAL, STATIC_PROMPT, build_prompt, mock_llm
    q = "Amount debited from my UPI but the order did not go through"
    top = retrieve(q, k=3)
    chunks = [{"tag": r["policy_id"], "text": r["text"]} for r in top]
    prompt = build_prompt(q, chunks)
    a1, a2 = mock_llm(prompt), mock_llm(prompt)
    assert a1 == a2
    refusal = mock_llm(build_prompt("What is the capital of Australia?", chunks, sufficient=False))
    assert refusal == REFUSAL
    md = "\n".join([
        "## Prompt builder and mock LLM\n",
        "build_prompt(query, chunks, history=None, sufficient=True) returns one string with the labelled sections "
        "Goal, Context, Constraint, Format, Example and Question, in that order. The static sections (Goal, "
        "Constraint, Format, Example) live in prompts/system_prompt.md and are read from there. Each context "
        "chunk is one line prefixed with its source tag ([P05], or [MEMORY]); a newline inside a chunk is shown "
        "as \" | \". When the context is insufficient the Context section is exactly \"CONTEXT: INSUFFICIENT\". "
        "History, if given, follows the chunks under \"Conversation so far:\".\n",
        "mock_llm(prompt) is plain deterministic Python with no network access. It answers only from the first "
        "context line (heading removed, first two sentences, under 80 words) and ends with that line's tag; for an "
        "insufficient context it returns exactly \"" + REFUSAL + "\". Calling it twice on the same prompt gave "
        "identical output (asserted).\n",
        f"### One full prompt (question: \"{q}\")\n",
        "```\n" + prompt + "\n```\n",
        "mock_llm output:\n",
        "```\n" + a1 + "\n```\n",
        f"With sufficient=False the same question returns exactly: {refusal}\n",
    ])
    return md


OUT_OF_SCOPE = ["What is the capital of Australia?", "Recommend a good laptop under 60000 rupees",
                "How do I invest in mutual funds?"]
RAG_PATH = os.path.join("src", "rag.py")


def choose_min_score(in_scores, out_scores):
    """Midpoint of the highest out-of-scope and lowest in-scope top-1 score if they separate, else the
    lowest 2-decimal value that refuses every out-of-scope query. Returns (value, rule text)."""
    hi_out, lo_in = max(out_scores), min(in_scores)
    if hi_out < lo_in:
        v = round((hi_out + lo_in) / 2, 2)
        return v, (f"the two groups separate (highest out-of-scope top-1 {hi_out:.4f} < lowest in-scope top-1 "
                   f"{lo_in:.4f}), so MIN_SCORE is their midpoint {(hi_out + lo_in) / 2:.4f} rounded to 2 decimals")
    v = round(math.floor(hi_out * 100) / 100 + 0.01, 2)
    return v, (f"the groups overlap (highest out-of-scope top-1 {hi_out:.4f} >= lowest in-scope top-1 "
               f"{lo_in:.4f}), so MIN_SCORE is the lowest 2-decimal value above the highest out-of-scope score")


def write_min_score(value, path=RAG_PATH):
    text = open(path, encoding="utf-8").read()
    new = f"MIN_SCORE = {value}  # set by the hallucination check (python -m src.rag)"
    text, n = re.subn(r"^MIN_SCORE = .*$", new, text, count=1, flags=re.M)
    assert n == 1
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def hallucination_section():
    from src.llm import REFUSAL
    global MIN_SCORE
    in_scores = [retrieve(q, 1)[0]["score"] for _, q, _ in QUESTIONS]
    out_scores = [retrieve(q, 1)[0]["score"] for q in OUT_OF_SCOPE]
    value, rule = choose_min_score(in_scores, out_scores)
    write_min_score(value)
    MIN_SCORE = value
    src_text = open(RAG_PATH, encoding="utf-8").read()
    assert f"MIN_SCORE = {value}  #" in src_text
    rows, in_correct, in_refused, out_refused = [], 0, 0, 0
    for n, q, correct in QUESTIONS:
        r = answer(q)
        ok = r["sufficient"] and r["answer"].endswith(f"[{correct}]")
        in_correct += ok
        in_refused += (not r["sufficient"])
        rows.append({"type": f"in-scope #{n}", "query": q, "top-1 policy": r["top1_policy"],
                     "score": f"{r['top1_score']:.4f}", "sufficient": "yes" if r["sufficient"] else "no",
                     "answer": r["answer"], "correct?": f"yes (expected {correct})" if ok else f"no (expected {correct})"})
    for q in OUT_OF_SCOPE:
        r = answer(q)
        ok = r["answer"] == REFUSAL
        assert ok, (q, r)
        out_refused += ok
        rows.append({"type": "out-of-scope", "query": q, "top-1 policy": r["top1_policy"],
                     "score": f"{r['top1_score']:.4f}", "sufficient": "yes" if r["sufficient"] else "no",
                     "answer": r["answer"], "correct?": "yes (refused)" if ok else "no"})
    assert out_refused == 3
    ev = pd.DataFrame({"group": ["in-scope (12)", "out-of-scope (3)"],
                       "lowest top-1": [f"{min(in_scores):.4f}", f"{min(out_scores):.4f}"],
                       "highest top-1": [f"{max(in_scores):.4f}", f"{max(out_scores):.4f}"]})
    md = "\n".join([
        "## Hallucination check\n",
        "answer(query) retrieves the top 3 chunks, marks the context sufficient only if the top-1 cosine score is at "
        "least MIN_SCORE, builds the prompt and calls mock_llm. All 12 in-scope questions and 3 out-of-scope "
        "questions were run.\n",
        pd.DataFrame(rows).to_markdown(index=False, disable_numparse=True) + "\n",
        "### MIN_SCORE and the evidence for it\n",
        ev.to_markdown(index=False, disable_numparse=True) + "\n",
        f"Rule: {rule}. **MIN_SCORE = {value}** (stored in src/rag.py).\n",
        "Limitation: MIN_SCORE was tuned on these same 15 queries, so the clean separation is not evidence that it "
        "will hold on new questions; with only 3 out-of-scope examples the margin is thin evidence.\n",
        "### Results\n",
        f"- In-scope questions whose answer cites the correct policy ID: {in_correct} of {len(QUESTIONS)}.",
        f"- In-scope questions wrongly refused by MIN_SCORE: {in_refused} of {len(QUESTIONS)}.",
        f"- Out-of-scope questions answered with exactly \"{REFUSAL}\": {out_refused} of {len(OUT_OF_SCOPE)} "
        "(asserted).",
        f"- The {len(QUESTIONS) - in_correct - in_refused} remaining in-scope answers are confident but cite the "
        "wrong policy: the threshold cannot catch retrieval errors where the top-1 score is high, only "
        "out-of-scope questions with low scores.\n",
    ])
    return md


def rag_vs_finetuning_section(sec_store, df):
    p01 = next(c["text"] for c in sec_store if c["policy_id"] == "P01")
    limits = re.findall(r"(\d+) minutes", p01)
    choice = json.load(open(os.path.join("models", "ticket_classifier_choice.json"), encoding="utf-8"))
    macro = choice["test_macro_f1"][choice["chosen"]]
    n_ok = int(df["sem_hit1"].sum())
    n_train = int((pd.read_csv(os.path.join("data", "processed", "ticket_split.csv"))["split"] == "train").sum())
    lines = [
        f"1. The care handbook changes often: for example P01 sets late-delivery credits at {limits[0]} and "
        f"{limits[1]} minutes, and those limits can be revised at any time.",
        f"2. With retrieval, editing data/raw/policies.md and re-running src.rag re-embeds all {len(sec_store)} "
        "policy chunks, and the next answer reflects the change immediately.",
        "3. Every retrieval answer ends with the policy ID it came from, so a reader can check it against the "
        "handbook; a fine-tuned model has the text spread across its weights and cannot point to a source.",
        "4. Retraining or fine-tuning is slow, needs labelled question-and-answer examples for each change, and "
        "keeps serving the old limits until it is retrained, which is a risk for amounts customers rely on.",
        f"5. Retrieval is not perfect (top-1 was correct for {n_ok} of {len(df)} labelled questions), but a wrong "
        "answer is visible with its citation and is fixed by editing text, not by retraining.",
        f"6. A trained model is the better tool for ticket routing (Part C): the label set is fixed (six "
        f"categories) and the {choice['name']} learned it from {n_train} labelled training tickets, reaching a test macro-F1 of "
        f"{macro:.4f}, and there is no document to quote for it.",
        "7. Refund-risk scoring (Part B) is the same kind of task: a numeric prediction learned from many labelled "
        "orders, which no policy paragraph can answer.",
    ]
    return "## RAG versus fine-tuning\n\n" + "\n".join(lines) + "\n"


def main():
    text = read_handbook()
    write_section(REPORT_PATH, "chunking", chunking_section(text))
    sec_store, fix_store, v_sec, v_fix = build_stores(text)
    write_section(REPORT_PATH, "embeddings_store", embeddings_section(v_sec, v_fix, sec_store, fix_store))
    write_section(REPORT_PATH, "prompt_llm", prompt_section())
    write_section(REPORT_PATH, "hallucination", hallucination_section())
    df = evaluate(sec_store, fix_store, section_chunks(text))
    write_section(REPORT_PATH, "retrieval_eval", evaluation_section(df))
    write_section(REPORT_PATH, "rag_vs_finetuning", rag_vs_finetuning_section(sec_store, df))
    print("sections written:", REPORT_PATH)


if __name__ == "__main__":
    main()
