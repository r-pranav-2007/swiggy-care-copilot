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


def main():
    text = read_handbook()
    write_section(REPORT_PATH, "chunking", chunking_section(text))
    sec_store, fix_store, v_sec, v_fix = build_stores(text)
    write_section(REPORT_PATH, "embeddings_store", embeddings_section(v_sec, v_fix, sec_store, fix_store))
    print(open(REPORT_PATH, encoding="utf-8").read().split("<!-- BEGIN embeddings_store -->")[1])


if __name__ == "__main__":
    main()
