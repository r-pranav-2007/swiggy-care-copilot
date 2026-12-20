"""Policy chunking, embeddings, retrieval and retrieval evaluation (Part D). Run: python -m src.rag"""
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


def main():
    text = read_handbook()
    write_section(REPORT_PATH, "chunking", chunking_section(text))
    print(open(REPORT_PATH, encoding="utf-8").read())


if __name__ == "__main__":
    main()
