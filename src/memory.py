"""Conversation memory for the care agent (Part E): buffer, key facts, vector recall and a context guard."""
import re

MAX_CONTEXT_TOKENS = 150  # tokens are approximated as whitespace-separated words

_NAME = re.compile(r"(?i:\bi am|\bmy name is)\s+([A-Z][A-Za-z]+)")
_CITY = re.compile(r"\bfrom\s+([A-Z][A-Za-z]+)")
_ORDER_ID = re.compile(r"\bORD\d{6}\b", re.I)


def count_tokens(text):
    return len(str(text).split())


def extract_facts(text):
    """Key facts found in one message: name, city, last_order_id (only the ones present)."""
    facts = {}
    m = _NAME.search(text)
    if m:
        facts["name"] = m.group(1)
    m = _CITY.search(text)
    if m:
        facts["city"] = m.group(1)
    ids = _ORDER_ID.findall(text)
    if ids:
        facts["last_order_id"] = ids[-1].upper()
    return facts


class Memory:
    """Three parts: the full conversation buffer, key facts, and vector memory of the user's turns."""

    def __init__(self):
        self.buffer = []       # [{"role": "user" | "AI", "text": str, "turn": int}] - never trimmed
        self.key_facts = {}    # name, city, last_order_id - read with .get(key, default)
        self.vectors = []      # [{"turn": int, "text": str, "vector": ndarray}] for user turns only
        self.turn = 0          # number of the latest user turn

    def add_turn(self, role, text):
        """Store a turn. A user turn starts a new turn number; the AI reply shares the number of its question."""
        assert role in ("user", "AI"), role
        if role == "user":
            from src.text import embed
            self.turn += 1
            self.key_facts.update(extract_facts(text))
            self.vectors.append({"turn": self.turn, "text": text, "vector": embed([text])[0]})
        self.buffer.append({"role": role, "text": text, "turn": self.turn})

    def get(self, key, default=None):
        return self.key_facts.get(key, default)

    def recall(self, query, k=2, exclude_turn=None):
        """The k most similar past user turns by cosine similarity: [{turn, text, score}], descending."""
        from src.rag import cosine_sim
        from src.text import embed
        if not self.vectors or not str(query).strip():
            return []
        q = embed([query])[0]
        scored = [{"turn": v["turn"], "text": v["text"], "score": cosine_sim(q, v["vector"])}
                  for v in self.vectors if v["turn"] != exclude_turn]
        return sorted(scored, key=lambda r: -r["score"])[:k]

    def history_for_prompt(self):
        """Most recent buffer turns that fit in MAX_CONTEXT_TOKENS (user and AI turns both count).

        Returns {"turns": [...], "lines": ["user: ...", ...], "tokens": int, "dropped": bool}. Older turns are left
        out of this view only; the buffer, the vectors and the key facts are never deleted.
        """
        view, used = [], 0
        for t in reversed(self.buffer):
            n = count_tokens(f"{t['role']}: {t['text']}")
            if used + n > MAX_CONTEXT_TOKENS:
                break
            view.append(t)
            used += n
        view.reverse()
        return {"turns": view, "lines": [f"{t['role']}: {t['text']}" for t in view], "tokens": used,
                "dropped": len(view) < len(self.buffer)}


if __name__ == "__main__":
    m = Memory()
    for u, a in [("Hi, I am Aarav from Pune.", "Hello Aarav, nice to meet you."),
                 ("My order ORD000266 was very late.", " ".join(["word"] * 100)),
                 ("How do I change my registered mobile number?", " ".join(["word"] * 60)),
                 ("I am so annoyed, my order ord000001 and ORD00026 too", "Sorry to hear that.")]:
        m.add_turn("user", u)
        m.add_turn("AI", a)
    print("key facts:", m.key_facts, "| get('missing', 'n/a') ->", m.get("missing", "n/a"))
    h = m.history_for_prompt()
    print("buffer entries:", len(m.buffer), "| view entries:", len(h["turns"]), "| tokens:", h["tokens"],
          "| dropped:", h["dropped"])
    assert h["tokens"] <= MAX_CONTEXT_TOKENS and len(m.buffer) == 8 and len(m.vectors) == 4
    r = m.recall("update my phone number", k=2, exclude_turn=None)
    print([(x["turn"], round(x["score"], 3)) for x in r])
    r2 = m.recall("update my phone number", k=2, exclude_turn=3)
    assert all(x["turn"] != 3 for x in r2) and r[0]["score"] >= r[1]["score"]
    print("memory checks passed")
