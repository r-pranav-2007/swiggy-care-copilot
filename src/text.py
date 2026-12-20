"""Text cleaning, BoW / TF-IDF and the ticket classifier (Part C). Run: python -m src.text"""
import re
from collections import Counter
from functools import lru_cache

from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_URL = re.compile(r"(?:https?://|www\.)\S+")
_ORDER_REF = re.compile(r"\border\s*#\s*ord\d+|#ord\d+|\bord\d{3,}\b")  # before generic hashtags
_MENTION = re.compile(r"@\w+")
_HASHTAG = re.compile(r"#\w+")
_NON_LETTER = re.compile(r"[^a-z\s]")  # punctuation and digits
_stemmer = PorterStemmer()


def clean_text(s):
    """Lowercase, strip URLs / order references / mentions / hashtags, drop punctuation and digits.

    Returns a list of tokens.
    """
    s = str(s).lower()
    s = _URL.sub(" ", s)
    s = _ORDER_REF.sub(" ", s)
    s = _MENTION.sub(" ", s)
    s = _HASHTAG.sub(" ", s)
    s = _NON_LETTER.sub(" ", s)
    return s.split()


@lru_cache(maxsize=None)
def _stem(word):
    return _stemmer.stem(word)


def preprocess(s):
    """clean_text, then remove English stop words, then Porter-stem. Returns a list of tokens."""
    return [_stem(t) for t in clean_text(s) if t not in ENGLISH_STOP_WORDS]


def preprocess_str(s):
    return " ".join(preprocess(s))


# ---------------------------------------------------------------- report helpers
import os  # noqa: E402

import pandas as pd  # noqa: E402

from src.data import read_tickets  # noqa: E402
from src.report_utils import write_section  # noqa: E402

TICKETS_PATH = os.path.join("data", "raw", "tickets.csv")
REPORT_PATH = os.path.join("docs", "text_report.md")
_BAD = re.compile(r"[\d@#]|http|www|ord\d|[^\w]|_")


def check_tokens(tickets):
    """Assert no cleaned token contains a digit, punctuation, http, www, @, # or ord+digits."""
    for text in tickets["ticket_text"]:
        for fn in (clean_text, preprocess):
            for tok in fn(text):
                assert not _BAD.search(tok), (text, tok)
    return len(tickets)


def pick_examples(tickets):
    conds = [("web address", lambda t: "http" in t.lower()),
             ("mention and hashtag", lambda t: "@" in t and "#" in t),
             ("order reference", lambda t: re.search(r"order #ord\d+", t, re.I) is not None),
             ("ALL CAPS", lambda t: t.isupper()),
             ("ends with !!!", lambda t: t.endswith("!!!"))]
    rows, used = [], set()
    for label, fn in conds:
        hit = tickets[[fn(t) and i not in used for i, t in zip(tickets.index, tickets["ticket_text"])]]
        assert len(hit), label
        i = hit.index[0]
        used.add(i)
        t = tickets.loc[i]
        rows.append({"feature": label, "ticket_id": t["ticket_id"], "original": t["ticket_text"],
                     "clean_text": " ".join(clean_text(t["ticket_text"])),
                     "preprocess (stop words removed + stemmed)": " ".join(preprocess(t["ticket_text"]))})
    return pd.DataFrame(rows)


def stem_vs_lemma(tickets, n=3):
    import nltk
    from nltk.stem import WordNetLemmatizer
    nltk.download("wordnet", quiet=True)  # allowed for this comparison only
    lem = WordNetLemmatizer()
    freq = Counter(t for s in tickets["ticket_text"] for t in clean_text(s) if t not in ENGLISH_STOP_WORDS)
    rows = []
    for w, c in freq.most_common():
        lemma = lem.lemmatize(w, "v")
        if lemma == w:
            lemma = lem.lemmatize(w, "n")
        stem = _stem(w)
        if stem != lemma:
            rows.append({"word": w, "corpus_count": c, "porter_stem": stem, "wordnet_lemma": lemma})
        if len(rows) == n:
            break
    return pd.DataFrame(rows)


def cleaning_section(tickets):
    n_checked = check_tokens(tickets)
    ex = pick_examples(tickets)
    sl = stem_vs_lemma(tickets)
    deliv = {w: _stem(w) for w in ["deliver", "delivered", "delivery", "delivering"]}
    md = "\n".join([
        "## Text cleaning\n",
        "clean_text lowercases first, then removes web addresses, order references (order #ORD...), "
        "mentions and hashtags with regular expressions (order references before generic hashtags), then removes "
        "punctuation and digits and splits into tokens. preprocess then removes scikit-learn English stop words "
        "and applies Porter stemming (NLTK).\n",
        f"Check: all {n_checked} tickets were cleaned and preprocessed; no token contains a digit, punctuation, "
        "\"http\", \"www\", \"@\", \"#\" or \"ord\" followed by digits.\n",
        "### Five tickets before and after cleaning\n",
        ex.to_markdown(index=False, disable_numparse=True) + "\n",
        "### Stemming versus lemmatization (three words from this corpus)\n",
        "The three most frequent corpus words (after stop-word removal) where Porter stemming and WordNet "
        "lemmatization (verb form first, noun otherwise) give different results:\n",
        sl.to_markdown(index=False, disable_numparse=True) + "\n",
        "We chose stemming. For a routing classifier the output only has to be a consistent feature, not a "
        "readable word: stemming is fast, needs no part-of-speech tagging and no dictionary, and it merges "
        "inflected forms into one feature "
        f"(here deliver -> {deliv['deliver']}, delivered -> {deliv['delivered']}, "
        f"delivering -> {deliv['delivering']}, but delivery -> {deliv['delivery']}, so related forms are "
        "merged only where Porter's rules allow it).\n",
    ])
    return md


def main():
    tickets = read_tickets(TICKETS_PATH)
    write_section(REPORT_PATH, "cleaning", cleaning_section(tickets))
    print(open(REPORT_PATH, encoding="utf-8").read())


if __name__ == "__main__":
    main()
