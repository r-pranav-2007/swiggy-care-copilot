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
import math  # noqa: E402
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


def tfidf_manual(corpus, doc_index, term):
    """corpus: list of token lists. tf = count / total terms in the doc; idf = log(N / df) (natural log)."""
    doc = corpus[doc_index]
    df = sum(1 for d in corpus if term in d)
    if not doc or df == 0:
        return 0.0
    return (doc.count(term) / len(doc)) * math.log(len(corpus) / df)


def bow_tfidf_section(tickets):
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
    cv = CountVectorizer(analyzer=preprocess)
    tv = TfidfVectorizer(analyzer=preprocess)
    bow, tfidf = cv.fit_transform(tickets["ticket_text"]), tv.fit_transform(tickets["ticket_text"])
    assert len(cv.vocabulary_) == len(tv.vocabulary_)
    mats = pd.DataFrame([
        {"matrix": "Bag of Words (CountVectorizer)", "shape": str(bow.shape),
         "zero_cells_pct": f"{(1 - bow.nnz / (bow.shape[0] * bow.shape[1])) * 100:.2f}"},
        {"matrix": "TF-IDF (TfidfVectorizer)", "shape": str(tfidf.shape),
         "zero_cells_pct": f"{(1 - tfidf.nnz / (tfidf.shape[0] * tfidf.shape[1])) * 100:.2f}"}])
    corpus = [preprocess(t) for t in tickets["ticket_text"]]
    term = "refund"
    idx = next(i for i, (c, d) in enumerate(zip(tickets["category"], corpus)) if c == "refund_status" and term in d)
    doc, N = corpus[idx], len(corpus)
    count, total = doc.count(term), len(doc)
    tf = count / total
    dfc = sum(1 for d in corpus if term in d)
    idf = math.log(N / dfc)
    product = tf * idf
    assert abs(round(product, 6) - tfidf_manual(corpus, idx, term)) < 1e-6
    steps = pd.DataFrame([
        ("count of term in document", f"{count}"), ("total terms in document", f"{total}"),
        ("tf = count / total", f"{tf:.6f}"), ("N (documents)", f"{N}"),
        ("df (documents containing the term)", f"{dfc}"), ("idf = ln(N / df)", f"{idf:.6f}"),
        ("tf x idf", f"{product:.6f}"), ("tfidf_manual output", f"{tfidf_manual(corpus, idx, term):.6f}")],
        columns=["step", "value"])
    scores = sorted(((tfidf_manual(corpus, idx, w), w) for w in set(doc)), key=lambda x: (-x[0], x[1]))[:5]
    top = pd.DataFrame([{"term": w, "tfidf_manual": f"{sc:.6f}"} for sc, w in scores])
    t = tickets.loc[idx]
    md = "\n".join([
        "## Bag of Words and TF-IDF\n",
        "Both vectorisers use analyzer=preprocess over all 900 tickets (stop words removed, Porter-stemmed).\n",
        f"Vocabulary size: {len(cv.vocabulary_)} terms.\n",
        mats.to_markdown(index=False, disable_numparse=True) + "\n",
        "### Manual TF-IDF (tfidf_manual)\n",
        "tfidf_manual(corpus, doc_index, term): tf = count of the term / total terms in the document; "
        "idf = ln(total documents / documents containing the term).\n",
        f"Ticket {t['ticket_id']} (category {t['category']}): \"{t['ticket_text']}\"\n",
        f"Preprocessed tokens: {' '.join(doc)}\n",
        f"Term: \"{term}\"\n",
        steps.to_markdown(index=False, disable_numparse=True) + "\n",
        f"The product {product:.6f} equals the function output (asserted to within 1e-6).\n",
        "Five highest-scoring terms of this ticket under tfidf_manual:\n",
        top.to_markdown(index=False, disable_numparse=True) + "\n",
        "scikit-learn's TfidfVectorizer uses a smoothed idf, ln((1 + N) / (1 + df)) + 1, and L2-normalises each "
        "row, so its values differ from tfidf_manual by design.\n",
    ])
    return md


def class_balance_section(tickets):
    c = tickets["category"].value_counts().rename_axis("category").reset_index(name="tickets")
    c = c.sort_values("category")
    md = ("## Class balance\n\n" + c.to_markdown(index=False) + f"\n\nTotal tickets: {int(c['tickets'].sum())}; "
          f"the classes are perfectly balanced ({c['tickets'].min()} to {c['tickets'].max()} per category).\n")
    return md


SPLIT_PATH = os.path.join("data", "processed", "ticket_split.csv")
TFIDF_MODEL_PATH = os.path.join("models", "ticket_tfidf_v1.pkl")


def classifier1_section(tickets):
    import subprocess
    import sys

    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline

    import src.text as T  # so the pickled analyzer is src.text.preprocess, not __main__.preprocess

    X, y = tickets["ticket_text"], tickets["category"]
    tr_idx, te_idx = train_test_split(tickets.index, test_size=0.2, random_state=42, stratify=y)
    split = pd.DataFrame({"ticket_id": tickets["ticket_id"],
                          "split": ["test" if i in set(te_idx) else "train" for i in tickets.index]})
    os.makedirs(os.path.dirname(SPLIT_PATH), exist_ok=True)
    split.to_csv(SPLIT_PATH, index=False)
    pipe = Pipeline([("tfidf", TfidfVectorizer(analyzer=T.preprocess)),
                     ("clf", LogisticRegression(max_iter=2000, random_state=42))])
    pipe.fit(X[tr_idx], y[tr_idx])  # vectoriser fitted on the training tickets only
    pred = pipe.predict(X[te_idx])
    labels = sorted(y.unique())
    p, r, f, sup = precision_recall_fscore_support(y[te_idx], pred, labels=labels, zero_division=0)
    per = pd.DataFrame({"category": labels, "precision": p.round(4), "recall": r.round(4),
                        "f1": f.round(4), "support": sup})
    macro = f1_score(y[te_idx], pred, average="macro")
    cm = confusion_matrix(y[te_idx], pred, labels=labels)
    assert (cm.sum(axis=1) == 30).all(), cm.sum(axis=1)
    assert macro >= 0.85, macro
    cm_t = pd.DataFrame(cm, index=[f"actual {l}" for l in labels], columns=[f"pred {l}" for l in labels])
    joblib.dump(pipe, TFIDF_MODEL_PATH)
    # reload in a fresh interpreter to prove the saved pipeline is self-contained
    code = ("import joblib,pandas as pd;m=joblib.load(r'%s');t=pd.read_csv(r'%s');"
            "print(','.join(m.predict(t['ticket_text'].iloc[:5])))" % (TFIDF_MODEL_PATH, TICKETS_PATH))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=os.getcwd(),
                         env={**os.environ, "PYTHONPATH": os.getcwd()})
    assert out.returncode == 0, out.stderr
    fresh = out.stdout.strip().split(",")
    assert fresh == list(joblib.load(TFIDF_MODEL_PATH).predict(X.iloc[:5])), fresh
    md = "\n".join([
        "## Classifier 1: TF-IDF + logistic regression\n",
        f"80/20 split, random_state=42, stratified on category: {len(tr_idx)} train and {len(te_idx)} test "
        f"tickets ({len(te_idx) // len(labels)} per category in the test part). The split is saved in "
        "data/processed/ticket_split.csv so Classifier 2 uses the same split. "
        "Pipeline: TfidfVectorizer(analyzer=preprocess) + LogisticRegression(max_iter=2000, random_state=42); the "
        "vectoriser is fitted on the training tickets only.\n",
        "### Per-class metrics on the test set\n",
        per.to_markdown(index=False) + "\n",
        f"Macro-F1: {macro:.4f}.\n",
        "### Confusion matrix (rows actual, columns predicted)\n",
        cm_t.rename_axis("").reset_index().to_markdown(index=False) + "\n",
        "Each row sums to 30 and macro-F1 is at least 0.85 (both asserted). The fitted pipeline is saved as "
        "models/ticket_tfidf_v1.pkl; it reloads in a fresh Python process and predicts the same labels as the "
        "in-memory pipeline for the first 5 tickets.\n",
    ])
    return md, macro


def main():
    tickets = read_tickets(TICKETS_PATH)
    write_section(REPORT_PATH, "cleaning", cleaning_section(tickets))
    write_section(REPORT_PATH, "bow_tfidf", bow_tfidf_section(tickets))
    write_section(REPORT_PATH, "class_balance", class_balance_section(tickets))
    md, macro = classifier1_section(tickets)
    write_section(REPORT_PATH, "classifier1", md)
    print("classifier 1 macro-F1:", round(macro, 4))


if __name__ == "__main__":
    main()
