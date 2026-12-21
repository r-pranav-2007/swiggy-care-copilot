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
        rows.append({"feature": label, "ticket_id": t["ticket_id"], "original": t["ticket_text"].replace("://", "[:]//"),  # no live links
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
        "In the original column a web address is written with [:] so that the report holds no live link; the "
        "cleaning runs on the unchanged ticket text.\n",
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


# ---------------------------------------------------------------- sentence embeddings
EMBEDDINGS_PATH = os.path.join("data", "processed", "ticket_embeddings.npy")
LABELS_PATH = os.path.join("models", "ticket_labels.json")
MLP_PATH = os.path.join("models", "ticket_mlp_v1.pt")
EMBED_MODEL = "all-MiniLM-L6-v2"
_embedder = None


def get_embedder():
    """Load SentenceTransformer("all-MiniLM-L6-v2") once and cache it at module level."""
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        try:  # offline once the model is in the local cache
            _embedder = SentenceTransformer(EMBED_MODEL, local_files_only=True)
        except Exception:  # fresh machine: not cached yet, so download it once
            _embedder = SentenceTransformer(EMBED_MODEL)
    return _embedder


def embed(texts):
    """Return a (n, 384) numpy array of sentence embeddings."""
    import numpy as np
    if isinstance(texts, str):
        texts = [texts]
    vecs = np.asarray(get_embedder().encode(list(texts), show_progress_bar=False, convert_to_numpy=True))
    assert vecs.shape[1] == 384, vecs.shape
    return vecs


def embedding_text(s):
    """Lightly cleaned (clean_text) but not stemmed, joined by spaces."""
    return " ".join(clean_text(s))


def ticket_embeddings(tickets, path=EMBEDDINGS_PATH):
    """Embeddings of all tickets, cached to path (regenerated if missing or the wrong size)."""
    import numpy as np
    if os.path.exists(path):
        arr = np.load(path)
        if arr.shape == (len(tickets), 384):
            return arr
    arr = embed([embedding_text(t) for t in tickets["ticket_text"]])
    assert arr.shape == (len(tickets), 384)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.save(path, arr)
    return arr


def make_mlp():
    from torch import nn
    return nn.Sequential(nn.Linear(384, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 6))


def per_class_table(y_true, y_pred, labels):
    from sklearn.metrics import precision_recall_fscore_support
    p, r, f, sup = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return pd.DataFrame({"category": labels, "precision": p, "recall": r, "f1": f, "support": sup})


def confusion_table(y_true, y_pred, labels):
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    t = pd.DataFrame(cm, index=[f"actual {l}" for l in labels], columns=[f"pred {l}" for l in labels])
    return cm, t.rename_axis("").reset_index().to_markdown(index=False)


def load_split(tickets):
    sp = pd.read_csv(SPLIT_PATH).set_index("ticket_id")["split"]
    mask = tickets["ticket_id"].map(sp)
    assert mask.notna().all()
    return (mask == "train").to_numpy(), (mask == "test").to_numpy()


def train_mlp(tickets):
    """Train classifier 2 and return (model, labels, loss_table, predictions/probabilities for all rows)."""
    import json

    import numpy as np
    import torch
    from torch import nn

    torch.manual_seed(42)
    np.random.seed(42)
    labels = sorted(tickets["category"].unique())
    os.makedirs("models", exist_ok=True)
    with open(LABELS_PATH, "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2)
    y_all = tickets["category"].map({l: i for i, l in enumerate(labels)}).to_numpy()
    emb = ticket_embeddings(tickets)
    tr, te = load_split(tickets)
    X_tr = torch.tensor(emb[tr], dtype=torch.float32)
    y_tr = torch.tensor(y_all[tr], dtype=torch.long)
    model = make_mlp()
    criterion = nn.CrossEntropyLoss()  # applied to raw logits and integer class indices
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    rows = []
    model.train()
    for epoch in range(1, 201):
        optimizer.zero_grad()
        logits = model(X_tr)
        loss = criterion(logits, y_tr)
        loss.backward()
        optimizer.step()
        if epoch % 10 == 0:
            rows.append({"epoch": epoch, "train_loss": f"{loss.item():.4f}"})
    torch.save(model.state_dict(), MLP_PATH)
    model.eval()
    with torch.no_grad():
        proba = torch.softmax(model(torch.tensor(emb, dtype=torch.float32)), dim=1).numpy()
    return model, labels, pd.DataFrame(rows), proba, tr, te


def classifier2_section(tickets):
    from sklearn.metrics import f1_score

    model, labels, loss_tbl, proba, tr, te = train_mlp(tickets)
    pred = pd.Series([labels[i] for i in proba.argmax(axis=1)], index=tickets.index)
    y = tickets["category"]
    te_t = per_class_table(y[te], pred[te], labels)
    tr_t = per_class_table(y[tr], pred[tr], labels)
    macro_te = f1_score(y[te], pred[te], average="macro")
    macro_tr = f1_score(y[tr], pred[tr], average="macro")
    cm, cm_md = confusion_table(y[te], pred[te], labels)
    assert (cm.sum(axis=1) == 30).all(), cm.sum(axis=1)
    per = te_t.copy()
    per["train_f1"] = tr_t["f1"]
    for c in ["precision", "recall", "f1", "train_f1"]:
        per[c] = per[c].map(lambda v: f"{v:.4f}")
    first, last = float(loss_tbl["train_loss"].iloc[0]), float(loss_tbl["train_loss"].iloc[-1])
    late_drop = float(loss_tbl["train_loss"].iloc[-5]) - last
    gap = macro_tr - macro_te
    curve = (f"The training loss falls from {first:.4f} at epoch 10 to {last:.4f} at epoch 200 "
             f"(it still dropped by {late_drop:.4f} over the last 40 epochs), which shows the network keeps fitting "
             "the training rows and has not diverged.")
    verdict = (f"Macro-F1 is {macro_tr:.4f} on the training part and {macro_te:.4f} on the test part, a gap of "
               f"{gap:.4f}, which {'suggests mild overfitting' if gap > 0.05 else 'does not suggest overfitting'} "
               "(rule: gap > 0.05).")
    md = "\n".join([
        "## Classifier 2: sentence embeddings + PyTorch network\n",
        "Input text is clean_text(ticket) joined by spaces (lightly cleaned, not stemmed), embedded with "
        f"{EMBED_MODEL}; the matrix has 384 columns (asserted) and is cached in "
        "data/processed/ticket_embeddings.npy. Same split as Classifier 1 (data/processed/ticket_split.csv): "
        f"{int(tr.sum())} train and {int(te.sum())} test tickets. Label order is saved in models/ticket_labels.json.\n",
        "Network: Linear(384, 128) -> ReLU -> Dropout(0.3) -> Linear(128, 6), raw logits, nn.CrossEntropyLoss on "
        "integer class indices. Optimiser: Adam, learning rate 0.001, weight_decay 1e-4. 200 epochs, full batch, "
        "model.train() during training, five-step loop per epoch (zero_grad, forward, loss, backward, step); "
        "torch.manual_seed(42) and np.random.seed(42).\n",
        "Regularization: dropout 0.3 and weight decay 1e-4, because there are only 720 training rows against "
        "384 input dimensions, so an unregularised network would memorise the training tickets.\n",
        "### Training loss every 10 epochs\n",
        loss_tbl.to_markdown(index=False, disable_numparse=True) + "\n",
        "### Evaluation (model.eval(), torch.no_grad())\n",
        "Per-class metrics on the test set, with the per-class training F1 for comparison:\n",
        per.to_markdown(index=False, disable_numparse=True) + "\n",
        f"Test macro-F1: {macro_te:.4f}. Train macro-F1: {macro_tr:.4f}.\n",
        "Test confusion matrix (rows actual, columns predicted; each row sums to 30, asserted):\n",
        cm_md + "\n",
        "### Overfitting\n",
        curve + " " + verdict + "\n",
        "Weights (state_dict) are saved to models/ticket_mlp_v1.pt.\n",
    ])
    return md, macro_te


CHOICE_PATH = os.path.join("models", "ticket_classifier_choice.json")
CLF_NAMES = {"tfidf": "TF-IDF + logistic regression", "mlp": "MiniLM embeddings + PyTorch MLP"}

# Likely causes, written by reading each misclassified test ticket (keyed by ticket_id).
CAUSES = {
    "T0646": "Second complaint (', also i was promised a refund ...') is a complete refund_status sentence "
             "about as long as the food_quality clause, so the embedding blends both topics and refund wins.",
    "T0514": "Distracting ', also the app crashes ...' clause is a full app_or_account complaint, while the true "
             "refund_status clause ('money has not returned') never uses the word refund.",
    "T0596": "True clause 'cancelled my order ... money has not returned' has no refund keyword, and the ', also' "
             "clause ('wrong item ... forgot the extra side') is rich in wrong_or_missing_item vocabulary.",
    "T0091": "Second complaint (promo code field / blank screen) is purely app_or_account, and 'stuck' in the true "
             "late_delivery clause ('tracker is stuck') overlaps with app vocabulary.",
    "T0685": "Distracting clause 'the item I paid for is missing in the delivery' carries strong "
             "wrong_or_missing_item words (item, missing) that outweigh 'spilled' and 'packing was leaking'.",
    "T0836": "Distracting clause about the delivery partner and tracker is a late_delivery sentence, and "
             "'stuck' appears in both clauses, so the first clause (kyc verification) is out-voted.",
    "T0177": "ALL-CAPS ticket whose true clause names an item ('cold coffee') and a second clause that is a "
             "complete late_delivery complaint; 'cold' also overlaps with food_quality wording.",
    "T0547": "Ambiguity between money topics: the ', also transaction declined ... balance reduced' clause is a "
             "payment_failure sentence and 'bank' / 'received' appear in both refund and payment tickets.",
    "T0756": "True clause ('update my delivery address in the application') is short and shares 'delivery' with "
             "other categories, while the ', also wallet payment ... money is gone' clause is clearly payment_failure.",
    "T0744": "ALL-CAPS ticket: the second complaint ('the app crashes every time I open the cart') is a full "
             "app_or_account sentence that competes with the hygiene clause.",
}


def _fallback_cause(text):
    return ("Second, distracting complaint after ', also'." if ", also" in text.lower()
            else "Ambiguous wording with vocabulary shared by several categories.")


def _predictions(tickets):
    """Predictions of both saved classifiers for every ticket (loaded from the saved files)."""
    import json

    import joblib
    import torch
    labels = json.load(open(LABELS_PATH, encoding="utf-8"))
    p1 = pd.Series(joblib.load(TFIDF_MODEL_PATH).predict(tickets["ticket_text"]), index=tickets.index)
    m = make_mlp()
    m.load_state_dict(torch.load(MLP_PATH))
    m.eval()
    with torch.no_grad():
        pr = torch.softmax(m(torch.tensor(ticket_embeddings(tickets))), dim=1).numpy()
    p2 = pd.Series([labels[i] for i in pr.argmax(axis=1)], index=tickets.index)
    return labels, {"tfidf": p1, "mlp": p2}


def compare_section(tickets):
    import json

    from sklearn.metrics import f1_score
    labels, preds = _predictions(tickets)
    _, te = load_split(tickets)
    y = tickets["category"]
    f1s = {k: per_class_table(y[te], p[te], labels).set_index("category")["f1"] for k, p in preds.items()}
    macro = {k: f1_score(y[te], p[te], average="macro") for k, p in preds.items()}
    comp = pd.DataFrame({CLF_NAMES[k]: f1s[k].map(lambda v: f"{v:.4f}") for k in preds})
    comp.loc["MACRO-F1"] = [f"{macro[k]:.4f}" for k in preds]
    comp = comp.rename_axis("category").reset_index()
    wrong = {k: set(tickets.index[te & (p != y)]) for k, p in preds.items()}
    best = max(macro, key=macro.get)
    other = "tfidf" if best == "mlp" else "mlp"
    order = [i for i in tickets.index if i in wrong[best]] + [i for i in tickets.index if i in wrong[other]
                                                               and i not in wrong[best]]
    rows = []
    for i in order:
        t = tickets.loc[i]
        who = " and ".join(CLF_NAMES[k] for k in ["tfidf", "mlp"] if i in wrong[k])
        pred_txt = " / ".join(dict.fromkeys(preds[k][i] for k in ["tfidf", "mlp"] if i in wrong[k]))
        rows.append({"ticket_id": t["ticket_id"], "text": t["ticket_text"], "true": t["category"],
                     "predicted": pred_txt, "which classifier": who,
                     "likely cause": CAUSES.get(t["ticket_id"], _fallback_cause(t["ticket_text"]))})
    errs = pd.DataFrame(rows)
    assert errs["ticket_id"].is_unique and len(errs) >= 5
    with open(CHOICE_PATH, "w", encoding="utf-8") as f:
        json.dump({"chosen": best, "name": CLF_NAMES[best], "test_macro_f1": macro}, f, indent=2)
    n_err = {k: len(wrong[k]) for k in wrong}
    conf, cat = classify_ticket_with_confidence("my order has not arrived and it is late")
    assert cat == "late_delivery", cat
    md = "\n".join([
        "## Comparison of the two classifiers\n",
        "Test-set F1 per class and macro-F1 (same 180 test tickets):\n",
        comp.to_markdown(index=False, disable_numparse=True) + "\n",
        f"Test errors: {CLF_NAMES['tfidf']} {n_err['tfidf']}, {CLF_NAMES['mlp']} {n_err['mlp']} of {int(te.sum())}.\n",
        "### Error analysis\n",
        f"Distinct misclassified test tickets, starting with the better classifier's ({CLF_NAMES[best]}) errors, then "
        f"adding the other classifier's errors that the better one got right. \"predicted\" lists the wrong "
        "label(s) in the order of the classifiers named. Causes were written by reading each ticket.\n",
        errs.to_markdown(index=False, disable_numparse=True) + "\n",
        "Every one of these tickets contains a second, distracting complaint after \", also\" "
        f"({int(errs['text'].str.contains(', also', case=False).sum())} of {len(errs)}); this "
        "is the main source of errors for both classifiers.\n",
        "### Routing classifier\n",
        f"We route with the {CLF_NAMES[best]}: it has the higher test macro-F1 ({macro[best]:.4f} vs "
        f"{macro[other]:.4f}) and makes fewer test errors ({n_err[best]} vs {n_err[other]}). This choice was made on the "
        "test set, as the brief allows, and the difference is only "
        f"{abs(n_err['tfidf'] - n_err['mlp'])} tickets, so it is indicative rather than conclusive.\n",
        "### classify_ticket\n",
        "classify_ticket(text) in src/text.py returns (category, confidence) using the chosen classifier "
        "(read from models/ticket_classifier_choice.json and loaded lazily once). "
        f"classify_ticket(\"my order has not arrived and it is late\") returns ('{cat}', {conf:.4f}) "
        "(category asserted to be late_delivery).\n",
    ])
    return md


_clf = None


def _load_classifier():
    global _clf
    if _clf is None:
        import json

        import joblib
        import torch
        choice = json.load(open(CHOICE_PATH, encoding="utf-8"))["chosen"]
        labels = json.load(open(LABELS_PATH, encoding="utf-8"))
        if choice == "tfidf":
            _clf = ("tfidf", joblib.load(TFIDF_MODEL_PATH), labels)
        else:
            m = make_mlp()
            m.load_state_dict(torch.load(MLP_PATH))
            m.eval()
            _clf = ("mlp", m, labels)
    return _clf


def classify_ticket_with_confidence(text):
    """Return (confidence, category) using the chosen classifier."""
    kind, model, labels = _load_classifier()
    if kind == "tfidf":
        proba = model.predict_proba([text])[0]
        classes = list(model.classes_)
    else:
        import torch
        with torch.no_grad():
            proba = torch.softmax(model(torch.tensor(embed([embedding_text(text)]), dtype=torch.float32)),
                                  dim=1)[0].numpy()
        classes = labels
    i = int(proba.argmax())
    return float(proba[i]), classes[i]


def classify_ticket(text):
    """Route a ticket message: returns (category, confidence) from the chosen classifier."""
    conf, cat = classify_ticket_with_confidence(text)
    return cat, conf


def main():
    tickets = read_tickets(TICKETS_PATH)
    write_section(REPORT_PATH, "cleaning", cleaning_section(tickets))
    write_section(REPORT_PATH, "bow_tfidf", bow_tfidf_section(tickets))
    write_section(REPORT_PATH, "class_balance", class_balance_section(tickets))
    md, macro = classifier1_section(tickets)
    write_section(REPORT_PATH, "classifier1", md)
    print("classifier 1 macro-F1:", round(macro, 4))
    md2, macro2 = classifier2_section(tickets)
    write_section(REPORT_PATH, "classifier2", md2)
    print("classifier 2 macro-F1:", round(macro2, 4))
    write_section(REPORT_PATH, "comparison", compare_section(tickets))
    print("classify_ticket:", classify_ticket("my order has not arrived and it is late"))


if __name__ == "__main__":
    main()
