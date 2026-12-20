"""Model training for refund risk (Part B tasks 2-4). Run: python -m src.train"""
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from xgboost import XGBClassifier

from src.features import DISTANCE_LABELS
from src.report_utils import write_section

MODEL_TABLE_PATH = os.path.join("data", "processed", "orders_model.csv")
FEATURE_COLUMNS_PATH = os.path.join("models", "feature_columns.json")
REPORT_PATH = os.path.join("docs", "modelling_report.md")
SEGMENT_IDS = [0, 1, 2]
TARGET = "refund_requested"
DROP_COLS = ["order_id", "customer_id", TARGET]
MODEL_V1_PATH = os.path.join("models", "model_v1.pkl")
RANDOM_STATE = 42


def get_feature_matrix(df):
    """Model matrix from orders_model rows: fixed one-hot for distance_band and segment, int 0/1."""
    X = df.drop(columns=[c for c in DROP_COLS if c in df.columns] + ["distance_band", "segment"]).copy()
    X["is_high_value_order"] = X["is_high_value_order"].astype(int)
    for b in DISTANCE_LABELS:
        X[f"distance_band_{b}"] = (df["distance_band"] == b).astype(int)
    for s in SEGMENT_IDS:
        X[f"segment_{s}"] = (df["segment"] == s).astype(int)
    return X


def load_split():
    df = pd.read_csv(MODEL_TABLE_PATH)
    X, y = get_feature_matrix(df), df[TARGET]
    return train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)


def split_section(y_tr, y_te):
    rows = []
    for name, y in [("train", y_tr), ("test", y_te)]:
        rows.append({"part": name, "rows": len(y), "no_refund (0)": int((y == 0).sum()),
                     "refund (1)": int((y == 1).sum()), "refund_rate_pct": f"{y.mean() * 100:.3f}"})
    t = pd.DataFrame(rows)
    md = ("## Train/test split\n\n80/20 split with random_state=42, stratified on refund_requested.\n\n"
          + t.to_markdown(index=False, disable_numparse=True) + "\n")
    return md, t


def make_logreg():
    """Scaler is fitted on the training data only (inside the pipeline); no class weighting."""
    return Pipeline([("scaler", StandardScaler()),
                     ("clf", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE))])


def test_metrics(model, X_te, y_te, threshold=0.5):
    proba = model.predict_proba(X_te)[:, 1]
    pred = (proba >= threshold).astype(int)
    return {"precision": precision_score(y_te, pred, zero_division=0),
            "recall": recall_score(y_te, pred), "f1": f1_score(y_te, pred),
            "roc_auc": roc_auc_score(y_te, proba)}


def confusion_md(y_true, pred):
    cm = confusion_matrix(y_true, pred, labels=[0, 1])
    t = pd.DataFrame(cm, index=["actual 0", "actual 1"], columns=["predicted 0", "predicted 1"])
    return t.rename_axis("").reset_index().to_markdown(index=False)


def baselines_section(X_tr, X_te, y_tr, y_te):
    acc = accuracy_score(y_te, np.zeros(len(y_te), dtype=int))
    lr = make_logreg().fit(X_tr, y_tr)
    m = test_metrics(lr, X_te, y_te)
    pred = lr.predict(X_te)
    md = "\n".join([
        "## Baselines\n",
        "### Always predict no refund\n",
        f"Test accuracy of a model that always predicts \"no refund\": {acc:.4f} "
        f"({int((y_te == 0).sum())} of {len(y_te)} test orders), while it catches 0 of "
        f"{int(y_te.sum())} refunds.\n",
        f"Accuracy is a poor measure here because only {y_te.mean() * 100:.2f}% of orders are refunds, so a "
        f"model that never flags anything already scores {acc * 100:.2f}% accuracy. The cost of the problem "
        "sits entirely in the minority class, which accuracy barely sees, so precision, recall, F1 and ROC AUC "
        "are used instead.\n",
        "### Logistic regression (StandardScaler + LogisticRegression, max_iter=2000, no class weighting)\n",
        "Test-set confusion matrix at threshold 0.5:\n",
        confusion_md(y_te, pred) + "\n",
        pd.DataFrame([m]).round(4).to_markdown(index=False) + "\n",
    ])
    return md, m, acc


def make_rf():
    return RandomForestClassifier(n_estimators=300, oob_score=True, random_state=RANDOM_STATE, n_jobs=-1)


def make_xgb():
    return XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, eval_metric="logloss",
                         random_state=RANDOM_STATE, n_jobs=-1)


def ensembles_section(X_tr, X_te, y_tr, y_te):
    models = {"Logistic regression": make_logreg(), "Random forest": make_rf(), "XGBoost": make_xgb()}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows, sentences = [], []
    for name, mdl in models.items():
        cv_scores = cross_val_score(mdl, X_tr, y_tr, cv=cv, scoring="roc_auc")
        mdl.fit(X_tr, y_tr)
        m = test_metrics(mdl, X_te, y_te)
        train_auc = roc_auc_score(y_tr, mdl.predict_proba(X_tr)[:, 1])
        gap = train_auc - cv_scores.mean()
        rows.append({"model": name, **m, "train_auc": train_auc, "cv_auc_mean": cv_scores.mean(),
                     "cv_auc_std": cv_scores.std(), "gap": gap})
        verdict = "suggests overfitting" if gap > 0.05 else "does not suggest overfitting"
        sentences.append(f"- {name}: train AUC {train_auc:.4f} vs cross-validated AUC {cv_scores.mean():.4f} "
                         f"(gap {gap:.4f}), which {verdict} (rule: gap > 0.05).")
    res = pd.DataFrame(rows)
    best = res.loc[res["cv_auc_mean"].idxmax(), "model"]
    joblib.dump(models[best], MODEL_V1_PATH)
    shown = res.copy()
    for c in shown.columns[1:]:
        shown[c] = shown[c].map(lambda v: f"{v:.4f}")
    oob = models["Random forest"].oob_score_
    md = "\n".join([
        "## Ensembles and cross-validation\n",
        "Test metrics at threshold 0.5; train AUC is on the training part; CV is 5-fold "
        "StratifiedKFold(shuffle=True, random_state=42) ROC AUC on the training part only; "
        "gap = train AUC - CV mean AUC.\n",
        shown.to_markdown(index=False, disable_numparse=True) + "\n",
        "### Overfitting check\n",
        "\n".join(sentences) + "\n",
        "### Untuned baseline kept as model_v1\n",
        f"{best} has the highest cross-validated mean ROC AUC ({res['cv_auc_mean'].max():.4f}) among the "
        "three untuned models, so it is saved as models/model_v1.pkl. The choice uses cross-validation on "
        "the training part, not the test set.\n",
        f"Random forest out-of-bag score (accuracy): {oob:.4f}.\n",
    ])
    return md, res, best


def main():
    X_tr, X_te, y_tr, y_te = load_split()
    os.makedirs("models", exist_ok=True)
    with open(FEATURE_COLUMNS_PATH, "w", encoding="utf-8") as f:
        json.dump(list(X_tr.columns), f, indent=2)
    md, t = split_section(y_tr, y_te)
    write_section(REPORT_PATH, "split", md)
    print(t.to_string(index=False))
    print("features:", X_tr.shape[1])
    md, m, acc = baselines_section(X_tr, X_te, y_tr, y_te)
    write_section(REPORT_PATH, "baselines", md)
    print("always-no-refund accuracy:", round(acc, 4))
    print({k: round(v, 4) for k, v in m.items()})
    md, res, best = ensembles_section(X_tr, X_te, y_tr, y_te)
    write_section(REPORT_PATH, "ensembles_cv", md)
    print(res.round(4).to_string(index=False))
    print("model_v1:", best)


if __name__ == "__main__":
    main()
