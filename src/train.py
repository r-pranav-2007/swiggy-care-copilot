"""Model training for refund risk (Part B tasks 2-4). Run: python -m src.train"""
import argparse
import hashlib
import json
import os
import re

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV, StratifiedKFold,
                                     cross_val_score, train_test_split)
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
REGISTRY_PATH = os.path.join("models", "model_registry.md")
REGISTRY_DATE = "2026-12-21"
PREDICT_PATH = os.path.join("src", "predict.py")
FP_COST_INR, FN_COST_INR = 15, 120
THRESHOLDS = [0.2, 0.3, 0.4, 0.5]
RF_TUNED_PATH = os.path.join("models", "rf_tuned.pkl")
XGB_TUNED_PATH = os.path.join("models", "xgb_tuned.pkl")
TUNING_RESULTS_PATH = os.path.join("models", "tuning_results.json")
MODEL_V2_PATH = os.path.join("models", "model_v2.pkl")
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


RF_GRID = {"max_depth": [4, 6, 8, None], "min_samples_leaf": [5, 10, 20], "max_features": ["sqrt", 0.5]}
XGB_SPACE = {"max_depth": [2, 3, 4, 5], "learning_rate": [0.01, 0.03, 0.05, 0.1],
             "n_estimators": [100, 200, 300, 500], "subsample": [0.7, 0.85, 1.0],
             "colsample_bytree": [0.7, 0.85, 1.0], "min_child_weight": [1, 5, 10], "reg_lambda": [1, 5, 10]}
XGB_N_ITER = 30


def run_tuning(X_tr, y_tr):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rf = GridSearchCV(RandomForestClassifier(n_estimators=300, oob_score=True, random_state=RANDOM_STATE,
                                             n_jobs=-1), RF_GRID, scoring="roc_auc", cv=cv).fit(X_tr, y_tr)
    xgb = RandomizedSearchCV(XGBClassifier(eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1),
                             XGB_SPACE, n_iter=XGB_N_ITER, scoring="roc_auc", cv=cv,
                             random_state=RANDOM_STATE).fit(X_tr, y_tr)
    return rf, xgb


class CachedSearch:
    """The parts of a fitted search that the report needs (also built from a fresh search)."""

    def __init__(self, best_estimator_, best_params_, best_score_, n_candidates):
        self.best_estimator_ = best_estimator_
        self.best_params_ = best_params_
        self.best_score_ = best_score_
        self.cv_results_ = {"params": [None] * n_candidates}


def _fingerprint(X_tr, y_tr):
    h = hashlib.sha256()
    h.update(pd.util.hash_pandas_object(X_tr, index=False).to_numpy().tobytes())
    h.update(pd.util.hash_pandas_object(y_tr, index=False).to_numpy().tobytes())
    h.update(json.dumps([RF_GRID, XGB_SPACE, XGB_N_ITER], sort_keys=True, default=str).encode())
    return h.hexdigest()


def get_tuning(X_tr, y_tr, retune=False):
    """Load cached tuning (rf_tuned.pkl, xgb_tuned.pkl, tuning_results.json) or run the searches."""
    fp = _fingerprint(X_tr, y_tr)
    cached = all(os.path.exists(p) for p in [RF_TUNED_PATH, XGB_TUNED_PATH, TUNING_RESULTS_PATH])
    if cached and not retune:
        res = json.load(open(TUNING_RESULTS_PATH, encoding="utf-8"))
        if res.get("fingerprint") == fp:
            print("tuning: loaded cached results (use --retune to re-run the searches)")
            return (CachedSearch(joblib.load(RF_TUNED_PATH), res["rf"]["best_params"], res["rf"]["best_score"],
                                 res["rf"]["n_candidates"]),
                    CachedSearch(joblib.load(XGB_TUNED_PATH), res["xgb"]["best_params"], res["xgb"]["best_score"],
                                 res["xgb"]["n_candidates"]))
        print("tuning: cache does not match the current data or search spaces; re-running the searches")
    rf, xgb = run_tuning(X_tr, y_tr)
    out = {"fingerprint": fp}
    for key, srch in [("rf", rf), ("xgb", xgb)]:
        out[key] = {"best_params": srch.best_params_, "best_score": float(srch.best_score_),
                    "n_candidates": len(srch.cv_results_["params"])}
    joblib.dump(rf.best_estimator_, RF_TUNED_PATH)
    joblib.dump(xgb.best_estimator_, XGB_TUNED_PATH)
    with open(TUNING_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("tuning: searches run and cached")
    return (CachedSearch(rf.best_estimator_, rf.best_params_, rf.best_score_, out["rf"]["n_candidates"]),
            CachedSearch(xgb.best_estimator_, xgb.best_params_, xgb.best_score_, out["xgb"]["n_candidates"]))


def tuning_section(rf, xgb, X_te, y_te, lr_cv_auc):
    n_grid = len(rf.cv_results_["params"])
    n_rand = len(xgb.cv_results_["params"])
    space = int(np.prod([len(v) for v in XGB_SPACE.values()]))
    rows = []
    for name, srch in [("Random forest (GridSearchCV)", rf), ("XGBoost (RandomizedSearchCV)", xgb)]:
        m = test_metrics(srch.best_estimator_, X_te, y_te)
        rows.append({"model": name, "best_cv_roc_auc": srch.best_score_, **m})
    res = pd.DataFrame(rows)
    shown = res.copy()
    for c in shown.columns[1:]:
        shown[c] = shown[c].map(lambda v: f"{v:.4f}")
    champ_search, champ_name = (rf, "Random forest") if rf.best_score_ >= xgb.best_score_ else (xgb, "XGBoost")
    other = xgb.best_score_ if champ_name == "Random forest" else rf.best_score_
    diff = champ_search.best_score_ - lr_cv_auc
    comp = ("above" if diff > 0 else "not above")
    md = "\n".join([
        "## Hyperparameter tuning\n",
        "Both searches use the training part only, 5-fold StratifiedKFold(shuffle=True, random_state=42), "
        "scoring=\"roc_auc\".\n",
        "Why ROC AUC: it measures ranking quality independent of any threshold, and unlike accuracy it is not "
        "inflated by the majority class (about 89% of orders are not refunds). The operating threshold is "
        "chosen separately in the threshold step by cost.\n",
        "### Search size\n",
        f"- Random forest grid: {n_grid} combinations x 5 folds = {n_grid * 5} fits (plus one refit).",
        f"- XGBoost randomized search: {n_rand} sampled combinations (n_iter={XGB_N_ITER}) out of {space} "
        f"possible, x 5 folds = {n_rand * 5} fits (plus one refit).\n",
        "### Best parameters\n",
        f"- Random forest: `{rf.best_params_}`",
        f"- XGBoost: `{xgb.best_params_}`\n",
        "### Cross-validated score and test metrics of best_estimator_ (threshold 0.5)\n",
        shown.to_markdown(index=False, disable_numparse=True) + "\n",
        "### Champion\n",
        f"The champion is the {champ_name} (cross-validated ROC AUC {champ_search.best_score_:.4f} vs "
        f"{other:.4f} for the other), chosen by cross-validated score and not by test score; it is saved "
        "as models/model_v2.pkl.\n",
        f"For comparison, the untuned logistic regression had a cross-validated ROC AUC of {lr_cv_auc:.4f}, so the "
        f"tuned champion is {abs(diff):.4f} {comp} it in cross-validation"
        + (", i.e. tuning did not beat the simple baseline.\n" if diff <= 0 else ".\n"),
    ])
    return md, champ_search.best_estimator_, champ_name


def threshold_section(champ, champ_name, X_te, y_te):
    proba = champ.predict_proba(X_te)[:, 1]
    rows = []
    for t in THRESHOLDS:
        pred = (proba >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_te, pred, labels=[0, 1]).ravel()
        rows.append({"threshold": t, "TN": tn, "FP": fp, "FN": fn, "TP": tp,
                     "precision": precision_score(y_te, pred, zero_division=0),
                     "recall": recall_score(y_te, pred), "f1": f1_score(y_te, pred),
                     "cost_inr": int(fp) * FP_COST_INR + int(fn) * FN_COST_INR})
    res = pd.DataFrame(rows)
    best = float(res.loc[res["cost_inr"].idxmin(), "threshold"])
    shown = res.copy()
    for c in ["precision", "recall", "f1"]:
        shown[c] = shown[c].map(lambda v: f"{v:.4f}")
    md = "\n".join([
        "## Decision threshold with cost\n",
        f"Champion ({champ_name}) probabilities on the {len(y_te)} test orders. Cost model: each false positive "
        f"costs INR {FP_COST_INR} (a proactive check on an order that would not have been refunded) and each false "
        f"negative costs INR {FN_COST_INR} (a refund that was not prevented); cost = FP x {FP_COST_INR} + "
        f"FN x {FN_COST_INR}.\n",
        shown.to_markdown(index=False, disable_numparse=True) + "\n",
        f"The cheapest threshold is {best} (total cost INR {int(res['cost_inr'].min())}), recorded as "
        "RISK_THRESHOLD in src/predict.py.\n",
        "Limitation: this threshold was chosen on the test set, which is a known limitation; a separate "
        "validation split would be better.\n",
    ])
    return md, best


def write_risk_threshold(value, path=PREDICT_PATH):
    text = open(path, encoding="utf-8").read()
    new = f"RISK_THRESHOLD = {value}  # cheapest threshold under FP=INR 15, FN=INR 120 (set by src.train)"
    text, n = re.subn(r"^RISK_THRESHOLD = .*$", new, text, flags=re.M)
    assert n == 1, "RISK_THRESHOLD line not found in predict.py"
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


DELAY_FEATURES = {"actual_delivery_min", "delay_min", "delay_ratio"}


def interpretation_section(rf_best, X_tr, X_te, y_tr, y_te):
    scaler = StandardScaler().fit(X_tr)
    Xs = pd.DataFrame(scaler.transform(X_tr), columns=X_tr.columns)
    zero_counts, removed = {}, {}
    for pen, ratio in [("l2", 0), ("l1", 1)]:  # l1_ratio replaces the deprecated penalty argument
        lr = LogisticRegression(C=0.1, l1_ratio=ratio, solver="liblinear", random_state=RANDOM_STATE).fit(Xs, y_tr)
        coef = pd.Series(lr.coef_[0], index=X_tr.columns)
        zero_counts[pen] = int((coef == 0).sum())
        removed[pen] = list(coef.index[coef == 0])
    # random forest: OOB and impurity importance (tuned grid best_estimator_)
    imp = pd.Series(rf_best.feature_importances_, index=X_tr.columns).sort_values(ascending=False)
    top = imp.head(10)
    pi = permutation_importance(rf_best, X_te, y_te, scoring="roc_auc", n_repeats=10,
                                random_state=RANDOM_STATE)
    pim = pd.DataFrame({"mean": pi.importances_mean, "std": pi.importances_std}, index=X_tr.columns)
    tbl = pd.DataFrame({"feature": top.index, "impurity_importance": top.values.round(4)})
    tbl["perm_auc_drop_mean"] = pim.loc[top.index, "mean"].values.round(4)
    tbl["perm_auc_drop_std"] = pim.loc[top.index, "std"].values.round(4)
    tbl["no_real_signal"] = ["yes" if m - 2 * sd <= 0 else "no" for m, sd in
                             zip(pim.loc[top.index, "mean"], pim.loc[top.index, "std"])]
    noise = [f for f, flag in zip(tbl["feature"], tbl["no_real_signal"]) if flag == "yes"]
    lead = list(top.index[:3])
    delay_lead = [f for f in lead if f in DELAY_FEATURES]
    rating_rank = (list(top.index).index("restaurant_rating") + 1) if "restaurant_rating" in top.index else None
    if len(delay_lead) == len(lead):
        lead_txt = (f"The three most important features are {', '.join(lead)}, all delay measures, which makes "
                    "business sense because a late delivery is the most direct cause of a refund request. ")
    elif delay_lead:
        lead_txt = (f"The three most important features are {', '.join(lead)}; {', '.join(delay_lead)} "
                    f"{'is a delay measure' if len(delay_lead) == 1 else 'are delay measures'}, which makes "
                    "business sense because a late delivery is the most direct cause of a refund request. ")
    else:
        lead_txt = (f"The three most important features are {', '.join(lead)}; none is a delay measure, which is "
                    "surprising for refunds driven by late delivery. ")
    sense = lead_txt + (f"restaurant_rating ranks {rating_rank} of the top 10, which also fits: poorly rated "
                        "restaurants produce more complaints." if rating_rank else
                        "restaurant_rating is not in the top 10, which is surprising.")
    noise_sentence = (f"Features in the top 10 with no real signal (mean - 2 x std <= 0 on test ROC AUC drop): "
                      f"{', '.join(noise)}." if noise else
                      "Every one of the top 10 features has mean - 2 x std above 0, so none is flagged as noise.")
    md = "\n".join([
        "## Regularization and interpretation\n",
        "### L1 vs L2 logistic regression\n",
        "Same standardised training data (scaler fitted on the training part), C=0.1, random_state=42, "
        "solver=\"liblinear\". liblinear is used because the default lbfgs solver does not support the L1 penalty "
        "and raises an error. The penalty is set with l1_ratio (0 = L2, 1 = L1) because the penalty argument is "
        "deprecated in scikit-learn 1.8; the coefficients are identical to penalty=\"l2\" / \"l1\".\n",
        f"- L2: {zero_counts['l2']} of {X_tr.shape[1]} coefficients are exactly 0.",
        f"- L1: {zero_counts['l1']} of {X_tr.shape[1]} coefficients are exactly 0.",
        f"- Features removed by L1: {', '.join(removed['l1']) if removed['l1'] else 'none'}.\n",
        "### Random forest (tuned, grid best_estimator_)\n",
        f"Out-of-bag score (accuracy): {rf_best.oob_score_:.4f}.\n",
        "Top 10 impurity importances, with permutation importance on the test set (scoring=\"roc_auc\", "
        "n_repeats=10, random_state=42; the value is the mean drop in AUC when the feature is shuffled; "
        "for reporting only, nothing is chosen from it):\n",
        tbl.to_markdown(index=False, disable_numparse=True) + "\n",
        sense + "\n",
        noise_sentence + "\n",
    ])
    return md


def registry_table(X_te, y_te):
    """One row per saved version, read back from the .pkl files so the registry matches the files."""
    rows = []
    for ver, path in [("v1", MODEL_V1_PATH), ("v2", MODEL_V2_PATH)]:
        mdl = joblib.load(path)
        m = test_metrics(mdl, X_te, y_te)
        est = mdl.named_steps["clf"] if hasattr(mdl, "named_steps") else mdl
        keys = (["C", "max_iter", "solver"] if isinstance(est, LogisticRegression) else
                ["n_estimators", "learning_rate", "max_depth", "subsample", "colsample_bytree",
                 "min_child_weight", "reg_lambda"])
        params = est.get_params()
        hp = ", ".join(f"{k}={params[k]}" for k in keys if k in params and params[k] is not None)
        mtype = ("StandardScaler + LogisticRegression" if isinstance(est, LogisticRegression)
                 else type(est).__name__ + " (tuned, RandomizedSearchCV)")
        rows.append({"version": ver, "file": os.path.basename(path),
                     "training_data_file": "data/processed/orders_model.csv (80% train part)",
                     "model_type": mtype, "key_hyperparameters": hp,
                     "test_roc_auc": f"{m['roc_auc']:.4f}", "test_f1": f"{m['f1']:.4f}", "date": REGISTRY_DATE})
    return pd.DataFrame(rows)


def versioning_section(X_te, y_te, check_lines, all_ok):
    reg = registry_table(X_te, y_te)
    table = reg.to_markdown(index=False, disable_numparse=True)
    with open(REGISTRY_PATH, "w", encoding="utf-8") as f:
        f.write("# Model Registry\n\nTest ROC AUC and F1 are at threshold 0.5 on the 20% hold-out test set. "
                f"Operating threshold for risk flags: RISK_THRESHOLD in src/predict.py.\n\n{table}\n")
    md = "\n".join([
        "## Model versioning\n",
        "Models are saved with joblib; src/predict.py provides load_model(version), predict_one(order_dict) and "
        "predict_batch(input_csv, output_csv). The registry (models/model_registry.md) is written by code:\n",
        table + "\n",
        "### Consistency checks (python -m src.predict)\n",
        "\n".join(f"- {l}" for l in check_lines) + "\n",
        "All checks passed.\n" if all_ok else "SOME CHECKS FAILED.\n",
    ])
    return md


GAP_RULE = 0.10


MIN_POSITIVES = 10


def _group_masks(X_te):
    """Group membership of the test rows for every attribute checked beyond city_tier."""
    names = joblib.load(os.path.join("models", "segmenter.pkl"))["name_mapping"]
    masks = {"payment_mode": {v: X_te[f"payment_mode_{v}"] == 1 for v in ["UPI", "Card", "Cash on Delivery", "Wallet"]},
             "weather": {v: X_te[f"weather_{v}"] == 1 for v in ["Clear", "Rain"]},
             "membership_level": {v: X_te["membership_level_code"] == c for v, c in
                                  [("Basic", 0), ("Silver", 1), ("Gold", 2)]},
             "segment": {names[s]: X_te[f"segment_{s}"] == 1 for s in SEGMENT_IDS}}
    return {a: {g: m.to_numpy() for g, m in groups.items()} for a, groups in masks.items()}


def extended_fairness(X_te, y_te, pred):
    """Same metrics as Metro vs Tier-2 for payment mode, weather, membership level and segment."""
    rows, gap_rows, sentences = [], [], []
    yv = y_te.to_numpy()
    delay = X_te["delay_min"].to_numpy()
    metrics = {"share_predicted_risky": "share predicted risky", "recall": "recall", "precision": "precision"}
    for attr, groups in _group_masks(X_te).items():
        assert sum(m.sum() for m in groups.values()) == len(yv), attr
        res = {}
        for g, m in groups.items():
            yt, yp = yv[m], pred[m]
            res[g] = {"n": int(m.sum()), "positives": int(yt.sum()), "share_predicted_risky": float(yp.mean()),
                      "recall": float(recall_score(yt, yp, zero_division=0)),
                      "precision": float(precision_score(yt, yp, zero_division=0)),
                      "delay": float(delay[m].mean())}
            rows.append({"attribute": attr, "group": g, "n": res[g]["n"], "positives": res[g]["positives"],
                         **{k: f"{res[g][k]:.4f}" for k in metrics},
                         "mean_delay_min": f"{res[g]['delay']:.2f}",
                         "note": "indicative only" if res[g]["positives"] < MIN_POSITIVES else ""})
        gaps = {k: max(r[k] for r in res.values()) - min(r[k] for r in res.values()) for k in metrics}
        gap_rows.append({"attribute": attr, **{f"max_gap_{k}": f"{v:.4f}" for k, v in gaps.items()}})
        for k, v in gaps.items():
            if v <= GAP_RULE:
                continue
            hi, lo = max(res, key=lambda g: res[g][k]), min(res, key=lambda g: res[g][k])
            text = (f"- {attr}: the {metrics[k]} gap is {v:.4f} ({hi} {res[hi][k]:.4f} vs {lo} {res[lo][k]:.4f}). ")
            small = [g for g in (hi, lo) if res[g]["positives"] < MIN_POSITIVES]
            extra = res[hi]["delay"] - res[lo]["delay"]
            if small:
                text += (f"Indicative only: {', '.join(small)} has fewer than {MIN_POSITIVES} positives, "
                         "too few to attribute the gap to any cause.")
            elif extra > 2:
                text += (f"Likely reason: {hi} orders are delayed more on average ({res[hi]['delay']:.2f} vs "
                         f"{res[lo]['delay']:.2f} min), and delay drives the model.")
            else:
                text += (f"Mean delay does not explain it ({res[hi]['delay']:.2f} vs {res[lo]['delay']:.2f} min); "
                         f"with {res[hi]['positives']} and {res[lo]['positives']} positives, sampling noise is "
                         "a likely reason.")
            sentences.append(text)
    n_gaps = 3 * len(gap_rows)
    md = "\n".join([
        "### Other groups: payment mode, weather, membership level and segment\n",
        "Same test set, champion and threshold. A group with fewer than "
        f"{MIN_POSITIVES} positive orders is marked indicative only. Max gap = highest minus lowest group value "
        "of that metric within the attribute.\n",
        pd.DataFrame(rows).to_markdown(index=False, disable_numparse=True) + "\n",
        pd.DataFrame(gap_rows).to_markdown(index=False, disable_numparse=True) + "\n",
        f"{len(sentences)} of {n_gaps} gaps exceed {GAP_RULE:.2f}:\n",
        "\n".join(sentences) + "\n",
    ])
    return md


def fairness_section(champ, X_te, y_te, threshold):
    proba = champ.predict_proba(X_te)[:, 1]
    pred = (proba >= threshold).astype(int)
    rows = {}
    for g, col in [("Metro", "city_tier_Metro"), ("Tier-2", "city_tier_Tier-2")]:
        mask = (X_te[col] == 1).to_numpy()
        yt, yp = y_te.to_numpy()[mask], pred[mask]
        rows[g] = {"n_orders": int(mask.sum()), "n_positives": int(yt.sum()),
                   "share_predicted_risky": yp.mean(), "recall": recall_score(yt, yp),
                   "precision": precision_score(yt, yp, zero_division=0),
                   "mean_delay_min": float(X_te.loc[mask, "delay_min"].mean())}
    t = pd.DataFrame(rows).T
    gaps = {k: abs(rows["Metro"][k] - rows["Tier-2"][k]) for k in ["share_predicted_risky", "recall", "precision"]}
    label = {"share_predicted_risky": "demographic parity (share predicted risky)",
             "recall": "equalized odds, recall", "precision": "equalized odds, precision"}
    shown = t.copy()
    for c in ["share_predicted_risky", "recall", "precision", "mean_delay_min"]:
        shown[c] = shown[c].map(lambda v: f"{v:.4f}")
    shown = shown.rename_axis("city_tier").reset_index()
    for c in ["n_orders", "n_positives"]:
        shown[c] = shown[c].map(lambda v: str(int(float(v))))
    gap_tbl = pd.DataFrame([{"metric": label[k], "abs_gap": f"{v:.4f}",
                             "acceptable (gap <= {:.2f})".format(GAP_RULE): "yes" if v <= GAP_RULE else "no"}
                            for k, v in gaps.items()])
    t2, me = rows["Tier-2"], rows["Metro"]
    higher = "higher" if t2["share_predicted_risky"] > me["share_predicted_risky"] else "not higher"
    md = "\n".join([
        "## Fairness check (Metro vs Tier-2)\n",
        f"Champion (model_v2) on the test set at RISK_THRESHOLD = {threshold}.\n",
        shown.to_markdown(index=False, disable_numparse=True) + "\n",
        gap_tbl.to_markdown(index=False, disable_numparse=True) + "\n",
        f"Rule used: a gap of at most {GAP_RULE:.2f} (absolute) is treated as acceptable. "
        + " ".join(f"The {label[k]} gap is {v:.4f}, which is {'acceptable' if v <= GAP_RULE else 'not acceptable'}."
                   for k, v in gaps.items()) + "\n",
        f"Tier-2 has only {t2['n_positives']} positive test orders (of {t2['n_orders']}), so every gap here is "
        "indicative only; one more or fewer caught refund moves Tier-2 recall by several percentage points.\n",
        f"The share of orders predicted risky is {higher} in Tier-2 ({t2['share_predicted_risky']:.4f} vs "
        f"{me['share_predicted_risky']:.4f} in Metro), and this partly reflects real extra delay in the data: "
        f"the mean delay on Tier-2 test orders is {t2['mean_delay_min']:.2f} min against "
        f"{me['mean_delay_min']:.2f} min in Metro.\n",
        (f"The recall gap is not acceptable under this rule (Tier-2 recall {t2['recall']:.4f} vs Metro "
         f"{me['recall']:.4f}, so Tier-2 refunds are caught {'more' if t2['recall'] > me['recall'] else 'less'} "
         "often). " if gaps["recall"] > GAP_RULE else "No gap breaks the rule. ")
        + "Mitigation I would try: choose a separate decision threshold for each city tier to equalise "
        "recall, selecting the thresholds on a validation split (not the test set) and re-checking the gaps on "
        "the test set.\n",
    ])
    md += "\n" + extended_fairness(X_te, y_te, pred)
    return md, gaps


def main(retune=False):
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
    lr_cv = float(res.loc[res["model"] == "Logistic regression", "cv_auc_mean"].iloc[0])
    rf, xgb = get_tuning(X_tr, y_tr, retune)
    md, champ, champ_name = tuning_section(rf, xgb, X_te, y_te, lr_cv)
    write_section(REPORT_PATH, "tuning", md)
    write_section(REPORT_PATH, "interpretation", interpretation_section(rf.best_estimator_, X_tr, X_te, y_tr, y_te))
    joblib.dump(champ, MODEL_V2_PATH)
    print(md)
    md_t, best_t = threshold_section(champ, champ_name, X_te, y_te)
    write_section(REPORT_PATH, "threshold", md_t)
    write_risk_threshold(best_t)
    import importlib
    import src.predict as predict
    importlib.reload(predict)
    assert predict.RISK_THRESHOLD == best_t, (predict.RISK_THRESHOLD, best_t)
    print(md_t)
    md_f, gaps = fairness_section(champ, X_te, y_te, predict.RISK_THRESHOLD)
    write_section(REPORT_PATH, "fairness", md_f)
    print(md_f)
    checks, all_ok = predict.run_checks()
    assert all_ok, checks
    md_v = versioning_section(X_te, y_te, checks, all_ok)
    write_section(REPORT_PATH, "versioning", md_v)
    print(md_v)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train, tune and evaluate the refund-risk models.")
    ap.add_argument("--retune", action="store_true", help="re-run GridSearchCV / RandomizedSearchCV")
    main(retune=ap.parse_args().retune)
