"""Write the Part F sections of README.md from the reports and saved files, then check them.

Run: python -m src.build_readme
"""
import hashlib
import os
import re
from decimal import ROUND_HALF_UP, Decimal

import pandas as pd

from src.report_utils import write_section

README = "README.md"
REPORTS = {name: os.path.join("docs", f"{name}.md") for name in ["modelling_report", "text_report", "rag_report"]}


def section(report, name):
    text = open(REPORTS[report], encoding="utf-8").read()
    return text.split(f"<!-- BEGIN {name} -->")[1].split(f"<!-- END {name} -->")[0]


def table_row(text, first_cell):
    """Cells of the Markdown table row whose first cell equals first_cell."""
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if line.startswith("|") and cells[0] == first_cell:
            return cells
    raise KeyError(first_cell)


def read_reports():
    tuning = section("modelling_report", "tuning")
    threshold = section("modelling_report", "threshold")
    champ = re.search(r"The champion is the (.+?) \(cross-validated ROC AUC ([\d.]+)", tuning)
    row = table_row(tuning, f"{champ.group(1)} (RandomizedSearchCV)" if champ.group(1) == "XGBoost"
                    else f"{champ.group(1)} (GridSearchCV)")
    cut = re.search(r"cheapest threshold is ([\d.]+) \(total cost INR (\d+)\)", threshold)
    at_cut = table_row(threshold, cut.group(1))
    comparison = section("text_report", "comparison")
    macro = table_row(comparison, "MACRO-F1")
    retrieval = section("rag_report", "retrieval_eval")
    fairness = section("modelling_report", "fairness")
    ensembles = section("modelling_report", "ensembles_cv")
    return {
        "champion": champ.group(1), "cv_auc": champ.group(2), "f1": row[4], "auc": row[5],
        "threshold": cut.group(1), "cost": cut.group(2), "precision_at_cut": at_cut[5], "recall_at_cut": at_cut[6],
        "lr_cv": table_row(ensembles, "Logistic regression")[6],
        "lr_std": table_row(ensembles, "Logistic regression")[7],
        "rf_gap": table_row(ensembles, "Random forest")[8], "xgb_gap": table_row(ensembles, "XGBoost")[8],
        "v1_auc": table_row(section("modelling_report", "baselines") + "\n" + ensembles,
                            "Logistic regression")[4],
        "macro_lr": macro[1], "macro_mlp": macro[2],
        "hits": {m: table_row(retrieval, m)[1:3] for m in
                 ["semantic, section chunks", "semantic, fixed-size chunks", "keyword baseline, section chunks"]},
        "metro": table_row(fairness, "Metro"), "tier2": table_row(fairness, "Tier-2"),
        "other_gaps": re.search(r"(\d+) of (\d+) gaps exceed", fairness).groups(),
        "gap_share": table_row(fairness, "demographic parity (share predicted risky)")[1],
        "gap_recall": table_row(fairness, "equalized odds, recall")[1],
        "gap_precision": table_row(fairness, "equalized odds, precision")[1],
    }


def baselines():
    """Training-time reference values for the monitoring signals, computed from the data and models."""
    from src.monitor import baseline as monitor_baseline
    from src.text import classify_ticket, load_split
    from src.train import load_split as order_split
    tickets = pd.read_csv(os.path.join("data", "raw", "tickets.csv"))
    _, test = load_split(tickets)
    conf = pd.Series([classify_ticket(t)[1] for t in tickets.loc[test, "ticket_text"]])
    X_tr = order_split()[0]
    orders = pd.read_csv(os.path.join("data", "processed", "orders_clean.csv"))
    share = tickets["category"].value_counts(normalize=True) * 100
    raw = open(os.path.join("data", "raw", "orders.csv"), "rb").read().replace(b"\r\n", b"\n")
    m = monitor_baseline()
    return {"refund_rate": m["refund_rate"], "risky_share": m["risky_share"], "delay_mean": X_tr["delay_min"].mean(),
            "delay_std": X_tr["delay_min"].std(), "share_lo": share.min(), "share_hi": share.max(),
            "conf_median": conf.median(), "n_test": int(test.sum()), "orders_sha": hashlib.sha256(raw).hexdigest()}


def results_section(r):
    champion = f"Part B champion ({r['champion']}, model_v2)"
    rows = [
        (champion, "test ROC AUC", r["auc"], "modelling_report/tuning"),
        (champion, "test F1 at threshold 0.5", r["f1"], "modelling_report/tuning"),
        (champion, "cost-optimal threshold", r["threshold"], "modelling_report/threshold"),
        (champion, "test-set cost at that threshold (INR)", r["cost"], "modelling_report/threshold"),
        ("Part C classifier 1 (TF-IDF + logistic regression)", "test macro-F1", r["macro_lr"],
         "text_report/comparison"),
        ("Part C classifier 2 (MiniLM + PyTorch MLP, used for routing)", "test macro-F1", r["macro_mlp"],
         "text_report/comparison"),
    ]
    for label, key in [("semantic, section chunks", "semantic, section chunks"),
                       ("semantic, fixed-size chunks", "semantic, fixed-size chunks"),
                       ("keyword baseline", "keyword baseline, section chunks")]:
        for k, name in enumerate(["hit@1", "hit@3"]):
            rows.append((f"Part D {label}", name, r["hits"][key][k], "rag_report/retrieval_eval"))
    t = pd.DataFrame(rows, columns=["part", "metric", "value", "source (docs report / section)"])
    return ("## Results summary\n\nAll values are copied from the reports by src/build_readme.py and checked "
            "against them.\n\n" + t.to_markdown(index=False, disable_numparse=True))


def check_results_table(readme_path=README):
    """Every number in the value column of the results table must appear in the matching report section."""
    text = open(readme_path, encoding="utf-8").read()
    block = text.split("<!-- BEGIN results -->")[1].split("<!-- END results -->")[0]
    rows = [[c.strip() for c in l.strip().strip("|").split("|")] for l in block.splitlines() if l.startswith("| Part")]
    checked = 0
    for part, metric, value, source in rows:
        report, name = source.split("/")
        body = section(report, name)
        for number in re.findall(r"\d+(?:\.\d+)?", value):
            found = re.search(rf"(?<![\d.]){re.escape(number)}(?!\.?\d)", body)
            assert found, f"{part} / {metric}: {number} not found in {source}"
            checked += 1
    assert len(rows) == 12, len(rows)
    return len(rows), checked


def model_card_section(r, b):
    return f"""## Model card

### Intended use
Rank orders by refund risk so that care staff can check the riskiest ones proactively. The model is **not** for
denying, delaying or automatically rejecting refunds, and it is not a judgement about a customer.

### Data
Synthetic data from src/generate_data.py (seed 2604): 4,000 unique orders, 900 tickets and 12 policies. There are
no real customers, and results say nothing about real Swiggy traffic.

### Model and metrics
{r['champion']} (models/model_v2.pkl), chosen by cross-validated ROC AUC ({r['cv_auc']}), against {r['lr_cv']}
(standard deviation {r['lr_std']}) for untuned logistic regression. Test ROC AUC {r['auc']}, F1 at 0.5 {r['f1']}.
At the operating threshold {r['threshold']}: precision {r['precision_at_cut']}, recall {r['recall_at_cut']}, test cost
INR {r['cost']}. The logistic regression (model_v1) has a higher test ROC AUC ({r['v1_auc']}); the champion was
still chosen by cross-validation, not by the test set.

### Fairness (Metro vs Tier-2, test set, threshold {r['threshold']})
| group | test orders | positives | share predicted risky | recall | precision |
|:--|--:|--:|--:|--:|--:|
| Metro | {r['metro'][1]} | {r['metro'][2]} | {r['metro'][3]} | {r['metro'][4]} | {r['metro'][5]} |
| Tier-2 | {r['tier2'][1]} | {r['tier2'][2]} | {r['tier2'][3]} | {r['tier2'][4]} | {r['tier2'][5]} |

Gaps: share predicted risky {r['gap_share']}, recall {r['gap_recall']}, precision {r['gap_precision']}. The recall gap is
above the 0.10 rule (Tier-2 refunds are caught more often). Tier-2 has only {r['tier2'][2]} positive test orders, so the
gaps are indicative only. Mitigation to try: per-tier thresholds chosen on a validation split.

The same metrics for payment mode, weather, membership level and segment are in docs/modelling_report.md, Fairness
check: {r['other_gaps'][0]} of {r['other_gaps'][1]} gaps exceed 0.10.

### Known limitations
- Delay is only known after delivery, and the delay features dominate the model, so it cannot flag an order that is
  still on the way.
- The decision threshold was chosen on the test set; a validation split would be better. It is also the lowest
  value that was tried.
- MIN_SCORE (the policy refusal cut-off) was tuned on the same 15 queries it is reported on.
- Cleaning medians, IQR fences and customer segments were computed on all rows, including test rows.
- The assistant uses a deterministic mock LLM, not a language model; it quotes the first context chunk.
- Retrieval can be confidently wrong; see docs/rag_report.md.
- The API keeps sessions in memory and has no authentication; it is for localhost use only.

### Human oversight
Per policy P12, an order flagged as high refund risk is reviewed by a person before any automatic refund
rejection. The model never rejects a refund by itself."""


def monitoring_section(r, b):
    return f"""## Monitoring and retraining

Any trigger below starts a review and retraining on fresh labelled data. src/monitor.py computes these signals for a
batch of new orders and tickets and says whether retraining is recommended (`python -m src.monitor`; results in
docs/api_log.md, Monitoring). It judges one batch as one window and no scheduler is set up, so the "weekly" and
"2 weeks in a row" conditions depend on who runs it.

| signal | reference value at training | trigger |
|:--|:--|:--|
| Weekly refund rate | {b['refund_rate']:.3f}% on the train part | outside 8% to 13% for 2 weeks in a row |
| Delivery delay distribution | mean delay_min {b['delay_mean']:.2f} (std {b['delay_std']:.2f}) on the train part | weekly mean differs by more than 5 minutes, or PSI of delay_min above 0.2 |
| Share of orders predicted risky | {b['risky_share']:.2f}% on the train part | moves by more than 5 percentage points |
| Ticket category mix | {f"{b['share_lo']:.2f}%" if b['share_lo'] == b['share_hi'] else f"{b['share_lo']:.2f}% to {b['share_hi']:.2f}%"} per category | any category share moves by more than 10 percentage points |
| classify_ticket confidence | median {b['conf_median']:.4f} on the {b['n_test']} test tickets | weekly median below 0.8 |
| Live precision at the threshold | {r['precision_at_cut']} on the test set at {r['threshold']} | falls below 0.25 |

Proactive care can itself prevent refunds, which lowers the measured precision. A small random share of flagged
orders should therefore be left unchecked and used to measure live precision."""


def versioning_section(b):
    return f"""## Versioning

- **Git:** source code, prompts/, docs/, README.md, requirements.txt and small configuration files (for example
  models/feature_columns.json, ticket_labels.json, preprocess_stats.json, model_registry.md).
- **DVC or a similar data and model version system:** data/raw/, data/processed/ (including the embeddings and the
  policy stores), models/*.pkl and models/*.pt. These are large or binary, and each version should be tied to the
  Git commit that produced it.
- In this project those files are also committed to Git, because the submission is a single repository; DVC is not
  set up.

A model cannot be reproduced from code alone, because training depends on the exact rows it saw: if the data
changes, the same code gives different medians, segments, splits and weights. The data version must be recorded as
well. SHA-256 of data/raw/orders.csv (with line endings normalised to LF):
`{b['orders_sha']}`. Library versions matter too and are pinned in requirements.txt."""


def representativeness_reason(r):
    """Computed evidence for why the data does not represent real customers."""
    from src.train import load_split as order_split
    orders = pd.read_csv(os.path.join("data", "processed", "orders_clean.csv"))
    y_tr, y_te = order_split()[2:]
    pct = lambda x: Decimal(str(x * 100)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    tier2 = int((orders["city_tier"] == "Tier-2").sum())
    return (f"The data is synthetic, from a seeded generator (src/generate_data.py, seed 2604). Train and test refund "
            f"rates match ({pct(y_tr.mean())}% vs {pct(y_te.mean())}%), which shows only that the split is "
            f"consistent. Tier-2 has only {tier2} orders ({tier2 / len(orders):.0%}) and {r['tier2'][2]} positive test "
            f"orders. There are {orders['city'].nunique()} cities only. It does not represent real customers.")


def checklist_section(r):
    rows = [
        ("Data representativeness", "not met", representativeness_reason(r)),
        ("Missing data and outliers handled", "met",
         "docs/data_audit.md, Cleaning decisions: median imputation; outliers flagged, not deleted."),
        ("Bias evaluated on all groups", "met",
         f"docs/modelling_report.md, Fairness check: city_tier, payment_mode, weather, membership_level and segment; "
         f"{r['other_gaps'][0]} of the {r['other_gaps'][1]} gaps in the last four exceed 0.10, and the city_tier recall "
         "gap does too. Evaluated, not mitigated; individual city, age and cuisine are not broken out."),
        ("Stability under cross-validation", "met",
         f"docs/modelling_report.md, Ensembles and cross-validation: 5-fold mean and std. Random forest and XGBoost "
         f"overfit before tuning (gaps {r['rf_gap']} and {r['xgb_gap']})."),
        ("Explainability", "met",
         "docs/modelling_report.md, Regularization and interpretation (L1, impurity and permutation importance); "
         "agent traces and policy citations in docs/agent_report.md."),
        ("Privacy", "met",
         "Data minimisation: synthetic data with pseudonymous IDs, no names, phones or addresses in the dataset; "
         "minimal tool outputs (src/tools.py); session memory in RAM only and erasable with the clear_session helper "
         "(app.py); tested in docs/api_log.md, Privacy checks. Remaining gaps: this localhost demo has no "
         "authentication, so anyone who can reach it can query any order ID or use any session, and no endpoint lets "
         "a user erase a session."),
        ("Human oversight for high-risk decisions", "met",
         "README.md, Model card, Human oversight (policy P12). The code has no automatic refund rejection; a review "
         "queue is not built."),
        ("Continuous monitoring", "met",
         "src/monitor.py computes the signals and a retrain flag; docs/api_log.md, Monitoring: no trigger on the test "
         "split, delay triggers fire on the simulated drift batch. It is run by hand; no scheduler is set up."),
    ]
    t = pd.DataFrame(rows, columns=["item", "status", "evidence or reason"])
    return "## Responsible AI checklist\n\n" + t.to_markdown(index=False, disable_numparse=True)


def main():
    r, b = read_reports(), baselines()
    for name, text in [("results", results_section(r)), ("model_card", model_card_section(r, b)),
                       ("monitoring", monitoring_section(r, b)), ("versioning", versioning_section(b)),
                       ("checklist", checklist_section(r))]:
        write_section(README, name, text)
    n_rows, n_numbers = check_results_table()
    print(f"results table check passed: {n_rows} rows, {n_numbers} numbers found in the matching reports")


if __name__ == "__main__":
    main()
