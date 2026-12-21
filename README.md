# Swiggy Care Copilot

## Overview
A single Python repository that predicts refund risk for food orders, triages care tickets,
answers policy questions from a policy handbook with a deterministic mock LLM, and serves the
system through a localhost API. All data is synthetic and produced by src/generate_data.py.

## Setup
Python 3.11 on Windows. Run every command from the repository root.

    py -3.11 -m venv .venv
    .venv\Scripts\python.exe -m pip install -r requirements.txt

On Windows the torch package installed this way is the CPU build. On other systems install the CPU build of the
pinned torch version first. The embedding model all-MiniLM-L6-v2 is downloaded once on first use and then cached.
The only other download is the WordNet data used for one comparison table in Part C.

## How to reproduce
Ordered commands:

    .venv\Scripts\python.exe src/generate_data.py
    .venv\Scripts\python.exe -m src.data
    .venv\Scripts\python.exe -m src.eda
    .venv\Scripts\python.exe -m src.features
    .venv\Scripts\python.exe -m src.segments
    .venv\Scripts\python.exe -m src.train
    .venv\Scripts\python.exe -m src.predict
    .venv\Scripts\python.exe -m src.text
    .venv\Scripts\python.exe -m src.llm
    .venv\Scripts\python.exe -m src.rag
    .venv\Scripts\python.exe -m src.agent
    .venv\Scripts\python.exe -m src.run_agent_eval
    .venv\Scripts\python.exe -m src.api_log
    .venv\Scripts\python.exe -m src.privacy_check
    .venv\Scripts\python.exe -m src.monitor
    .venv\Scripts\python.exe -m src.build_readme

generate_data writes data/raw/. src.data writes the raw audit (docs/data_audit.md). src.eda writes
docs/eda_findings.md. src.features writes the cleaned and feature tables in data/processed/,
models/preprocess_stats.json and the Cleaning decisions section of docs/data_audit.md.
src.segments writes the customer segments, data/processed/orders_model.csv, models/segmenter.pkl and the
segments section of docs/modelling_report.md.
src.train trains, tunes and evaluates the models and writes the remaining sections of docs/modelling_report.md,
models/model_v1.pkl, model_v2.pkl, feature_columns.json and model_registry.md, and sets RISK_THRESHOLD in src/predict.py.
The tuning searches are cached in models/rf_tuned.pkl, xgb_tuned.pkl and tuning_results.json; src.train loads them
(about 40 s instead of about 3 min) and re-runs the searches only with: .venv\Scripts\python.exe -m src.train --retune
src.predict prints the predict_one vs predict_batch consistency checks.
src.text writes docs/text_report.md (Part C: cleaning, BoW and TF-IDF, class balance, both classifiers, comparison and error analysis),
models/ticket_tfidf_v1.pkl, ticket_mlp_v1.pt, ticket_labels.json, ticket_classifier_choice.json and data/processed/ticket_split.csv, ticket_embeddings.npy.
src.llm writes prompts/system_prompt.md and runs the mock LLM self-tests; src.rag writes docs/rag_report.md and the policy stores in data/processed/.
src.agent writes the rule table to docs/agent_report.md and runs the agent self-test (tools in src/tools.py, memory in src/memory.py).
src.run_agent_eval runs the 12-turn scripted session and the eight scenarios and writes their tables to docs/agent_report.md.
src.api_log starts the API, sends real requests, times single and batch prediction and writes docs/api_log.md and
data/processed/risk_predictions.csv (port 8000 must be free). src.privacy_check tests the data minimisation and session-clearing
rules and writes the Privacy checks section of docs/api_log.md. src.monitor runs the drift monitor on the test split and on a simulated
drift batch and writes the Monitoring section of docs/api_log.md. src.build_readme writes the sections below the
repository layout and versions from the reports, and checks the results table against them.
Run src.data before src.features, because src.data rewrites the audit file first.

To run the API by itself (localhost only), with endpoints GET /health, POST /predict-risk, /triage and /ask:

    .venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000

## Repository layout
    README.md, requirements.txt, app.py
    data/raw/         generator output, never edited
    data/processed/   derived files
    notebooks/        optional exploration
    src/              generate_data, data, eda, features, segments, train, predict, text, rag, llm, tools, memory,
                      agent, run_agent_eval, api_log, privacy_check, monitor,
                      build_readme, report_utils
    models/           serialized models and model_registry.md
    prompts/          system_prompt.md
    docs/             data_audit, eda_findings, modelling_report, text_report, rag_report, agent_report, api_log

## Versions used
- OS: Windows
- Python 3.11.0
- numpy 2.4.6
- pandas 3.1.2
- scikit-learn 1.9.1
- xgboost 3.2.0
- torch 2.16.0 (CPU build)
- sentence-transformers 6.3.0
- fastapi 0.168.3, uvicorn 0.58.0, pydantic 2.14.4, joblib 1.6.0, nltk 3.10.4

<!-- BEGIN results -->
## Results summary

All values are copied from the reports by src/build_readme.py and checked against them.

| part                                                         | metric                                | value         | source (docs report / section)   |
|:-------------------------------------------------------------|:--------------------------------------|:--------------|:---------------------------------|
| Part B champion (XGBoost, model_v2)                          | test ROC AUC                          | 0.7862        | modelling_report/tuning          |
| Part B champion (XGBoost, model_v2)                          | test F1 at threshold 0.5              | 0.3462        | modelling_report/tuning          |
| Part B champion (XGBoost, model_v2)                          | cost-optimal threshold                | 0.2           | modelling_report/threshold       |
| Part B champion (XGBoost, model_v2)                          | test-set cost at that threshold (INR) | 6720          | modelling_report/threshold       |
| Part C classifier 1 (TF-IDF + logistic regression)           | test macro-F1                         | 0.9500        | text_report/comparison           |
| Part C classifier 2 (MiniLM + PyTorch MLP, used for routing) | test macro-F1                         | 0.9778        | text_report/comparison           |
| Part D semantic, section chunks                              | hit@1                                 | 10/12 (83.3%) | rag_report/retrieval_eval        |
| Part D semantic, section chunks                              | hit@3                                 | 11/12 (91.7%) | rag_report/retrieval_eval        |
| Part D semantic, fixed-size chunks                           | hit@1                                 | 10/12 (83.3%) | rag_report/retrieval_eval        |
| Part D semantic, fixed-size chunks                           | hit@3                                 | 11/12 (91.7%) | rag_report/retrieval_eval        |
| Part D keyword baseline                                      | hit@1                                 | 5/12 (41.7%)  | rag_report/retrieval_eval        |
| Part D keyword baseline                                      | hit@3                                 | 8/12 (66.7%)  | rag_report/retrieval_eval        |
<!-- END results -->

<!-- BEGIN model_card -->
## Model card

### Intended use
Rank orders by refund risk so that care staff can check the riskiest ones proactively. The model is **not** for
denying, delaying or automatically rejecting refunds, and it is not a judgement about a customer.

### Data
Synthetic data from src/generate_data.py (seed 2604): 4,000 unique orders, 900 tickets and 12 policies. There are
no real customers, and results say nothing about real Swiggy traffic.

### Model and metrics
XGBoost (models/model_v2.pkl), chosen by cross-validated ROC AUC (0.7725), against 0.7675
(standard deviation 0.0291) for untuned logistic regression. Test ROC AUC 0.7862, F1 at 0.5 0.3462.
At the operating threshold 0.2: precision 0.3455, recall 0.4471, test cost
INR 6720. The logistic regression (model_v1) has a higher test ROC AUC (0.7934); the champion was
still chosen by cross-validation, not by the test set.

### Fairness (Metro vs Tier-2, test set, threshold 0.2)
| group | test orders | positives | share predicted risky | recall | precision |
|:--|--:|--:|--:|--:|--:|
| Metro | 634 | 67 | 0.1199 | 0.4179 | 0.3684 |
| Tier-2 | 166 | 18 | 0.2048 | 0.5556 | 0.2941 |

Gaps: share predicted risky 0.0849, recall 0.1376, precision 0.0743. The recall gap is
above the 0.10 rule (Tier-2 refunds are caught more often). Tier-2 has only 18 positive test orders, so the
gaps are indicative only. Mitigation to try: per-tier thresholds chosen on a validation split.

The same metrics for payment mode, weather, membership level and segment are in docs/modelling_report.md, Fairness
check: 5 of 12 gaps exceed 0.10.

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
rejection. The model never rejects a refund by itself.
<!-- END model_card -->

<!-- BEGIN monitoring -->
## Monitoring and retraining

Any trigger below starts a review and retraining on fresh labelled data. src/monitor.py computes these signals for a
batch of new orders and tickets and says whether retraining is recommended (`python -m src.monitor`; results in
docs/api_log.md, Monitoring). It judges one batch as one window and no scheduler is set up, so the "weekly" and
"2 weeks in a row" conditions depend on who runs it.

| signal | reference value at training | trigger |
|:--|:--|:--|
| Weekly refund rate | 10.688% on the train part | outside 8% to 13% for 2 weeks in a row |
| Delivery delay distribution | mean delay_min 14.30 (std 15.63) on the train part | weekly mean differs by more than 5 minutes, or PSI of delay_min above 0.2 |
| Share of orders predicted risky | 12.81% on the train part | moves by more than 5 percentage points |
| Ticket category mix | 16.67% per category | any category share moves by more than 10 percentage points |
| classify_ticket confidence | median 0.9794 on the 180 test tickets | weekly median below 0.8 |
| Live precision at the threshold | 0.3455 on the test set at 0.2 | falls below 0.25 |

Proactive care can itself prevent refunds, which lowers the measured precision. A small random share of flagged
orders should therefore be left unchecked and used to measure live precision.
<!-- END monitoring -->

<!-- BEGIN versioning -->
## Versioning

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
`12251dfcab9ceae6d3b228cfa8ee75526b05120feb2be661315f66e73cafbe3c`. Library versions matter too and are pinned in requirements.txt.
<!-- END versioning -->

<!-- BEGIN checklist -->
## Responsible AI checklist

| item                                    | status   | evidence or reason                                                                                                                                                                                                                                                                                                                                                                                                                                   |
|:----------------------------------------|:---------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Data representativeness                 | not met  | The data is synthetic, from a seeded generator (src/generate_data.py, seed 2604). Train and test refund rates match (10.69% vs 10.63%), which shows only that the split is consistent. Tier-2 has only 817 orders (20%) and 18 positive test orders. There are 10 cities only. It does not represent real customers.                                                                                                                                 |
| Missing data and outliers handled       | met      | docs/data_audit.md, Cleaning decisions: median imputation; outliers flagged, not deleted.                                                                                                                                                                                                                                                                                                                                                            |
| Bias evaluated on all groups            | met      | docs/modelling_report.md, Fairness check: city_tier, payment_mode, weather, membership_level and segment; 5 of the 12 gaps in the last four exceed 0.10, and the city_tier recall gap does too. Evaluated, not mitigated; individual city, age and cuisine are not broken out.                                                                                                                                                                       |
| Stability under cross-validation        | met      | docs/modelling_report.md, Ensembles and cross-validation: 5-fold mean and std. Random forest and XGBoost overfit before tuning (gaps 0.2625 and 0.2408).                                                                                                                                                                                                                                                                                             |
| Explainability                          | met      | docs/modelling_report.md, Regularization and interpretation (L1, impurity and permutation importance); agent traces and policy citations in docs/agent_report.md.                                                                                                                                                                                                                                                                                    |
| Privacy                                 | met      | Data minimisation: synthetic data with pseudonymous IDs, no names, phones or addresses in the dataset; minimal tool outputs (src/tools.py); session memory in RAM only and erasable with the clear_session helper (app.py); tested in docs/api_log.md, Privacy checks. Remaining gaps: this localhost demo has no authentication, so anyone who can reach it can query any order ID or use any session, and no endpoint lets a user erase a session. |
| Human oversight for high-risk decisions | met      | README.md, Model card, Human oversight (policy P12). The code has no automatic refund rejection; a review queue is not built.                                                                                                                                                                                                                                                                                                                        |
| Continuous monitoring                   | met      | src/monitor.py computes the signals and a retrain flag; docs/api_log.md, Monitoring: no trigger on the test split, delay triggers fire on the simulated drift batch. It is run by hand; no scheduler is set up.                                                                                                                                                                                                                                      |
<!-- END checklist -->
