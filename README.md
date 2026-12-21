# Swiggy Care Copilot

Refund-risk prediction, ticket triage, policy-grounded answers and a care agent for food delivery, in one Python
repository.

> Academic project. All data is fully synthetic. Everything runs locally and free of charge, with no API keys.

## Overview

Food delivery care teams have to spot orders that are likely to end in a refund, route incoming complaints and answer
policy questions consistently. This project builds those pieces on synthetic orders, tickets and a policy handbook. A
machine learning model scores the refund risk of each order, and a text classifier routes each ticket to a category. A
care agent looks up orders, applies the delay compensation policy and answers policy questions with a deterministic
mock LLM that cites its source. The whole system is served by a small API on localhost.

### Key features

- **Refund-risk model:** XGBoost with a decision threshold (0.2) chosen from the cost of each kind of error.
- **Ticket classifier:** MiniLM sentence embeddings with a PyTorch network, test macro-F1 0.9778.
- **Policy retrieval:** answers cite the policy they come from and are refused when no policy matches.
- **Care agent:** calls tools step by step, with three kinds of memory (conversation buffer, key facts, vector recall).
- **API service:** FastAPI with four endpoints.
- **Drift monitor:** compares a new batch with the training baseline and says whether to retrain.

## Architecture

```text
 data/raw/ (generator output, never edited)

  orders.csv               tickets.csv                policies.md
      |                        |                           |
      v                        v                           v
  Part A                   Part C                      Part D
  cleaning, features       ticket classifier           retrieval + mock LLM
      |                        |                           |
      v                        |                           |
  Part B                       |                           |
  refund-risk model            |                           |
      |                        |                           |
      +------------------------+---------------------------+
                               |
                               v
                         Part E care agent
                         (tools + memory)
                               |
                               v
                         Part F FastAPI service
                         (localhost only)
```

The API also calls the Part B model and the Part C classifier directly, for risk prediction and ticket triage.

| Part | Module(s) | Output | Used by |
|:--|:--|:--|:--|
| A: data and features | src/data.py, src/eda.py, src/features.py | cleaned and feature tables, data audit, EDA findings | Parts B, E and F |
| B: modelling | src/segments.py, src/train.py, src/predict.py | customer segments, two risk models, decision threshold | Part E refund-risk tool, Part F prediction and monitor |
| C: ticket text | src/text.py | TF-IDF and PyTorch ticket classifiers | Part E (records the category), Part F triage and monitor |
| D: retrieval | src/rag.py, src/llm.py | policy stores, retrieval, prompt builder, mock LLM | Part E policy answers |
| E: agent | src/agent.py, src/tools.py, src/memory.py, src/run_agent_eval.py | agent answers with traces, evaluation tables | Part F question endpoint |
| F: service | app.py, src/api_log.py, src/privacy_check.py, src/monitor.py, src/build_readme.py | API, request log, privacy and monitoring checks, this README | care staff and API clients |

## Setup

You need Python 3.11. Run every command from the repository root.

Windows (PowerShell):

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

macOS or Linux:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

- The first run downloads the embedding model all-MiniLM-L6-v2 once; later runs load it from the local cache.
- The only other download is the WordNet data used for one comparison table in Part C.
- On Windows the torch package installed this way is the CPU build. On other systems install the CPU build of the
  pinned torch version first.
- The project was verified on Windows and uses portable paths.

## How to reproduce

Run the commands in this order. On macOS or Linux, use .venv/bin/python instead.

```powershell
.venv\Scripts\python.exe src/generate_data.py    # data/raw/: orders, tickets and policies
.venv\Scripts\python.exe -m src.data             # raw data audit in docs/data_audit.md
.venv\Scripts\python.exe -m src.eda              # docs/eda_findings.md
.venv\Scripts\python.exe -m src.features         # cleaned and feature tables, cleaning decisions
.venv\Scripts\python.exe -m src.segments         # customer segments, model table, segmenter
.venv\Scripts\python.exe -m src.train            # models, decision threshold, docs/modelling_report.md
.venv\Scripts\python.exe -m src.predict          # checks that single and batch predictions agree
.venv\Scripts\python.exe -m src.text             # ticket classifiers and docs/text_report.md
.venv\Scripts\python.exe -m src.llm              # prompts/system_prompt.md and mock LLM self-tests
.venv\Scripts\python.exe -m src.rag              # policy stores and docs/rag_report.md
.venv\Scripts\python.exe -m src.agent            # agent rule table and self-test
.venv\Scripts\python.exe -m src.run_agent_eval   # 12-turn session and eight scenarios in docs/agent_report.md
.venv\Scripts\python.exe -m src.api_log          # docs/api_log.md and data/processed/risk_predictions.csv
.venv\Scripts\python.exe -m src.privacy_check    # privacy checks section of docs/api_log.md
.venv\Scripts\python.exe -m src.monitor          # monitoring section of docs/api_log.md
.venv\Scripts\python.exe -m src.build_readme     # generated sections of this README, then checks them
```

- Run src.data before src.features, because src.data rewrites the audit file first.
- src.segments also starts docs/modelling_report.md with the segments section; src.train writes the rest of it, the
  model registry, and sets RISK_THRESHOLD in src/predict.py.
- The tuning searches are cached in models/. src.train loads them (about 40 s instead of about 3 min); to run the
  searches again, add the --retune option.
- src.api_log and src.privacy_check start their own server, so port 8000 must be free.

## Running the API

Start the server (localhost only):

```powershell
.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

On macOS or Linux:

```bash
.venv/bin/python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

| method | path | purpose |
|:--|:--|:--|
| GET | /health | service status, model version and risk threshold |
| POST | /predict-risk | refund-risk probability for one cleaned order |
| POST | /triage | category and confidence for a ticket text |
| POST | /ask | agent answer with its trace and the tools called, within a chat session |

While the server is running, interactive docs are at 127.0.0.1:8000/docs (that page loads its scripts from the
internet). Invalid input is answered with status 422 and a list of the problems.

The examples below are copied from docs/api_log.md.

### POST /predict-risk

Request:

```json
{
  "order_id": "ORD000266",
  "customer_id": "C0861",
  "order_date": "08-05-2026",
  "order_hour": 22,
  "city": "Bengaluru",
  "city_tier": "Metro",
  "cuisine_category": "North Indian",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 2,
  "order_value_inr": 406,
  "delivery_distance_km": 2.5,
  "promised_eta_min": 30,
  "actual_delivery_min": 134,
  "restaurant_rating": 3.7,
  "customer_age": 35.0,
  "customer_tenure_days": 899,
  "orders_last_90d": 15,
  "avg_order_value_inr": 338
}
```

Response (status 200):

```json
{
  "order_id": "ORD000266",
  "risk_probability": 0.7632220387458801,
  "risk_threshold": 0.2,
  "is_high_risk": true,
  "model_version": "v2"
}
```

### POST /triage

Request:

```json
{
  "text": "my order has not arrived and it is late"
}
```

Response (status 200):

```json
{
  "category": "late_delivery",
  "confidence": 0.9819997549057007
}
```

### POST /ask

This is a follow-up in a session whose first message was about order ORD000266. It gives no order ID, so the agent
uses the one it remembers.

Request:

```json
{
  "message": "Will I get any compensation for it?",
  "session_id": "demo-1"
}
```

Response (status 200):

```json
{
  "answer": "Order ORD000266 arrived 104 minutes after the promised time (promised 30, actual 134 min), so under policy P01 you get a 100 INR wallet credit, added automatically within 24 hours. [P01]",
  "trace": [
    {
      "thought": "No ID in the message, but it is about lateness and the session remembers ORD000266; look it up.",
      "action": "get_order_details",
      "action_input": "ORD000266",
      "observation": {
        "order_id": "ORD000266",
        "city": "Bengaluru",
        "payment_mode": "UPI",
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "delay_min": 104,
        "order_value_inr": 406,
        "membership_level": "Gold"
      }
    },
    {
      "thought": "Apply policy P01 to the delay of this order, whatever the ticket category.",
      "action": "check_delay_compensation",
      "action_input": "ORD000266",
      "observation": {
        "order_id": "ORD000266",
        "delay_min": 104,
        "compensation_inr": 100,
        "policy_id": "P01"
      }
    }
  ],
  "tools_called": [
    "get_order_details",
    "check_delay_compensation"
  ]
}
```

## Repository layout

```text
.
|-- README.md               this file
|-- requirements.txt        pinned library versions
|-- app.py                  FastAPI service
|-- data/
|   |-- raw/                generator output, never edited
|   `-- processed/          cleaned tables, features, embeddings, policy stores, predictions
|-- notebooks/              optional exploration (empty)
|-- src/
|   |-- __init__.py         makes src importable
|   |-- generate_data.py    synthetic data generator
|   |-- data.py             loading, audit and cleaning
|   |-- eda.py              exploratory analysis
|   |-- features.py         feature engineering
|   |-- segments.py         K-Means customer segments
|   |-- train.py            training, tuning, evaluation and fairness
|   |-- predict.py          single and batch risk prediction
|   |-- text.py             ticket cleaning and classifiers
|   |-- rag.py              chunking, embeddings and retrieval
|   |-- llm.py              prompt builder and mock LLM
|   |-- tools.py            agent tools
|   |-- memory.py           agent memory
|   |-- agent.py            rule-based agent loop
|   |-- run_agent_eval.py   scripted session and scenarios
|   |-- api_log.py          request log and timing comparison
|   |-- privacy_check.py    data minimisation checks
|   |-- monitor.py          drift monitor
|   |-- build_readme.py     generated README sections and their checks
|   `-- report_utils.py     writes report sections
|-- models/                 saved models, tuning cache, feature and label files, model_registry.md
|-- prompts/
|   `-- system_prompt.md    system prompt for the mock LLM
`-- docs/                   reports (see Reports below)
```

## Versions used

With these versions the generated data matched the brief's reference counts exactly: 4,080 raw order rows, 80
duplicates, 4,000 unique orders, 1,048 customers, 169 missing ratings and 195 missing ages in the raw file, 427
refunds and 900 tickets.

| component | version |
|:--|:--|
| OS | Windows |
| Python | 3.11.0 |
| numpy | 2.4.6 |
| pandas | 3.1.2 |
| scikit-learn | 1.9.1 |
| xgboost | 3.2.0 |
| torch | 2.16.0 (CPU build) |
| sentence-transformers | 6.3.0 |
| fastapi | 0.168.3 |
| uvicorn | 0.58.0 |
| pydantic | 2.14.4 |
| joblib | 1.6.0 |
| nltk | 3.10.4 |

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

## Reports

| file | contents |
|:--|:--|
| docs/data_audit.md | raw data shape, types, missing values, duplicates, numeric summary, cleaning decisions |
| docs/eda_findings.md | summary statistics, outliers, correlations with refunds, refund rate by group |
| docs/modelling_report.md | segments, split, baselines, ensembles, tuning, threshold, interpretation, fairness, versioning |
| docs/text_report.md | text cleaning, Bag of Words and TF-IDF, class balance, two classifiers and their comparison |
| docs/rag_report.md | chunking, embeddings, retrieval evaluation, mock LLM, hallucination check, RAG versus fine-tuning |
| docs/agent_report.md | rule table, 12-turn session, scenario evaluation, single agent or several |
| docs/api_log.md | request and response pairs, batch versus real-time, privacy checks, monitoring results |

## Known limitations

- The data is synthetic, so no result says anything about real customers.
- Refund risk depends mostly on delay, which is known only after delivery.
- The decision threshold was chosen on the test set.
- The assistant is a deterministic mock LLM, not a language model, and retrieval can be confidently wrong.
- The API has no authentication and is for localhost use only.

See the Model card for the full list.

## Author

Pranav
