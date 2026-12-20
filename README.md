# Swiggy Care Copilot

## Overview
A single Python repository that predicts refund risk for food orders, triages care tickets,
answers policy questions from a policy handbook with a deterministic mock LLM, and serves the
system through a localhost API. All data is synthetic and produced by src/generate_data.py.

## Setup
Python 3.11 on Windows. Run every command from the repository root.

    py -3.11 -m venv .venv
    .venv\Scripts\python.exe -m pip install pandas numpy scikit-learn xgboost joblib nltk fastapi uvicorn pydantic sentence-transformers
    .venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu

The pinned versions used are in requirements.txt. The torch pin is the CPU build.

## How to reproduce
Ordered commands (later Parts are added as they are built):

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
Run src.data before src.features, because src.data rewrites the audit file first.

## Repository layout
    README.md, requirements.txt, app.py
    data/raw/         generator output, never edited
    data/processed/   derived files
    notebooks/        optional exploration
    src/              generate_data, data, features, segments, train, predict, text, rag, llm, tools, memory, agent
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
