# Model Registry

Test ROC AUC and F1 are at threshold 0.5 on the 20% hold-out test set. Operating threshold for risk flags: RISK_THRESHOLD in src/predict.py.

| version   | file         | training_data_file                               | model_type                                | key_hyperparameters                                                                                                      | test_roc_auc   | test_f1   | date       |
|:----------|:-------------|:-------------------------------------------------|:------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------|:---------------|:----------|:-----------|
| v1        | model_v1.pkl | data/processed/orders_model.csv (80% train part) | StandardScaler + LogisticRegression       | C=1.0, max_iter=2000, solver=lbfgs                                                                                       | 0.7934         | 0.3429    | 2026-12-21 |
| v2        | model_v2.pkl | data/processed/orders_model.csv (80% train part) | XGBClassifier (tuned, RandomizedSearchCV) | n_estimators=100, learning_rate=0.05, max_depth=3, subsample=0.7, colsample_bytree=0.7, min_child_weight=1, reg_lambda=5 | 0.7862         | 0.3462    | 2026-12-21 |
