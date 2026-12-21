# Modelling Report

<!-- BEGIN segments -->
## Customer segments

Customers: 1048 (one row per customer_id). Inputs: orders_last_90d, avg_order_value_inr, customer_tenure_days, standardised with StandardScaler; K-Means with random_state=42, n_init=10.

### K selection (K = 2 to 6)

| K   | inertia   | silhouette   |
|:----|:----------|:-------------|
| 2   | 1473.63   | 0.5337       |
| 3   | 465.91    | 0.7000       |
| 4   | 362.45    | 0.5825       |
| 5   | 305.23    | 0.5777       |
| 6   | 260.35    | 0.4919       |

### Choice of K

K=3 has the highest silhouette score (0.7000; the next best is 4 with 0.5825). Inertia falls from 1473.63 at K=2 to 465.91 at K=3, then only to 362.45 at K=4; the largest second difference of inertia (the elbow) is at K=3, so the elbow also points to the same K. The final model uses K=3 with 270 to 412 customers per segment.

### Segment profiles

Means are per customer; refund rate is order-level (refund_requested = 1 as a percent of the segment's orders).

| segment   | segment_name       | customers   | orders_last_90d   | avg_order_value_inr   | customer_tenure_days   | orders   | refund_rate_pct   |
|:----------|:-------------------|:------------|:------------------|:----------------------|:-----------------------|:---------|:------------------|
| 0         | New low-tenure     | 366         | 2.22              | 325.95                | 60.99                  | 675      | 11.41             |
| 1         | Loyal frequent     | 412         | 14.00             | 278.58                | 704.57                 | 2605     | 9.90              |
| 2         | Premium occasional | 270         | 5.12              | 740.00                | 510.99                 | 720      | 12.78             |
<!-- END segments -->

<!-- BEGIN split -->
## Train/test split

80/20 split with random_state=42, stratified on refund_requested.

| part   | rows   | no_refund (0)   | refund (1)   | refund_rate_pct   |
|:-------|:-------|:----------------|:-------------|:------------------|
| train  | 3200   | 2858            | 342          | 10.688            |
| test   | 800    | 715             | 85           | 10.625            |
<!-- END split -->

<!-- BEGIN baselines -->
## Baselines

### Always predict no refund

Test accuracy of a model that always predicts "no refund": 0.8938 (715 of 800 test orders), while it catches 0 of 85 refunds.

Accuracy is a poor measure here because only 10.62% of orders are refunds, so a model that never flags anything already scores 89.38% accuracy. The cost of the problem sits entirely in the minority class, which accuracy barely sees, so precision, recall, F1 and ROC AUC are used instead.

### Logistic regression (StandardScaler + LogisticRegression, max_iter=2000, no class weighting)

Test-set confusion matrix at threshold 0.5:

|          |   predicted 0 |   predicted 1 |
|:---------|--------------:|--------------:|
| actual 0 |           713 |             2 |
| actual 1 |            67 |            18 |

|   precision |   recall |     f1 |   roc_auc |
|------------:|---------:|-------:|----------:|
|         0.9 |   0.2118 | 0.3429 |    0.7934 |
<!-- END baselines -->

<!-- BEGIN ensembles_cv -->
## Ensembles and cross-validation

Test metrics at threshold 0.5; train AUC is on the training part; CV is 5-fold StratifiedKFold(shuffle=True, random_state=42) ROC AUC on the training part only; gap = train AUC - CV mean AUC.

| model               | precision   | recall   | f1     | roc_auc   | train_auc   | cv_auc_mean   | cv_auc_std   | gap    |
|:--------------------|:------------|:---------|:-------|:----------|:------------|:--------------|:-------------|:-------|
| Logistic regression | 0.9000      | 0.2118   | 0.3429 | 0.7934    | 0.7931      | 0.7675        | 0.0291       | 0.0257 |
| Random forest       | 0.9412      | 0.1882   | 0.3137 | 0.7359    | 1.0000      | 0.7375        | 0.0170       | 0.2625 |
| XGBoost             | 0.8000      | 0.2353   | 0.3636 | 0.7334    | 0.9785      | 0.7378        | 0.0194       | 0.2408 |

### Overfitting check

- Logistic regression: train AUC 0.7931 vs cross-validated AUC 0.7675 (gap 0.0257), which does not suggest overfitting (rule: gap > 0.05).
- Random forest: train AUC 1.0000 vs cross-validated AUC 0.7375 (gap 0.2625), which suggests overfitting (rule: gap > 0.05).
- XGBoost: train AUC 0.9785 vs cross-validated AUC 0.7378 (gap 0.2408), which suggests overfitting (rule: gap > 0.05).

### Untuned baseline kept as model_v1

Logistic regression has the highest cross-validated mean ROC AUC (0.7675) among the three untuned models, so it is saved as models/model_v1.pkl. The choice uses cross-validation on the training part, not the test set.

Random forest out-of-bag score (accuracy): 0.9053.
<!-- END ensembles_cv -->

<!-- BEGIN tuning -->
## Hyperparameter tuning

Both searches use the training part only, 5-fold StratifiedKFold(shuffle=True, random_state=42), scoring="roc_auc".

Why ROC AUC: it measures ranking quality independent of any threshold, and unlike accuracy it is not inflated by the majority class (about 89% of orders are not refunds). The operating threshold is chosen separately in the threshold step by cost.

### Search size

- Random forest grid: 24 combinations x 5 folds = 120 fits (plus one refit).
- XGBoost randomized search: 30 sampled combinations (n_iter=30) out of 5184 possible, x 5 folds = 150 fits (plus one refit).

### Best parameters

- Random forest: `{'max_depth': 4, 'max_features': 0.5, 'min_samples_leaf': 10}`
- XGBoost: `{'subsample': 0.7, 'reg_lambda': 5, 'n_estimators': 100, 'min_child_weight': 1, 'max_depth': 3, 'learning_rate': 0.05, 'colsample_bytree': 0.7}`

### Cross-validated score and test metrics of best_estimator_ (threshold 0.5)

| model                        | best_cv_roc_auc   | precision   | recall   | f1     | roc_auc   |
|:-----------------------------|:------------------|:------------|:---------|:-------|:----------|
| Random forest (GridSearchCV) | 0.7690            | 1.0000      | 0.1765   | 0.3000 | 0.7893    |
| XGBoost (RandomizedSearchCV) | 0.7725            | 0.9474      | 0.2118   | 0.3462 | 0.7862    |

### Champion

The champion is the XGBoost (cross-validated ROC AUC 0.7725 vs 0.7690 for the other), chosen by cross-validated score and not by test score; it is saved as models/model_v2.pkl.

For comparison, the untuned logistic regression had a cross-validated ROC AUC of 0.7675, so the tuned champion is 0.0050 above it in cross-validation.
<!-- END tuning -->

<!-- BEGIN threshold -->
## Decision threshold with cost

Champion (XGBoost) probabilities on the 800 test orders. Cost model: each false positive costs INR 15 (a proactive check on an order that would not have been refunded) and each false negative costs INR 120 (a refund that was not prevented); cost = FP x 15 + FN x 120.

| threshold   | TN   | FP   | FN   | TP   | precision   | recall   | f1     | cost_inr   |
|:------------|:-----|:-----|:-----|:-----|:------------|:---------|:-------|:-----------|
| 0.2         | 643  | 72   | 47   | 38   | 0.3455      | 0.4471   | 0.3897 | 6720       |
| 0.3         | 692  | 23   | 55   | 30   | 0.5660      | 0.3529   | 0.4348 | 6945       |
| 0.4         | 706  | 9    | 63   | 22   | 0.7097      | 0.2588   | 0.3793 | 7695       |
| 0.5         | 714  | 1    | 67   | 18   | 0.9474      | 0.2118   | 0.3462 | 8055       |

The cheapest threshold is 0.2 (total cost INR 6720), recorded as RISK_THRESHOLD in src/predict.py.

Limitation: this threshold was chosen on the test set, which is a known limitation; a separate validation split would be better.
<!-- END threshold -->

<!-- BEGIN interpretation -->
## Regularization and interpretation

### L1 vs L2 logistic regression

Same standardised training data (scaler fitted on the training part), C=0.1, random_state=42, solver="liblinear". liblinear is used because the default lbfgs solver does not support the L1 penalty and raises an error. The penalty is set with l1_ratio (0 = L2, 1 = L1) because the penalty argument is deprecated in scikit-learn 1.8; the coefficients are identical to penalty="l2" / "l1".

- L2: 0 of 41 coefficients are exactly 0.
- L1: 26 of 41 coefficients are exactly 0.
- Features removed by L1: order_value_inr, delivery_distance_km, promised_eta_min, actual_delivery_min, customer_age, customer_tenure_days, is_high_value_order, order_month, order_dayofweek, is_weekend, delay_ratio, value_per_item, membership_level_code, city_tier_Metro, city_tier_Tier-2, cuisine_category_North Indian, cuisine_category_South Indian, payment_mode_Card, payment_mode_Cash on Delivery, payment_mode_Wallet, weather_Clear, weather_Rain, distance_band_2-4km, distance_band_4-6km, segment_0, segment_1.

### Random forest (tuned, grid best_estimator_)

Out-of-bag score (accuracy): 0.9034.

Top 10 impurity importances, with permutation importance on the test set (scoring="roc_auc", n_repeats=10, random_state=42; the value is the mean drop in AUC when the feature is shuffled; for reporting only, nothing is chosen from it):

| feature              | impurity_importance   | perm_auc_drop_mean   | perm_auc_drop_std   | no_real_signal   |
|:---------------------|:----------------------|:---------------------|:--------------------|:-----------------|
| delay_min            | 0.4159                | 0.0457               | 0.0163              | no               |
| delay_ratio          | 0.2132                | 0.0516               | 0.0192              | no               |
| actual_delivery_min  | 0.1683                | 0.0134               | 0.0051              | no               |
| restaurant_rating    | 0.0702                | 0.0208               | 0.0079              | no               |
| delivery_distance_km | 0.0173                | -0.0015              | 0.0019              | yes              |
| promised_eta_min     | 0.017                 | -0.0011              | 0.0016              | yes              |
| value_per_item       | 0.0158                | -0.0002              | 0.0007              | yes              |
| order_value_inr      | 0.0091                | 0.0001               | 0.0008              | yes              |
| order_hour           | 0.0089                | -0.0025              | 0.001               | yes              |
| items_count          | 0.0084                | 0.0005               | 0.0007              | yes              |

The three most important features are delay_min, delay_ratio, actual_delivery_min, all delay measures, which makes business sense because a late delivery is the most direct cause of a refund request. restaurant_rating ranks 4 of the top 10, which also fits: poorly rated restaurants produce more complaints.

Features in the top 10 with no real signal (mean - 2 x std <= 0 on test ROC AUC drop): delivery_distance_km, promised_eta_min, value_per_item, order_value_inr, order_hour, items_count.
<!-- END interpretation -->

<!-- BEGIN fairness -->
## Fairness check (Metro vs Tier-2)

Champion (model_v2) on the test set at RISK_THRESHOLD = 0.2.

| city_tier   | n_orders   | n_positives   | share_predicted_risky   | recall   | precision   | mean_delay_min   |
|:------------|:-----------|:--------------|:------------------------|:---------|:------------|:-----------------|
| Metro       | 634        | 67            | 0.1199                  | 0.4179   | 0.3684      | 13.9038          |
| Tier-2      | 166        | 18            | 0.2048                  | 0.5556   | 0.2941      | 18.4880          |

| metric                                     | abs_gap   | acceptable (gap <= 0.10)   |
|:-------------------------------------------|:----------|:---------------------------|
| demographic parity (share predicted risky) | 0.0849    | yes                        |
| equalized odds, recall                     | 0.1376    | no                         |
| equalized odds, precision                  | 0.0743    | yes                        |

Rule used: a gap of at most 0.10 (absolute) is treated as acceptable. The demographic parity (share predicted risky) gap is 0.0849, which is acceptable. The equalized odds, recall gap is 0.1376, which is not acceptable. The equalized odds, precision gap is 0.0743, which is acceptable.

Tier-2 has only 18 positive test orders (of 166), so every gap here is indicative only; one more or fewer caught refund moves Tier-2 recall by several percentage points.

The share of orders predicted risky is higher in Tier-2 (0.2048 vs 0.1199 in Metro), and this partly reflects real extra delay in the data: the mean delay on Tier-2 test orders is 18.49 min against 13.90 min in Metro.

The recall gap is not acceptable under this rule (Tier-2 recall 0.5556 vs Metro 0.4179, so Tier-2 refunds are caught more often). Mitigation I would try: choose a separate decision threshold for each city tier to equalise recall, selecting the thresholds on a validation split (not the test set) and re-checking the gaps on the test set.

### Other groups: payment mode, weather, membership level and segment

Same test set, champion and threshold. A group with fewer than 10 positive orders is marked indicative only. Max gap = highest minus lowest group value of that metric within the attribute.

| attribute        | group              | n   | positives   | share_predicted_risky   | recall   | precision   | mean_delay_min   | note            |
|:-----------------|:-------------------|:----|:------------|:------------------------|:---------|:------------|:-----------------|:----------------|
| payment_mode     | UPI                | 423 | 49          | 0.1300                  | 0.3673   | 0.3273      | 14.15            |                 |
| payment_mode     | Card               | 137 | 11          | 0.1387                  | 0.3636   | 0.2105      | 14.67            |                 |
| payment_mode     | Cash on Delivery   | 154 | 16          | 0.1623                  | 0.6875   | 0.4400      | 15.90            |                 |
| payment_mode     | Wallet             | 86  | 9           | 0.1279                  | 0.5556   | 0.4545      | 16.74            | indicative only |
| weather          | Clear              | 640 | 61          | 0.1016                  | 0.3934   | 0.3692      | 13.46            |                 |
| weather          | Rain               | 160 | 24          | 0.2812                  | 0.5833   | 0.3111      | 20.44            |                 |
| membership_level | Basic              | 133 | 15          | 0.1353                  | 0.3333   | 0.2778      | 15.75            |                 |
| membership_level | Silver             | 221 | 27          | 0.1855                  | 0.5185   | 0.3415      | 15.74            |                 |
| membership_level | Gold               | 446 | 43          | 0.1143                  | 0.4419   | 0.3725      | 14.15            |                 |
| segment          | New low-tenure     | 134 | 15          | 0.1493                  | 0.4000   | 0.3000      | 16.40            |                 |
| segment          | Loyal frequent     | 528 | 53          | 0.1212                  | 0.4528   | 0.3750      | 14.32            |                 |
| segment          | Premium occasional | 138 | 17          | 0.1884                  | 0.4706   | 0.3077      | 15.41            |                 |

| attribute        | max_gap_share_predicted_risky   | max_gap_recall   | max_gap_precision   |
|:-----------------|:--------------------------------|:-----------------|:--------------------|
| payment_mode     | 0.0344                          | 0.3239           | 0.2440              |
| weather          | 0.1797                          | 0.1899           | 0.0581              |
| membership_level | 0.0712                          | 0.1852           | 0.0948              |
| segment          | 0.0672                          | 0.0706           | 0.0750              |

5 of 12 gaps exceed 0.10:

- payment_mode: the recall gap is 0.3239 (Cash on Delivery 0.6875 vs Card 0.3636). Mean delay does not explain it (15.90 vs 14.67 min); with 16 and 11 positives, sampling noise is a likely reason.
- payment_mode: the precision gap is 0.2440 (Wallet 0.4545 vs Card 0.2105). Indicative only: Wallet has fewer than 10 positives, too few to attribute the gap to any cause.
- weather: the share predicted risky gap is 0.1797 (Rain 0.2812 vs Clear 0.1016). Likely reason: Rain orders are delayed more on average (20.44 vs 13.46 min), and delay drives the model.
- weather: the recall gap is 0.1899 (Rain 0.5833 vs Clear 0.3934). Likely reason: Rain orders are delayed more on average (20.44 vs 13.46 min), and delay drives the model.
- membership_level: the recall gap is 0.1852 (Silver 0.5185 vs Basic 0.3333). Mean delay does not explain it (15.74 vs 15.75 min); with 27 and 15 positives, sampling noise is a likely reason.
<!-- END fairness -->

<!-- BEGIN versioning -->
## Model versioning

Models are saved with joblib; src/predict.py provides load_model(version), predict_one(order_dict) and predict_batch(input_csv, output_csv). The registry (models/model_registry.md) is written by code:

| version   | file         | training_data_file                               | model_type                                | key_hyperparameters                                                                                                      | test_roc_auc   | test_f1   | date       |
|:----------|:-------------|:-------------------------------------------------|:------------------------------------------|:-------------------------------------------------------------------------------------------------------------------------|:---------------|:----------|:-----------|
| v1        | model_v1.pkl | data/processed/orders_model.csv (80% train part) | StandardScaler + LogisticRegression       | C=1.0, max_iter=2000, solver=lbfgs                                                                                       | 0.7934         | 0.3429    | 2026-12-21 |
| v2        | model_v2.pkl | data/processed/orders_model.csv (80% train part) | XGBClassifier (tuned, RandomizedSearchCV) | n_estimators=100, learning_rate=0.05, max_depth=3, subsample=0.7, colsample_bytree=0.7, min_child_weight=1, reg_lambda=5 | 0.7862         | 0.3462    | 2026-12-21 |

### Consistency checks (python -m src.predict)

- load_model('v1') loaded: Pipeline
- load_model('v2') loaded: XGBClassifier
- load_model('v3') raises ValueError: OK
- v1: max |predict_batch - predict_one| over 20 orders = 5.55e-17 (OK, tolerance 1e-9)
- v2: max |predict_batch - predict_one| over 20 orders = 0.00e+00 (OK, tolerance 1e-9)
- is_high_value_order recomputed from IQR fences when missing: diff 0.00e+00 (OK)
- order_date as DD-MM-YYYY string equals ISO string: diff 0.00e+00 (OK)
- unknown customer_id C9999: segment assigned by segmenter = 1, probability = 0.0442 (OK)

All checks passed.
<!-- END versioning -->
