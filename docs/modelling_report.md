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
