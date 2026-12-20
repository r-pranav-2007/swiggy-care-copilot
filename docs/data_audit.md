# Data Audit

## Raw shape

The raw orders file has 4080 rows and 21 columns.

## Column dtypes

| column               | dtype   |
|:---------------------|:--------|
| order_id             | str     |
| customer_id          | str     |
| order_date           | str     |
| order_hour           | int64   |
| city                 | str     |
| city_tier            | str     |
| cuisine_category     | str     |
| membership_level     | str     |
| payment_mode         | str     |
| weather              | str     |
| items_count          | int64   |
| order_value_inr      | int64   |
| delivery_distance_km | float64 |
| promised_eta_min     | int64   |
| actual_delivery_min  | int64   |
| restaurant_rating    | float64 |
| customer_age         | float64 |
| customer_tenure_days | int64   |
| orders_last_90d      | int64   |
| avg_order_value_inr  | int64   |
| refund_requested     | int64   |

## Missing values per column

| column               |   missing_count |
|:---------------------|----------------:|
| order_id             |               0 |
| customer_id          |               0 |
| order_date           |               0 |
| order_hour           |               0 |
| city                 |               0 |
| city_tier            |               0 |
| cuisine_category     |               0 |
| membership_level     |               0 |
| payment_mode         |               0 |
| weather              |               0 |
| items_count          |               0 |
| order_value_inr      |               0 |
| delivery_distance_km |               0 |
| promised_eta_min     |               0 |
| actual_delivery_min  |               0 |
| restaurant_rating    |             169 |
| customer_age         |             195 |
| customer_tenure_days |               0 |
| orders_last_90d      |               0 |
| avg_order_value_inr  |               0 |
| refund_requested     |               0 |

## Duplicate rows

Number of fully duplicated rows: 80

## Numeric summary

|       |   order_hour |   items_count |   order_value_inr |   delivery_distance_km |   promised_eta_min |   actual_delivery_min |   restaurant_rating |   customer_age |   customer_tenure_days |   orders_last_90d |   avg_order_value_inr |   refund_requested |
|:------|-------------:|--------------:|------------------:|-----------------------:|-------------------:|----------------------:|--------------------:|---------------:|-----------------------:|------------------:|----------------------:|-------------------:|
| count |     4080     |      4080     |          4080     |               4080     |           4080     |              4080     |            3911     |       3885     |               4080     |          4080     |              4080     |           4080     |
| mean  |       17.283 |         3.589 |           397.344 |                  4.132 |             36.512 |                50.958 |               4.084 |         40.798 |                557.574 |            10.913 |               370.72  |              0.107 |
| std   |        3.78  |         1.584 |           370.4   |                  2.369 |              9.917 |                18.84  |               0.492 |         13.889 |                293.422 |             5.775 |               184.174 |              0.309 |
| min   |       10     |         1     |            95     |                  0.4   |             15     |                13     |               2.5   |         18     |                  3     |             1     |               156     |              0     |
| 25%   |       14     |         2     |           244.75  |                  2.4   |             29     |                39     |               3.7   |         28     |                417.75  |             5     |               262     |              0     |
| 50%   |       18     |         3     |           312     |                  3.7   |             35     |                49     |               4.1   |         41     |                588     |            13     |               298.5   |              0     |
| 75%   |       20     |         5     |           430     |                  5.4   |             42     |                59     |               4.4   |         53     |                755     |            15     |               355     |              0     |
| max   |       23     |         9     |          8874     |                 14     |             80     |               290     |               5     |         65     |               1309     |            22     |               963     |              1     |

## Cleaning decisions

### Duplicates

Exact duplicate rows removed (first occurrence kept): 80. Rows 4080 -> 4000.

### Missing values (median imputation)

- restaurant_rating: 165 missing after dedup (4.12% of rows), filled with the median 4.1 (skewness -0.137). Ratings are bounded to 2.5-5.0 and slightly skewed, so the median is a typical value that outliers cannot pull.
- customer_age: 189 missing after dedup (4.72% of rows), filled with the median 41.0 (skewness -0.009). Only a small share is missing, so a single central value changes the column little, and the median stays an actual age-like value and is robust to any extreme ages.

The medians are computed after deduplication.

### High-value orders (IQR rule, flagged not deleted)

Q1 = 245, Q3 = 429, IQR = 184; lower fence = -31 INR, upper fence = 705 INR. Orders flagged in is_high_value_order: 410 of 4000 (10.25%).

Of the 410 flagged orders, 405 belong to customers whose usual average order value (avg_order_value_inr) is above the overall median of 299 INR; only 8 orders are the injected extremes (4,500 INR or more). Most flagged orders are therefore genuine high-spend customers, a real segment, and deleting them would bias the model toward low-spend customers. The injected extremes are kept too but remain flagged.

### Distance bands

Edges [0, 2, 4, 6, 9, 14] with labels ['0-2km', '2-4km', '4-6km', '6-9km', '9-14km'] (pd.cut, include_lowest=True). Every row lands in a band (no missing values).

| distance_band   |   rows |
|:----------------|-------:|
| 0-2km           |    758 |
| 2-4km           |   1471 |
| 4-6km           |   1021 |
| 6-9km           |    591 |
| 9-14km          |    159 |

### Membership encoding

membership_level_code uses the explicit mapping {'Basic': 0, 'Silver': 1, 'Gold': 2}. An alphabetical integer encoding would give Basic=0, Gold=1, Silver=2, which breaks the real order Basic < Silver < Gold. It would also tell a model that Gold sits between Basic and Silver.

### No scaling in build_features

No scaling is done here: the scaler is fitted on the training split only in Part B, so statistics from the test rows never leak into it. Known simplification: the cleaning medians, the IQR fences and the later segmentation are computed on all 4000 rows by design.
