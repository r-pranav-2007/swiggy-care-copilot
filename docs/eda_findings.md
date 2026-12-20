# EDA Findings

EDA uses the raw orders with exact duplicate rows removed (4000 of 4080 rows), and each statistic skips missing values in its own column.

## (a) Five-number summary and skewness

| column               |   min |    Q1 |   median |    Q3 |   max |   skewness |
|:---------------------|------:|------:|---------:|------:|------:|-----------:|
| order_value_inr      |  95   | 245   |    311   | 429   |  8874 |     12.594 |
| delivery_distance_km |   0.4 |   2.4 |      3.7 |   5.4 |    14 |      1.065 |
| actual_delivery_min  |  13   |  39   |     49   |  59   |   290 |      2.599 |
| restaurant_rating    |   2.5 |   3.7 |      4.1 |   4.4 |     5 |     -0.137 |

The most skewed column is order_value_inr (skewness 12.594); a few very large orders far above the typical value stretch its right tail.

## (b) Outliers by the 1.5 x IQR rule

| column               |    Q1 |    Q3 |   IQR |   lower_fence |   upper_fence |   outliers |
|:---------------------|------:|------:|------:|--------------:|--------------:|-----------:|
| order_value_inr      | 245   | 429   | 184   |        -31    |        705    |        410 |
| delivery_distance_km |   2.4 |   5.4 |   3   |         -2.1  |          9.9  |        105 |
| actual_delivery_min  |  39   |  59   |  20   |          9    |         89    |        105 |
| restaurant_rating    |   3.7 |   4.4 |   0.7 |          2.65 |          5.45 |         12 |

## (c) Correlation with refund_requested (sorted by absolute value)

| column               |   correlation |   abs_correlation |
|:---------------------|--------------:|------------------:|
| actual_delivery_min  |        0.3323 |            0.3323 |
| restaurant_rating    |       -0.1226 |            0.1226 |
| order_hour           |        0.0784 |            0.0784 |
| items_count          |        0.0503 |            0.0503 |
| avg_order_value_inr  |        0.0366 |            0.0366 |
| orders_last_90d      |       -0.0364 |            0.0364 |
| customer_tenure_days |       -0.0175 |            0.0175 |
| delivery_distance_km |        0.0161 |            0.0161 |
| promised_eta_min     |        0.0143 |            0.0143 |
| customer_age         |       -0.0074 |            0.0074 |
| order_value_inr      |        0.0032 |            0.0032 |

## (d) Refund rate by group

### By city_tier

| city_tier   | orders   | refunds   | refund_rate_pct   |
|:------------|:---------|:----------|:------------------|
| Metro       | 3183     | 320       | 10.05             |
| Tier-2      | 817      | 107       | 13.10             |

By city_tier, the refund rate is highest for Tier-2 (13.10%) and lowest for Metro (10.05%).

### By payment_mode

| payment_mode     | orders   | refunds   | refund_rate_pct   |
|:-----------------|:---------|:----------|:------------------|
| Card             | 743      | 80        | 10.77             |
| Cash on Delivery | 694      | 84        | 12.10             |
| UPI              | 2157     | 217       | 10.06             |
| Wallet           | 406      | 46        | 11.33             |

By payment_mode, the refund rate is highest for Cash on Delivery (12.10%) and lowest for UPI (10.06%).

### By weather

| weather   | orders   | refunds   | refund_rate_pct   |
|:----------|:---------|:----------|:------------------|
| Clear     | 3230     | 314       | 9.72              |
| Rain      | 770      | 113       | 14.68             |

By weather, the refund rate is highest for Rain (14.68%) and lowest for Clear (9.72%).
