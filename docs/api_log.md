# API Log

All requests below were sent over HTTP to a server started by src/api_log.py with this command (run from the repository root; localhost only).

Windows:

```
.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

macOS or Linux:

```
.venv/bin/python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Models are loaded at start-up, before the first request. Times are measured by the client and include the HTTP round trip.

## Summary

| endpoint           | case                                              | status   | time (ms)   |
|:-------------------|:--------------------------------------------------|:---------|:------------|
| GET /health        | service status                                    | 200      | 6.0         |
| POST /predict-risk | valid: a very late order (ORD000266)              | 200      | 45.5        |
| POST /predict-risk | valid: a slightly late order (ORD000001)          | 200      | 30.0        |
| POST /predict-risk | invalid: items_count 0                            | 422      | 10.3        |
| POST /triage       | valid: late delivery                              | 200      | 19.9        |
| POST /triage       | valid: payment problem                            | 200      | 17.6        |
| POST /triage       | invalid: empty text                               | 422      | 2.0         |
| POST /ask          | valid: first message of session demo-1            | 200      | 112.5       |
| POST /ask          | valid: follow-up in the same session, no order ID | 200      | 43.8        |
| POST /ask          | invalid: session_id missing                       | 422      | 4.3         |

## Request and response pairs

### 1. GET /health - service status

Response (status 200, 6.0 ms):

```json
{
  "status": "ok",
  "model_version": "v2",
  "risk_threshold": 0.2
}
```

### 2. POST /predict-risk - valid: a very late order (ORD000266)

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

Response (status 200, 45.5 ms):

```json
{
  "order_id": "ORD000266",
  "risk_probability": 0.7632220387458801,
  "risk_threshold": 0.2,
  "is_high_risk": true,
  "model_version": "v2"
}
```

### 3. POST /predict-risk - valid: a slightly late order (ORD000001)

Request:

```json
{
  "order_id": "ORD000001",
  "customer_id": "C0304",
  "order_date": "15-02-2026",
  "order_hour": 21,
  "city": "Bengaluru",
  "city_tier": "Metro",
  "cuisine_category": "Biryani",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 4,
  "order_value_inr": 334,
  "delivery_distance_km": 2.4,
  "promised_eta_min": 31,
  "actual_delivery_min": 60,
  "restaurant_rating": 3.8,
  "customer_age": 30.0,
  "customer_tenure_days": 978,
  "orders_last_90d": 18,
  "avg_order_value_inr": 283
}
```

Response (status 200, 30.0 ms):

```json
{
  "order_id": "ORD000001",
  "risk_probability": 0.15434952080249786,
  "risk_threshold": 0.2,
  "is_high_risk": false,
  "model_version": "v2"
}
```

### 4. POST /predict-risk - invalid: items_count 0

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
  "items_count": 0,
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

Response (status 422, 10.3 ms):

```json
{
  "error": "invalid request",
  "detail": [
    {
      "loc": [
        "body",
        "items_count"
      ],
      "msg": "Input should be greater than or equal to 1",
      "type": "greater_than_equal"
    }
  ]
}
```

### 5. POST /triage - valid: late delivery

Request:

```json
{
  "text": "my order has not arrived and it is late"
}
```

Response (status 200, 19.9 ms):

```json
{
  "category": "late_delivery",
  "confidence": 0.9819997549057007
}
```

### 6. POST /triage - valid: payment problem

Request:

```json
{
  "text": "money got debited but the order was not confirmed"
}
```

Response (status 200, 17.6 ms):

```json
{
  "category": "payment_failure",
  "confidence": 0.983201801776886
}
```

### 7. POST /triage - invalid: empty text

Request:

```json
{
  "text": ""
}
```

Response (status 422, 2.0 ms):

```json
{
  "error": "invalid request",
  "detail": [
    {
      "loc": [
        "body",
        "text"
      ],
      "msg": "String should have at least 1 character",
      "type": "string_too_short"
    }
  ]
}
```

### 8. POST /ask - valid: first message of session demo-1

Request:

```json
{
  "message": "My order ORD000266 was very late.",
  "session_id": "demo-1"
}
```

Response (status 200, 112.5 ms):

```json
{
  "answer": "Order ORD000266 arrived 104 minutes after the promised time (promised 30, actual 134 min), so under policy P01 you get a 100 INR wallet credit, added automatically within 24 hours. [P01]",
  "trace": [
    {
      "thought": "The message has the well-formed order ID ORD000266; look it up first.",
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
    },
    {
      "thought": "A valid order ID is present, so also score its refund risk.",
      "action": "predict_refund_risk",
      "action_input": "ORD000266",
      "observation": {
        "order_id": "ORD000266",
        "risk_probability": 0.7632220387458801,
        "is_high_risk": true,
        "threshold": 0.2
      }
    }
  ],
  "tools_called": [
    "get_order_details",
    "check_delay_compensation",
    "predict_refund_risk"
  ]
}
```

### 9. POST /ask - valid: follow-up in the same session, no order ID

Request:

```json
{
  "message": "Will I get any compensation for it?",
  "session_id": "demo-1"
}
```

Response (status 200, 43.8 ms):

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

### 10. POST /ask - invalid: session_id missing

Request:

```json
{
  "message": "How long does a card refund take?"
}
```

Response (status 422, 4.3 ms):

```json
{
  "error": "invalid request",
  "detail": [
    {
      "loc": [
        "body",
        "session_id"
      ],
      "msg": "Field required",
      "type": "missing"
    }
  ]
}
```

## Batch versus real-time

| mode                                          | orders per call   | total time (ms)    | time per order (ms)   |
|:----------------------------------------------|:------------------|:-------------------|:----------------------|
| real-time: predict_one (average of 100 calls) | 1                 | 2517.0 (100 calls) | 25.170                |
| batch: predict_batch (one call)               | 4000              | 67.0               | 0.0167                |

Timed in-process after the model was loaded; the batch time includes reading the input CSV and writing data/processed/risk_predictions.csv (520 of 4000 orders flagged risky).

Agreement check on 20 orders: largest difference between the in-memory predict_batch probability and predict_one = 0.00e+00 (tolerance 1e-9). The re-read CSV differs from the in-memory values by at most 2.96e-08 (tolerance 1e-6).

### Which mode to use

- Batch: the nightly list of high-risk orders to check proactively and to queue for human review (P12); nobody is waiting, so throughput matters.
- Real-time: the live chat agent and a single order lookup (/ask, /predict-risk); a customer or care executive is waiting, so the latency of one answer matters.
- Why: here the batch call costs 0.0167 ms per order against 25.170 ms one at a time (about 1504 times less), because feature building and the model run once over all rows instead of once per request.

<!-- BEGIN privacy -->
## Privacy checks

Written by src/privacy_check.py, which starts the API on localhost, sends /ask requests, then calls clear_session directly, and asserts each row. Not covered: the API has no authentication.

| check                                                      | result   | detail                                                                                                            |
|:-----------------------------------------------------------|:---------|:------------------------------------------------------------------------------------------------------------------|
| no customer_id or customer_age in /ask responses or traces | pass     | 9 messages, 12 trace steps                                                                                        |
| get_order_details returns only the fields the agent needs  | pass     | actual_delivery_min, city, delay_min, membership_level, order_id, order_value_inr, payment_mode, promised_eta_min |
| session memory is not written to disk                      | pass     | no file in the repository was created or modified while 9 messages were handled                                   |
| the API exposes only the four endpoints                    | pass     | GET /health, POST /ask, POST /predict-risk, POST /triage                                                          |
| clear_session empties key facts, buffer and vectors        | pass     | checked on the Memory object itself                                                                               |
| the same session_id remembers nothing after clear_session  | pass     | name and order ID are gone                                                                                        |
| clear_session reports an unknown session                   | pass     | returns False                                                                                                     |
| no name, phone, email or address column in the raw data    | pass     | orders.csv and tickets.csv headers                                                                                |
<!-- END privacy -->
<!-- BEGIN monitoring -->
## Monitoring

Written by src/monitor.py (`python -m src.monitor`). Baselines come from the train part; the confidence baseline comes from the test tickets, so batch (a) matches it by construction. Each batch is judged as one window. The script computes the signals when it is run; no scheduler is set up.

### (a) test split: 800 orders and 180 tickets

| signal                                 | value   | baseline   | trigger rule                 | triggered   |
|:---------------------------------------|:--------|:-----------|:-----------------------------|:------------|
| refund rate (%)                        | 10.625  | 10.688     | outside 8 to 13              | no          |
| mean delay_min                         | 14.86   | 14.30      | differs by more than 5 min   | no          |
| PSI of delay_min                       | 0.0113  | 0.0000     | above 0.2                    | no          |
| share predicted risky at 0.2 (%)       | 13.75   | 12.81      | moves by more than 5 points  | no          |
| ticket share app_or_account (%)        | 17.78   | 16.67      | moves by more than 10 points | no          |
| ticket share food_quality (%)          | 16.11   | 16.67      | moves by more than 10 points | no          |
| ticket share late_delivery (%)         | 16.11   | 16.67      | moves by more than 10 points | no          |
| ticket share payment_failure (%)       | 16.67   | 16.67      | moves by more than 10 points | no          |
| ticket share refund_status (%)         | 16.11   | 16.67      | moves by more than 10 points | no          |
| ticket share wrong_or_missing_item (%) | 17.22   | 16.67      | moves by more than 10 points | no          |
| median classify_ticket confidence      | 0.9794  | 0.9794     | below 0.8                    | no          |
| live precision at the threshold        | 0.3455  | n/a        | below 0.25                   | no          |

Retrain recommended: no

### (b) simulated drift: the same orders with actual_delivery_min + 15, no refund labels yet, and the same tickets

| signal                                 | value   | baseline   | trigger rule                 | triggered   |
|:---------------------------------------|:--------|:-----------|:-----------------------------|:------------|
| refund rate (%)                        | n/a     | 10.688     | outside 8 to 13              | n/a         |
| mean delay_min                         | 29.86   | 14.30      | differs by more than 5 min   | yes         |
| PSI of delay_min                       | 3.2956  | 0.0000     | above 0.2                    | yes         |
| share predicted risky at 0.2 (%)       | 44.88   | 12.81      | moves by more than 5 points  | yes         |
| ticket share app_or_account (%)        | 17.78   | 16.67      | moves by more than 10 points | no          |
| ticket share food_quality (%)          | 16.11   | 16.67      | moves by more than 10 points | no          |
| ticket share late_delivery (%)         | 16.11   | 16.67      | moves by more than 10 points | no          |
| ticket share payment_failure (%)       | 16.67   | 16.67      | moves by more than 10 points | no          |
| ticket share refund_status (%)         | 16.11   | 16.67      | moves by more than 10 points | no          |
| ticket share wrong_or_missing_item (%) | 17.22   | 16.67      | moves by more than 10 points | no          |
| median classify_ticket confidence      | 0.9794  | 0.9794     | below 0.8                    | no          |
| live precision at the threshold        | n/a     | n/a        | below 0.25                   | n/a         |

Retrain recommended: yes
<!-- END monitoring -->
