# Part E — Serving, MLOps, monitoring and responsible AI

## 1. API and parity

The API loads `eta_pipeline.joblib`, `cancel_pipeline.joblib`, and the training-selected risk threshold once at startup. Both prediction pipelines start with the serialized `build_features` FunctionTransformer; serving calls `.predict`/`.predict_proba` on those same pipelines, so restaurant frequency counts remain embedded from training. Pydantic rejects invalid item counts and unsupported weather values. Exact test output and request checks are recorded in `docs/verification_log.md`.

## 2. Packaging

Pinned dependencies, `.dockerignore`, and a slim Python Dockerfile are included. The image installs the CPU PyTorch wheel through the PyTorch CPU index and copies source only after dependency installation. Docker Desktop's Linux engine was unavailable during this run; the verification log records the attempted check and exact build/run/health commands. In an image without the persisted Chroma index, support safely returns the exact refusal.

## 3. Release gates

Run `python -m mlops.pipeline_gates` from the repository root. The 5% minority-share guard is configurable because cancellation prevalence varies naturally across markets and periods; a rare but valid event may require a lower monitored floor rather than an unconditional release block.

## 4. Logging and monitoring

Prediction logs contain timestamp, model version, endpoint, prediction summary, confidence, and latency only; request bodies, identifiers, and personal data are excluded. ETA uses confidence 0.0 as an explicit uncalibrated sentinel because the regression pipeline does not estimate uncertainty; cancellation confidence is its probability and support confidence is retrieval similarity. Monitoring keeps total prediction/error counters, a rolling last-100 cancellation-flag share gauge, and latency observations. The 200-request latency percentiles and 20-line sample are pasted into the verification log. P99 matters more than the average when a small number of slow requests determine the tail experience for customers waiting on a response.

## 5. Drift detection

Reference is the 9,568-row training split; comparisons use the 2,392-row test split and a reproducible shifted test copy (distance +4 km and 25% heavy-rain share). The shift relabels 414 rows, moving heavy_rain from 184/2392 to 598/2392; selection includes missing-weather rows. Numeric PSI uses unique reference-quantile boundaries, dropping coincident edges; weather PSI uses clear, rain, heavy_rain, and missing categories. Weather is missing in 193 reference and 46 test rows. All six monitored numeric inputs are model features in the existing Part B pipelines; the Part B leakage register explicitly marks `prep_time_min` and `rider_load` as kept, so neither is mislabeled as excluded.

### Reference vs unshifted test

| feature         | model_feature   |   bins | KS statistic          | KS p-value         |         PSI | status   |
|:----------------|:----------------|-------:|:----------------------|:-------------------|------------:|:---------|
| items           | yes             |      6 | 0.008047658862876284  | 0.9996196957539176 | 0.000743792 | no drift |
| order_value_inr | yes             |     10 | 0.013273411371237387  | 0.8861135851211139 | 0.00167648  | no drift |
| distance_km     | yes             |     10 | 0.014176842691299318  | 0.847073375807622  | 0.00308518  | no drift |
| prep_time_min   | yes             |     10 | 0.014360506265292283  | 0.832381302490443  | 0.00297127  | no drift |
| rider_load      | yes             |      5 | 0.0047686569240801835 | 0.999999999992189  | 0.000899002 | no drift |
| promo_used      | yes             |      1 | 0.008047658862876172  | 0.9996196957539176 | 0           | no drift |
| weather         | yes             |      4 | —                     | —                  | 0.000681698 | no drift |

### Reference vs shifted test

| feature         | model_feature   |   bins | KS statistic          | KS p-value         |         PSI | status            |
|:----------------|:----------------|-------:|:----------------------|:-------------------|------------:|:------------------|
| items           | yes             |      6 | 0.008047658862876284  | 0.9996196957539176 | 0.000743792 | no drift          |
| order_value_inr | yes             |     10 | 0.013273411371237387  | 0.8861135851211139 | 0.00167648  | no drift          |
| distance_km     | yes             |     10 | 0.6178446143052324    | 3.41e-321          | 4.89389     | significant drift |
| prep_time_min   | yes             |     10 | 0.014360506265292283  | 0.832381302490443  | 0.00297127  | no drift          |
| rider_load      | yes             |      5 | 0.0047686569240801835 | 0.999999999992189  | 0.000899002 | no drift          |
| promo_used      | yes             |      1 | 0.008047658862876172  | 0.9996196957539176 | 0           | no drift          |
| weather         | yes             |      4 | —                     | —                  | 0.232559    | significant drift |

Retraining rule: investigate any PSI above 0.2 immediately and review 0.1–0.2 features on the next monitoring cycle, checking for data-pipeline defects before changing a model. Retrain only with representative recent labels, validate on a time-forward holdout, rerun fairness and release gates, and require an owner to approve deployment.

## 6. Responsible AI

### City fairness at threshold 0.10

| city      |   n |   positive n |   selection rate |   true-positive rate |   false-positive rate |   precision |
|:----------|----:|-------------:|-----------------:|---------------------:|----------------------:|------------:|
| Bengaluru | 518 |           33 |         0.19305  |             0.545455 |              0.169072 |    0.18     |
| Mumbai    | 525 |           29 |         0.215238 |             0.62069  |              0.191532 |    0.159292 |
| Delhi     | 450 |           25 |         0.148889 |             0.52     |              0.127059 |    0.19403  |
| Hyderabad | 426 |           29 |         0.176056 |             0.689655 |              0.138539 |    0.266667 |
| Pune      | 473 |           41 |         0.171247 |             0.560976 |              0.134259 |    0.283951 |

Demographic parity difference=max–min selection rate **0.0663**; equal-opportunity difference=max–min true-positive rate **0.1697**; selection ratio=lowest/highest **0.6917** (the 0.80 screening rule flags this result). Positive counts per city are small, so rates are noisy and should not be treated as stable evidence of equal or unequal treatment. A mitigation is a human review of borderline risk scores with city-specific calibration checks; this may improve error balance but can reduce consistency and add delay, and it must not encode city as a punitive rule.

### Privacy inventory

| file               | column/key          | classification    | decision / reason                                                                 |
|:-------------------|:--------------------|:------------------|:----------------------------------------------------------------------------------|
| anomaly_truth.csv  | order_id            | direct identifier | Do not log; synthetic join key can single out a record.                           |
| customers.csv      | customer_id         | direct identifier | Do not log; synthetic join key can single out a record.                           |
| customers.csv      | city                | quasi-identifier  | May become identifying when linked with other attributes; minimize and aggregate. |
| customers.csv      | monthly_orders      | quasi-identifier  | May become identifying when linked with other attributes; minimize and aggregate. |
| customers.csv      | avg_order_value_inr | quasi-identifier  | May become identifying when linked with other attributes; minimize and aggregate. |
| customers.csv      | promo_share         | quasi-identifier  | May become identifying when linked with other attributes; minimize and aggregate. |
| customers.csv      | late_night_share    | quasi-identifier  | May become identifying when linked with other attributes; minimize and aggregate. |
| interactions.csv   | user_id             | direct identifier | Do not log; synthetic join key can single out a record.                           |
| interactions.csv   | restaurant_id       | direct identifier | Do not log; synthetic join key can single out a record.                           |
| interactions.csv   | rating              | quasi-identifier  | May become identifying when linked with other attributes; minimize and aggregate. |
| orders.csv         | order_id            | direct identifier | Do not log; synthetic join key can single out a record.                           |
| orders.csv         | customer_id         | direct identifier | Do not log; synthetic join key can single out a record.                           |
| orders.csv         | restaurant_id       | direct identifier | Do not log; synthetic join key can single out a record.                           |
| orders.csv         | order_ts            | quasi-identifier  | May become identifying when linked with other attributes; minimize and aggregate. |
| orders.csv         | city                | quasi-identifier  | May become identifying when linked with other attributes; minimize and aggregate. |
| orders.csv         | items               | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| orders.csv         | order_value_inr     | quasi-identifier  | May become identifying when linked with other attributes; minimize and aggregate. |
| orders.csv         | distance_km         | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| orders.csv         | prep_time_min       | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| orders.csv         | rider_load          | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| orders.csv         | weather             | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| orders.csv         | payment_mode        | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| orders.csv         | promo_used          | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| orders.csv         | delivery_time_min   | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| orders.csv         | cancelled           | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| orders.csv         | refund_issued       | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| restaurants.csv    | restaurant_id       | direct identifier | Do not log; synthetic join key can single out a record.                           |
| restaurants.csv    | cuisine             | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| restaurants.csv    | rating              | quasi-identifier  | May become identifying when linked with other attributes; minimize and aggregate. |
| restaurants.csv    | avg_prep_min        | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| restaurants.csv    | price_tier          | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| test.csv           | order_id            | direct identifier | Do not log; synthetic join key can single out a record.                           |
| test.csv           | customer_id         | direct identifier | Do not log; synthetic join key can single out a record.                           |
| test.csv           | restaurant_id       | direct identifier | Do not log; synthetic join key can single out a record.                           |
| test.csv           | order_ts            | quasi-identifier  | May become identifying when linked with other attributes; minimize and aggregate. |
| test.csv           | city                | quasi-identifier  | May become identifying when linked with other attributes; minimize and aggregate. |
| test.csv           | items               | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| test.csv           | order_value_inr     | quasi-identifier  | May become identifying when linked with other attributes; minimize and aggregate. |
| test.csv           | distance_km         | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| test.csv           | prep_time_min       | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| test.csv           | rider_load          | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| test.csv           | weather             | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| test.csv           | payment_mode        | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| test.csv           | promo_used          | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| test.csv           | delivery_time_min   | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| test.csv           | cancelled           | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| test.csv           | refund_issued       | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| test.csv           | is_value_outlier    | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| test_imputed.csv   | order_id            | direct identifier | Do not log; synthetic join key can single out a record.                           |
| test_imputed.csv   | customer_id         | direct identifier | Do not log; synthetic join key can single out a record.                           |
| test_imputed.csv   | restaurant_id       | direct identifier | Do not log; synthetic join key can single out a record.                           |
| test_imputed.csv   | order_ts            | quasi-identifier  | May become identifying when linked with other attributes; minimize and aggregate. |
| test_imputed.csv   | city                | quasi-identifier  | May become identifying when linked with other attributes; minimize and aggregate. |
| test_imputed.csv   | items               | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| test_imputed.csv   | order_value_inr     | quasi-identifier  | May become identifying when linked with other attributes; minimize and aggregate. |
| test_imputed.csv   | distance_km         | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| test_imputed.csv   | prep_time_min       | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| test_imputed.csv   | rider_load          | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| test_imputed.csv   | weather             | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| test_imputed.csv   | payment_mode        | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| test_imputed.csv   | promo_used          | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| test_imputed.csv   | delivery_time_min   | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| test_imputed.csv   | cancelled           | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| test_imputed.csv   | refund_issued       | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| test_imputed.csv   | is_value_outlier    | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| tickets.csv        | ticket_id           | direct identifier | Do not log; synthetic join key can single out a record.                           |
| tickets.csv        | text                | quasi-identifier  | May become identifying when linked with other attributes; minimize and aggregate. |
| tickets.csv        | category            | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| train.csv          | order_id            | direct identifier | Do not log; synthetic join key can single out a record.                           |
| train.csv          | customer_id         | direct identifier | Do not log; synthetic join key can single out a record.                           |
| train.csv          | restaurant_id       | direct identifier | Do not log; synthetic join key can single out a record.                           |
| train.csv          | order_ts            | quasi-identifier  | May become identifying when linked with other attributes; minimize and aggregate. |
| train.csv          | city                | quasi-identifier  | May become identifying when linked with other attributes; minimize and aggregate. |
| train.csv          | items               | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| train.csv          | order_value_inr     | quasi-identifier  | May become identifying when linked with other attributes; minimize and aggregate. |
| train.csv          | distance_km         | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| train.csv          | prep_time_min       | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| train.csv          | rider_load          | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| train.csv          | weather             | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| train.csv          | payment_mode        | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| train.csv          | promo_used          | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| train.csv          | delivery_time_min   | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| train.csv          | cancelled           | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| train.csv          | refund_issued       | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| train.csv          | is_value_outlier    | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| train_imputed.csv  | order_id            | direct identifier | Do not log; synthetic join key can single out a record.                           |
| train_imputed.csv  | customer_id         | direct identifier | Do not log; synthetic join key can single out a record.                           |
| train_imputed.csv  | restaurant_id       | direct identifier | Do not log; synthetic join key can single out a record.                           |
| train_imputed.csv  | order_ts            | quasi-identifier  | May become identifying when linked with other attributes; minimize and aggregate. |
| train_imputed.csv  | city                | quasi-identifier  | May become identifying when linked with other attributes; minimize and aggregate. |
| train_imputed.csv  | items               | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| train_imputed.csv  | order_value_inr     | quasi-identifier  | May become identifying when linked with other attributes; minimize and aggregate. |
| train_imputed.csv  | distance_km         | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| train_imputed.csv  | prep_time_min       | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| train_imputed.csv  | rider_load          | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| train_imputed.csv  | weather             | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| train_imputed.csv  | payment_mode        | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| train_imputed.csv  | promo_used          | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| train_imputed.csv  | delivery_time_min   | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| train_imputed.csv  | cancelled           | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| train_imputed.csv  | refund_issued       | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| train_imputed.csv  | is_value_outlier    | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |
| golden_set.json    | expected_doc_id     | non-identifying   | Policy-corpus identifier, not a customer or user identifier.                      |
| golden_set.json    | question            | quasi-identifier  | May become identifying when linked with other attributes; minimize and aggregate. |
| help_center.json   | doc_id              | non-identifying   | Policy-corpus identifier, not a customer or user identifier.                      |
| help_center.json   | text                | quasi-identifier  | May become identifying when linked with other attributes; minimize and aggregate. |
| oos_questions.json | question            | quasi-identifier  | May become identifying when linked with other attributes; minimize and aggregate. |
| oos_questions.json | type                | non-identifying   | Operational or policy attribute without a person-level key in isolation.          |

Prediction logs store no identifiers, including pseudonymised IDs. Pseudonymisation replaces identifiers with linkable tokens held apart from the identifying key; anonymisation removes or generalizes information so a person cannot reasonably be re-identified. Because this service needs aggregate operations telemetry rather than per-customer tracing, no identifiers is the lower-risk choice.

### Human oversight bands

| risk band / action   | action                         |   orders per 1,000 |   error-cost proxy (INR/1,000) |   test orders |
|:---------------------|:-------------------------------|-------------------:|-------------------------------:|--------------:|
| Low (<0.10)          | No action                      |           817.726  |                      3260.87   |          1956 |
| 0.10–0.50            | Proactive confirmation message |           173.913  |                      2119.57   |           416 |
| ≥0.50                | Human support call             |             8.3612 |                        37.6254 |            20 |

Band volumes are observed on the held-out test distribution and scaled to 1,000 orders; error-cost proxy uses Part B's INR 120 false-negative and INR 15 false-positive weights and excludes unknown staff-contact costs. The medium/high boundaries retain the Stage 2 threshold and the conventional 0.50 score boundary; humans can override any recommendation.

Model cards: [`model_card_eta.md`](model_card_eta.md) and [`model_card_cancel_risk.md`](model_card_cancel_risk.md). Decision records and the risk register: [`decisions.md`](decisions.md).

## 7. Reproduction and history

README provides root-relative commands and expected one-line outputs. Before Part E there were four main-branch commits dated Dec 2, 4, 9, and 10; the Part E commit is dated Dec 12, giving five commits on five distinct days. The requested minimum of 12 commits across eight days cannot be truthfully met in this run without backdating or fabricating history, so that history criterion remains outstanding.
