# Part B Stage 2 — Cancellation risk

## Framing and imbalance

Positive class: `cancelled=1`. Accuracy and ROC-AUC can hide poor performance on a rare positive class because a model can rank well while flagging few cancellations, and the large negative class dominates accuracy. Precision-recall AUC directly tracks the precision/recall trade-off on cancellations, so it is the headline comparison here.

Train: 8,942 completed, 626 cancelled (6.543% positive). Test: 2,235 completed, 157 cancelled (6.564%). Never-cancelled dummy test accuracy: **0.9344**. No-skill PR-AUC (positive rate): **0.0654**.

## Leakage audit

A deliberately leaky logistic regression using `refund_issued` and `delivery_time_min` achieved test ROC-AUC **0.9975**. Both outcomes are unavailable when an order is placed, so all subsequent cancellation models exclude them.

| column | availability and decision |
| 
--- | --- |
| order_id | Unique row identifier; no reusable predictive signal. |
| customer_id | Raw customer identifier can memorize identities; no customer history is joined. |
| restaurant_id | Raw ID replaced with training order frequency and restaurant metadata. |
| order_ts | Raw timestamp replaced by hour, peak, and cyclical features. |
| cancelled | Order outcome is not known when an ETA quote is shown; excluded to prevent leakage. |
| is_value_outlier | Audit-only training-derived flag; not a serving feature. |
| prep_time_min | Kept: use current restaurant preparation estimate at order time; refresh if not live. |
| rider_load | Kept: assume current rider workload is available when the order is scored. |
| refund_issued | Excluded: post-outcome event, unavailable at order time (leakage demonstration only). |
| delivery_time_min | Excluded: target only known after fulfillment; leakage demonstration only. |

## Logistic regression at threshold 0.5

Default logistic confusion matrix (rows actual 0/1, columns predicted 0/1):

| predicted 0 | predicted 1 |
| 
--- | --- |
| 2229 | 6 |
| 143 | 14 |

Precision=0.700000, recall=0.089172, F1=0.158192. Hand-calculated from TP/FP/FN assertions passed.

Inverse-frequency class-weighted logistic confusion matrix:

| predicted 0 | predicted 1 |
| 
--- | --- |
| 1656 | 579 |
| 44 | 113 |

Precision=0.163295, recall=0.719745, F1=0.266196; hand calculation assertions passed.

Five default-logistic predictions show that a probability is a score, while a class is the result of applying 0.5:

| order_id | predicted_class_0.5 | predicted_probability |
| 
--- | --- | --- |
| 100376 | 0 | 0.020251 |
| 105045 | 0 | 0.189893 |
| 105272 | 0 | 0.011864 |
| 104708 | 0 | 0.006767 |
| 101619 | 1 | 0.541253 |

## Stratified 5-fold comparison

All five approaches use the same shuffled StratifiedKFold (seed 42). The SMOTE pipeline applies oversampling after fold-local feature building and preprocessing, so only training-fold observations are resampled; validation folds and test rows are untouched.

| approach | precision_mean | recall_mean | f1_mean | pr_auc_mean | roc_auc_mean | pr_auc_std |
| 
--- | --- | --- | --- | --- | --- | --- |
| Logistic regression (default) | 0.460867 | 0.047898 | 0.086546 | 0.262162 | 0.779862 | 0.037993 |
| XGBoost (scale_pos_weight) | 0.170744 | 0.655010 | 0.270754 | 0.261856 | 0.779168 | 0.032295 |
| Logistic regression (class_weight=balanced) | 0.152629 | 0.682171 | 0.249369 | 0.249871 | 0.777245 | 0.033205 |
| Logistic regression + SMOTE | 0.155360 | 0.683797 | 0.253140 | 0.249714 | 0.775162 | 0.030155 |
| Random forest (class_weight=balanced) | 0.252051 | 0.409029 | 0.311274 | 0.243977 | 0.767665 | 0.037813 |

Selected by mean CV PR-AUC: **Logistic regression (default)**. Top-two means differ by 0.00031; the top model's fold standard deviation is 0.03799. This is within one fold standard deviation, so the leaders are a near-tie; the stated mean PR-AUC rule selects the top row.

## Decision tree and pruning

Unpruned tree PR-AUC: train=1.000000, test=0.078406; pruned tree (`max_depth=5`, `min_samples_leaf=40`) PR-AUC: train=0.242370, test=0.217661. Train-test gap changed from 0.921594 to 0.024710. Root Gini hand calculation=0.122291609574, library=0.122291609574; assertion passed.

Pruned rules (depth at most 4):

```text
|--- num__distance_km <= 8.265
|   |--- cat__payment_mode_cod <= 0.500
|   |   |--- num__order_value_inr <= 1073.500
|   |   |   |--- num__rider_load <= 2.500
|   |   |   |   |--- num__distance_x_rain <= 4.375
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- num__distance_x_rain >  4.375
|   |   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  2.500
|   |   |   |   |--- num__distance_km <= 6.905
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- num__distance_km >  6.905
|   |   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  1073.500
|   |   |   |--- num__rider_load <= 3.500
|   |   |   |   |--- num__promo_used <= 0.500
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- num__promo_used >  0.500
|   |   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  3.500
|   |   |   |   |--- num__distance_km <= 4.290
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- num__distance_km >  4.290
|   |   |   |   |   |--- class: 0
|   |--- cat__payment_mode_cod >  0.500
|   |   |--- num__rider_load <= 4.500
|   |   |   |--- num__order_value_inr <= 1150.000
|   |   |   |   |--- num__rider_load <= 1.500
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- num__rider_load >  1.500
|   |   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  1150.000
|   |   |   |   |--- num__rider_load <= 2.500
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- num__rider_load >  2.500
|   |   |   |   |   |--- class: 0
|   |   |--- num__rider_load >  4.500
|   |   |   |--- num__order_value_inr <= 747.500
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  747.500
|   |   |   |   |--- class: 1
|--- num__distance_km >  8.265
|   |--- num__rider_load <= 2.500
|   |   |--- cat__payment_mode_cod <= 0.500
|   |   |   |--- num__order_value_inr <= 1013.500
|   |   |   |   |--- cat__price_tier_1 <= 0.500
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- cat__price_tier_1 >  0.500
|   |   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  1013.500
|   |   |   |   |--- num__hour <= 19.500
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- num__hour >  19.500
|   |   |   |   |   |--- class: 0
|   |   |--- cat__payment_mode_cod >  0.500
|   |   |   |--- num__order_value_inr <= 586.000
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  586.000
|   |   |   |   |--- class: 0
|   |--- num__rider_load >  2.500
|   |   |--- num__order_value_inr <= 580.500
|   |   |   |--- num__prep_time_min <= 18.250
|   |   |   |   |--- class: 0
|   |   |   |--- num__prep_time_min >  18.250
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  580.500
|   |   |   |--- num__hour <= 14.500
|   |   |   |   |--- class: 0
|   |   |   |--- num__hour >  14.500
|   |   |   |   |--- num__avg_prep_min <= 20.450
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- num__avg_prep_min >  20.450
|   |   |   |   |   |--- class: 1

```

## Threshold by business cost

Out-of-fold probabilities from the selected approach chose threshold **0.10** (cost on OOF: INR 5667.33/1,000 orders). Test at selected threshold: cost=INR 5418.06/1,000, precision=0.2110, recall=0.5860, confusion TN/FP/FN/TP=1891/344/65/92. At 0.50: cost=INR 7211.54/1,000, precision=0.7000, recall=0.0892, confusion TN/FP/FN/TP=2229/6/143/14. Threshold selection used training OOF predictions only.

## Tree explanation with SHAP

Since the selected model is not tree-based, an XGBoost tree model is fitted for interpretation only; SHAP values are checked against raw log-odds margins.

| feature | mean_abs_shap |
| 
--- | --- |
| num__rider_load | 0.454578 |
| num__distance_km | 0.434837 |
| num__order_value_inr | 0.408914 |
| cat__payment_mode_cod | 0.405130 |
| num__promo_used | 0.230860 |

**highest risk** (order 107570): base=0.053386, raw margin=2.961707, probability=0.9508; contributions: num__distance_km +0.853058, cat__weather_heavy_rain +0.714754, cat__payment_mode_cod +0.514728. This Pune order has estimated cancellation risk 95.1%; operations can prioritize a confirmation call.

**near-median risk** (order 108338): base=0.053386, raw margin=-0.849622, probability=0.2995; contributions: num__items -0.926083, cat__weather_heavy_rain +0.703512, num__order_value_inr +0.608837. This Mumbai order has estimated cancellation risk 30.0%; operations can prioritize a confirmation call.

**lowest risk** (order 103706): base=0.053386, raw margin=-3.763501, probability=0.0227; contributions: num__rider_load -1.139784, num__avg_prep_min -0.612473, num__promo_used -0.498721. This Pune order has estimated cancellation risk 2.3%; operations can prioritize a confirmation call.

## Saved artefacts

`models/cancel_pipeline.joblib` size=0.00 MB (limit 25 MB); `models/cancel_threshold.json` stores the training-OOF selected threshold. Never load model files from untrusted sources.
