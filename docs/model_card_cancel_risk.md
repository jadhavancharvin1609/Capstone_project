# Model card — cancellation risk

## Intended use
Prioritize a low-friction confirmation message or human review for orders likely to be cancelled, before the order is finalized. The score must not automatically cancel an order or restrict a customer's account.

## Training data
The same 11,960 cleaned orders and stratified seed-42 80/20 split are used. The saved logistic-regression pipeline embeds the shared `build_features` transform and training-set restaurant-frequency counts. `delivery_time_min` and `refund_issued` are excluded as unavailable or post-outcome leakage. The threshold **0.10** was selected by minimum expected cost on training out-of-fold predictions.

## Metrics
Held-out PR-AUC **0.3405** at a positive rate of **6.56%**; probability threshold 0.10 yields precision 0.2110 and recall 0.5860. City segment metrics:

| city      |   n |   cancel PR-AUC |   cancel precision |   cancel recall |
|:----------|----:|----------------:|-------------------:|----------------:|
| Bengaluru | 518 |        0.244725 |           0.18     |        0.545455 |
| Mumbai    | 525 |        0.305504 |           0.159292 |        0.62069  |
| Delhi     | 450 |        0.365028 |           0.19403  |        0.52     |
| Hyderabad | 426 |        0.450308 |           0.266667 |        0.689655 |
| Pune      | 473 |        0.440311 |           0.283951 |        0.560976 |

## Limitations
Cancellation is naturally uncommon; per-city positive counts are small and segment precision/recall can vary substantially. Data is synthetic, and a change in incentives, payment behavior, or operations can invalidate calibration. A probability is not proof that a customer intends to cancel.

## Ethical considerations
Use scores to offer assistance, never to penalize customers. Audit errors and intervention rates across cities, retain human override, and reassess the threshold when costs or event rates change.
