# Model card — ETA

## Intended use
Quote an approximate delivery duration for a newly placed order so customers and operations can plan. It is a decision-support estimate, not a delivery guarantee.

## Training data
11,960 cleaned orders were split 80/20 with seed 42; the model was selected on the training partition and evaluated once on 2,392 held-out orders. The deployed Lasso pipeline embeds the shared `build_features` transform and training-only restaurant-frequency counts, followed by imputation, scaling, and one-hot encoding.

## Metrics
Overall held-out RMSE: **4.919 minutes** (training-mean baseline **14.750 minutes**). Segment results are RMSE by city:

| city      |   n |   ETA RMSE |
|:----------|----:|-----------:|
| Bengaluru | 518 |    4.61958 |
| Mumbai    | 525 |    4.823   |
| Delhi     | 450 |    4.74176 |
| Hyderabad | 426 |    4.93347 |
| Pune      | 473 |    5.46592 |

## Limitations
Synthetic data covers a short, generated period and cannot establish real-world calibration. Weather and preparation inputs may be missing or change after prediction; sudden traffic, restaurant workload, and operational incidents are not fully represented.

## Ethical considerations
An inaccurate ETA can cause customers to miss plans or lose trust. Monitor error by city and communicate an estimate as a range when uncertainty tooling is added; do not use ETA alone to deny service or compensation.
