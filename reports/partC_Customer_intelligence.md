# Part C - Customer intelligence

## 1. Customer segmentation

The four behavioral columns were standardized before distance-based clustering. K-Means uses `n_init=10` and seed 42. WCSS is K-Means inertia; the Dunn index is the minimum between-cluster Euclidean distance divided by the maximum within-cluster pairwise distance, calculated from the definition on the standardized observations.

| K | within_cluster_sum_squares | Dunn_index |
| --- | --- | --- |
| 2 | 3587.042519 | 0.174048 |
| 3 | 900.642647 | 0.334182 |
| 4 | 811.790502 | 0.010842 |
| 5 | 741.751326 | 0.013770 |
| 6 | 702.148664 | 0.028165 |
| 7 | 667.213076 | 0.028165 |

The WCSS curve has its clearest practical elbow at **K=3**: WCSS falls from 3,587.04 at K=2 to 900.64 at K=3, then only to 811.79 at K=4. The Dunn index supports that choice: K=3 reaches 0.334, above K=2's 0.174, while K=4 falls to 0.0108, indicating that further splitting creates poorly separated clusters. K=3 therefore balances compactness, separation, and actionable segment size.

## 2. Segment profiles and PCA

Cluster IDs are named from their unscaled behavioral means.

| segment_id | business_segment | customer_count | monthly_orders | avg_order_value_inr | promo_share | late_night_share | recommended_action |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Late-night Premium Loyalists | 338 | 5.075976 | 647.267929 | 0.150118 | 0.401598 | Promote premium late-night availability and moniter service coverage. |
| 1 | Everyday Value Seekers | 842 | 3.063040 | 280.618480 | 0.100843 | 0.054454 | Use weekday value bundles and low-friction repeat-order reminders. |
| 2 | Frequent Promo Planners | 620 | 9.007887 | 421.313806 | 0.450790 | 0.097419 | Target limited-time bundles and measure incremental margin after discount. |

PCA fitted on all four standardized customer features. Explained variance ratios sum to 1.000000000000; **3 components** are needed to retain at least 95% of variance.

| component | explained_variance_ratio | cumulative_ratio |
| --- | --- | --- |
| PC1 | 0.534105 | 0.534105 |
| PC2 | 0.404573 | 0.938679 |
| PC3 | 0.033699 | 0.972378 |
| PC4 | 0.027622 | 1.000000 |

Two-dimensional PCA coordinates of each K=3 centroid:

| segment | PC1 | PC2 |
| --- | --- | --- |
| Late-night Premium Loyalists | 1.433960 | 2.230463 |
| Everyday Value Seekers | -1.510578 | 0.039807 |
| Frequent Promo Planners | 1.269723 | -1.270023 |

PCA is a linear projection, so curved or otherwise nonlinear customer structure may not be represented well in its first two components. The projection also prioritizes variance rather than segment separation, so nearby points in this view are not necessarily behaviorally interchangeable.

## 3. Basket anomaly detection

The cleaned Part A train and test orders were combined. Numeric missing values in the five anomaly features were imputed with their combined-data medians. Ground truth is the 120 order IDs in `anomaly_truth.csv`; precision, recall, and F1 are computed against that set.

| method | flagged | true_positive | precision | recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Z-score |z| > 3 | 120 | 120 | 1.000000 | 1.000000 | 1.000000 |
| IQR fences (1.5xIQR) | 156 | 120 | 0.769231 | 1.000000 | 0.869565 |
| Isolation Forest (0.010) | 120 | 117 | 0.975000 | 0.975000 | 0.975000 |

## 4. Sensitivity and deployment

### Isolation Forest contamination sensitivity

| contamination | flagged | true_positive | precision | recall | F1 |
| --- | --- | --- | --- | --- | --- |
| 0.005000 | 60 | 60 | 1.000000 | 0.500000 | 0.666667 |
| 0.010000 | 120 | 117 | 0.975000 | 0.975000 | 0.975000 |
| 0.020000 | 240 | 120 | 0.500000 | 1.000000 | 0.666667 |

I would deploy the z-score rule for this dataset: it flags 120 baskets and matches all 120 ground-truth anomalies, giving 1.00 precision and recall, while remaining simple to audit. Strong skew is present (Part A order-value skewness 10.58), but masking is not apparent here because the planted extreme baskets still exceed three standard deviations; a larger or less separated contaminated tail could inflate the mean and standard deviation and hide anomalies. The item-based recommender separately beats its global-mean baseline on held-out RMSE, but that does not change the anomaly-method choice. These results are offline and may shift as order patterns change.

## 5. Item-based collaborative filtering

The user–restaurant matrix has 3,000 users × 80 restaurants and sparsity **91.7942%**. Ratings were split 80/20 at random with seed 42. The training matrix is user-mean-centred over that user's training ratings; missing ratings are zero in the centered matrix. Cosine similarities are item-item similarities between those restaurant columns.

For each test rating, the predictor uses only positively similar restaurants the user rated in the training split, chooses up to ten by descending similarity (ties by smaller restaurant ID), and adds the similarity-weighted centered rating to the user's training mean. It falls back to the user's mean when there are no positive neighbours and to the global training mean for a user with no training ratings. The held-out ratings are used only for evaluation.

Global-mean test RMSE: **1.175105**. Item-based test RMSE: **1.005450** — the item-based predictor is lower. At 91.8% sparsity, most user–restaurant pairs are unobserved; item similarities can borrow signal from the few ratings that overlap, though the limited overlap makes recommendations uncertain.

After evaluation, similarities and user means were refit on all ratings. Top-five recommendations exclude every restaurant already rated by that user anywhere in `interactions.csv`; sorting uses predicted rating rounded to six decimals, then ascending restaurant ID.

| user_id | rank | restaurant_id | predicted_rating |
| --- | --- | --- | --- |
| 1 | 1 | 71 | 2.469076 |
| 1 | 2 | 58 | 2.343936 |
| 1 | 3 | 56 | 2.288605 |
| 1 | 4 | 46 | 2.282392 |
| 1 | 5 | 6 | 2.278685 |
| 2 | 1 | 42 | 4.781524 |
| 2 | 2 | 68 | 4.723649 |
| 2 | 3 | 10 | 4.698831 |
| 2 | 4 | 8 | 4.680101 |
| 2 | 5 | 59 | 4.644614 |
| 3 | 1 | 1 | 4.000000 |
| 3 | 2 | 11 | 4.000000 |
| 3 | 3 | 12 | 4.000000 |
| 3 | 4 | 13 | 4.000000 |
| 3 | 5 | 14 | 4.000000 |
