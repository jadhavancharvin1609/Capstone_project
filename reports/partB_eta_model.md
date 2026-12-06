# Partt B Stage 1 - Customer ETA

## Framing

We predict `delivery_time_min` (minutes), a supervised regression problem. RMSE is the success metric and is interpretable in minutes. The baseline always predicts the Part A training-set mean. The acceptance criterion is at least a 30% reduction in final test RMSE versus this baseline; the baseline's test RMSE is shown as a reporting figure only.

Baseline test RMSE: **14.750 min**. Chosen model: **lasso** (selected by 5-fold CV on the 80% ETA fit partition). Final test RMSE=4.919 min, MAE=3.534 min, R²=0.8888; reduction vs baseline=66.65% — **meets** the 30% criterion.

## Features and leakage register

`build_features` is the first saved-pipeline step. It adds restaurant metadata, hour/peak/cyclical encodings, a distance-by-rain interaction, distance bands, and restaurant frequency. Frequency counts are `train.restaurant_id.value_counts().to_dict()` and use the full training set; they do not use the target. All imputers, scalers, and one-hot categories are fitted within each training fold or on training data only. Numeric variables are median-imputed; categorical variables are most-frequent-imputed and one-hot encoded. Linear-family encoding uses `drop='first'`; the baseline for each categorical variable is its first sorted category in training. Trees retain the full one-hot encoding.

| column | Decision and reason | Column |
| --- | --- | --- |
| order_id | Unique row identifier; no reusable predictive signal. | nan |
| customer_id | Raw customer identifier can memorize identities; no customer history is joined. | nan |
| restaurant_id | Raw ID replaced with training order frequency and restaurant metadata. | nan |
| order_ts | Raw timestamp replaced by hour, peak, and cyclical features. | nan |
| cancelled | Order outcome is not known when an ETA quote is shown; excluded to prevent leakage. | nan |
| refund_issued | Post-order outcome; direct leakage and unavailable at quote time. | nan |
| delivery_time_min | ETA target itself. | nan |
| is_value_outlier | Audit-only training-derived flag; not a serving feature. | nan |
| nan | Kept: assume the restaturants's current preparation estimate is available when ETA is first displayed; refresh it if live status changes. | prep_time_min |
| nan | Kept: assume current assigned rider workload is available to the ETA service at quote time. | rider_load |

Linear design rank with intercept: **33**, columns plus intercept: **33** (full column rank).

## Linear, KNN, regularisation

5-fold CV uses shuffled folds with seed 42 on the ETA fit partition (the first 80% of Part A training).

### KNN RMSE by k

| k | mean_cv_rmse | std_cv_rmse | val_rmse |
| --- | --- | --- | --- |
| 3 | 7.743597 | 0.207305 | 7.653994 |
| 5 | 7.352468 | 0.196599 | 7.233531 |
| 7 | 7.200688 | 0.178636 | 7.119949 |
| 9 | 7.156010 | 0.215399 | 7.008157 |
| 11 | 7.121256 | 0.209586 | 6.987235 |
| 13 | 7.116813 | 0.225571 | 6.985529 |
| 15 | 7.109107 | 0.216420 | 6.944333 |
| 17 | 7.122829 | 0.216810 | 6.948743 |
| 19 | 7.144226 | 0.218178 | 6.925429 |
| 21 | 7.149152 | 0.224490 | 6.913707 |
| 23 | 7.180755 | 0.217799 | 6.933281 |
| 25 | 7.206813 | 0.224839 | 6.929736 |
| 27 | 7.235047 | 0.234086 | 6.945479 |
| 29 | 7.251131 | 0.224867 | 6.951862 |
| 31 | 7.276077 | 0.221734 | 6.970975 |

### Linear regression: largest coefficients

| feature | coefficient_minutes | meaning |
| --- | --- | --- |
| cat__weather_heavy_rain | 14.251379 | heavy_rain verses clear baseline for weather: +14.251 minutes |
| num__distance_km | 11.068937 | One standard-deviation increase in distance_km changes ETA by +11.069 minutes |
| cat__weather_rain | 6.097667 | rain verses clear baseline for weather: +6.098 minutes |

Continuous coefficients are minutes per one-unit increase after scaling; dummy coefficients are minute differences from the baseline category.

### Regularisation grids

#### ridge

| alpha | mean_cv_rmse | std_cv_rmse | val_rmse |
| --- | --- | --- | --- |
| 0.001000 | 4.807166 | 0.147604 | 4.789474 |
| 0.007197 | 4.807165 | 0.147606 | 4.789471 |
| 0.051795 | 4.807161 | 0.147616 | 4.789452 |
| 0.372759 | 4.807138 | 0.147688 | 4.789312 |
| 2.682696 | 4.807112 | 0.148199 | 4.788407 |
| 19.306977 | 4.813094 | 0.151306 | 4.786306 |
| 138.949549 | 4.954051 | 0.162188 | 4.864072 |
| 1000.000000 | 5.605686 | 0.195555 | 5.370670 |

#### lasso

| alpha | mean_cv_rmse | std_cv_rmse | val_rmse |
| --- | --- | --- | --- |
| 0.001000 | 4.806116 | 0.147579 | 4.788173 |
| 0.007197 | 4.803135 | 0.147258 | 4.782396 |
| 0.051795 | 4.814919 | 0.146917 | 4.780844 |
| 0.372759 | 5.292134 | 0.166767 | 5.224556 |
| 2.682696 | 7.893743 | 0.198154 | 7.935249 |
| 19.306977 | 14.619195 | 0.193888 | 14.309301 |
| 138.949549 | 14.619195 | 0.193888 | 14.309301 |
| 1000.000000 | 14.619195 | 0.193888 | 14.309301 |

#### elastic_net

| alpha | mean_cv_rmse | std_cv_rmse | val_rmse |
| --- | --- | --- | --- |
| 0.001000 | 4.806631 | 0.148276 | 4.787503 |
| 0.007197 | 4.813908 | 0.151600 | 4.785690 |
| 0.051795 | 4.999982 | 0.163248 | 4.932029 |
| 0.372759 | 5.836417 | 0.207613 | 5.708158 |
| 2.682696 | 9.834667 | 0.224474 | 9.620346 |
| 19.306977 | 14.486313 | 0.197274 | 14.185503 |
| 138.949549 | 14.619195 | 0.193888 | 14.309301 |
| 1000.000000 | 14.619195 | 0.193888 | 14.309301 |

Selected strengths by minimum CV RMSE: ridge alpha=2.6827, lasso alpha=0.00719686, elastic_net alpha=0.001.

Chosen Lasso alpha=0.00719686; **4** coefficients are exactly zero. Zeroed features: num__hour, cat__city_Mumbai, cat__city_Pune, cat__cuisine_Pizza. A zero dummy means no estimated difference from its baseline category. Lasso's L1 penalty can drive coefficients exactly to zero; Ridge's L2 penalty shrinks coefficients continuously but generally does not set them exactly to zero.

## Ensembles and feature importance

Random forest OOB R²=0.8648; ETA validation R²=0.8648; test R² reporting figure=0.8668. Its constrained configuration is {"n_estimators": 50, "max_depth": 16, "min_samples_leaf": 3, "max_features": 0.7}. XGBoost early stopping best iteration: **162** on the same ETA validation partition.

Impurity importance:

| feature | importance |
| --- | --- |
| num__distance_km | 0.491552 |
| num__prep_time_min | 0.132874 |
| cat__distance_band_long | 0.087753 |
| num__distance_x_rain | 0.056355 |
| cat__distance_band_short | 0.043596 |

Permutation importance on ETA validation:

| feature | importance_drop_rmse |
| --- | --- |
| num__distance_km | 7.707355 |
| num__prep_time_min | 2.913049 |
| num__distance_x_rain | 1.113314 |
| num__rider_load | 0.700490 |
| num__peak_hour | 0.583181 |

The rankings may disagree because impurity importance favors variables with many possible split points, while permutation importance measures validation-score change and can divide credit across correlated features.

## Protocol and experiment log

One 80/20 ETA validation split (random_state=42) is shared by KNN/regularisation logging, forest OOB comparison, permutation importance, and XGBoost early stopping. Ridge uses exhaustive GridSearchCV over the eight-value alpha grid; the random forest uses RandomizedSearchCV for 20 sampled configurations. CV/search runs and their validation RMSE are in `experiments/experiment_log.csv`; test fields are blank except on the single FINAL row. No test score selected a model.

## Test residuals and segments

Residual (actual − predicted) mean=-0.043 min, standard deviation=4.920 min. A typical estimate is off by about 4.9 minutes (RMSE).

### RMSE by city

| city | n | rmse |
| --- | --- | --- |
| Bengaluru | 518 | 4.619583 |
| Delhi | 450 | 4.741759 |
| Hyderabad | 426 | 4.933474 |
| Mumbai | 525 | 4.822998 |
| Pune | 473 | 5.465921 |

### RMSE by distance band

| band | n | rmse | residual_sd |
| --- | --- | --- | --- |
| short (<3 km) | 950 | 3.591795 | 3.593686 |
| medium (>3 to 7 km) | 1021 | 4.201555 | 4.196127 |
| long (>7 km) | 330 | 5.585345 | 5.588899 |
| distance missing | 91 | 13.792043 | 13.841372 |

The distance-band errors widen from short to long trips. This pattern should be conveyed with a range or uncertainty cue, especially for the least reliable segment (long (>7 km)).

Limitations: the synthetic data may not capture real-world disruptions, and restaurant/customer behavior can shift after training. Some quote-time signals (preparation estimate and rider load) may be stale or unavailable in a production feed, so the displayed ETA should be refreshed as operational status changes.

## Saved artefact

'models/ETA_pipeline.joblib' size=0.00 MB; SHA-256 'b20c2d5f48acc46263d5d352921f64946b5f402e981cf035dd658c7bdf206ba5'. It loaded successfully five test rows. Never load a model file from an untrusted source.
