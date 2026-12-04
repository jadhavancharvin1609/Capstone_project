# Part A: data audit and statistical analysis

All split-dependent estimates below use the training split only. The stratified 80/20 split uses seed 42 and occurs before outlier fences, imputation, exploratory statistics, or hypothesis tests. The test split is used only for applying training-learned fences and fill values.

## Cleaning and preparation log

† Missing cells counts total missing values across distance_km, prep_time_min, rider_load, and weather.

| Stage | Rows | Missing cells† | Notes |
| --- | --- | --- | --- |
| Raw input | 12400 | 1245 | orders.csv loaded with literal NA preserved |
| cleaning step 1: exact duplicates | 12000 | 1200 | 400 duplicate rows removed |
| cleaning step 2: standardize strings | 12000 | 1440 | Text NA in weather converted to missing |
| cleaning step 3: correct types | 12000 | 1440 | Currency numeric; both timestamp formats parsed explicitly |
| cleaning step 4: remove impossible values | 11960 | 1437 | Removed zero-item and negative-distance rows |
| Outlier flags (train) | 9568 | 1148 | 124 flagged; train-only IQR fences [-589.000, 2059.000] |
| Outlier flags (test) | 2392 | 289 | 124 flagged with the same train-only fences |
| Imputation (train) | 9568 | 0 | Training medians and weather mode applied |
| Imputation (test) | 2392 | 0 | Same training fills applied; zero missing values |

Cleaned rows: **11,960**. Split sizes: train **9,568**, test **2,392**.

Outlier fences from training order_value_inr: Q1=404.000, Q3=1066.000, IQR=662.000, lower=-589.000, upper=2059.000. Flagged rows: train **124**, test **124**; flags are retained and values are neither capped nor removed.

Training fills applied to both splits: distance_km=3.56, prep_time_min=18.2, rider_load=2.0, weather=clear. Imputed files have zero missing cells.

## Enriched training tables

Restaurant and customer left joins had no unmatched records.

### Mean delivery time, order count, and cancellation rate by city and weather

| city | weather | mean_delivery_time_min | order_count | cancellation_rate |
| --- | --- | --- | --- | --- |
| Bengaluru | clear | 51.683033 | 1332 | 0.059309 |
| Bengaluru | heavy_rain | 65.616429 | 140 | 0.164286 |
| Bengaluru | rain | 57.987857 | 420 | 0.052381 |
| Delhi | clear | 51.387730 | 1304 | 0.052147 |
| Delhi | heavy_rain | 64.714094 | 149 | 0.134228 |
| Delhi | rain | 57.213203 | 409 | 0.046455 |
| Hyderabad | clear | 51.418014 | 1249 | 0.056845 |
| Hyderabad | heavy_rain | 65.838655 | 119 | 0.117647 |
| Hyderabad | rain | 56.650411 | 365 | 0.063014 |
| Mumbai | clear | 51.495473 | 1502 | 0.073236 |
| Mumbai | heavy_rain | 64.611290 | 186 | 0.134409 |
| Mumbai | rain | 58.149884 | 431 | 0.074246 |
| Pune | clear | 51.621429 | 1372 | 0.051020 |
| Pune | heavy_rain | 67.693827 | 162 | 0.160494 |
| Pune | rain | 57.215187 | 428 | 0.056075 |

### Percentage of deliveries above 60 minutes by city

| city | percent_over_60 |
| --- | --- |
| Bengaluru | 30.285412 |
| Delhi | 30.719656 |
| Hyderabad | 29.197923 |
| Mumbai | 30.108542 |
| Pune | 30.020387 |

## NumPy cross-check

NumPy versus pandas maximum absolute difference: city-weather means **2.84217094304e-14**; city >60 percentages **0** (required tolerance 1e-6).

NumPy city-weather mean matrix (rows in city order; columns clear, rain, heavy_rain):

|  | clear | rain | heavy_rain |
| --- | --- | --- | --- |
| Bengaluru | 51.683033 | 57.987857 | 65.616429 |
| Mumbai | 51.495473 | 58.149884 | 64.611290 |
| Delhi | 51.387730 | 57.213203 | 64.714094 |
| Hyderabad | 51.418014 | 56.650411 | 65.838655 |
| Pune | 51.621429 | 57.215187 | 67.693827 |

## Exploratory analysis (training split)

### Skewness before and after log1p transform

| Feature | Raw skewness | log1p skewness |
| --- | --- | --- |
| delivery_time_min | 0.717260 | -0.073006 |
| order_value_inr | 10.577801 | 0.674052 |

### Three strongest numeric correlations with delivery time

| Feature | Correlation with delivery_time_min |
| --- | --- |
| distance_km | 0.797466 |
| prep_time_min | 0.375893 |
| rider_load | 0.193909 |

### Data quality

| Dimension | Defect and affected rows | Cleaning step |
| --- | --- | --- |
| Accuracy | 25 rows with items=0; 15 with negative distance | 4: remove impossible values |
| Completeness | 1432 rows with missing cells and/or text NA (246 weather text NA cells) | 2 converts text NA; other missing values retained for train-only imputation |
| Consistency | 2484 day-first timestamps; 1028 nonstandard city strings; 1254 currency strings | 2 standardises city; 3 parses dates and numeric currency |
| Timeliness | none found, 0 rows | 3 parses timestamps; assertion checks the stated window |

## Hypothesis tests (imputed training split)

Significance level: **α = 0.05** for every test.

### 1. Clear versus rain delivery time

H0: clear and rain delivery-time distributions have equal central tendency (equal means under the parametric test).  
H1: they differ.  
Shapiro–Wilk normality check, random sample of 500 per group (seed 42): clear W=0.965823, p=2.17467e-09; rain W=0.982344, p=9.23174e-06. At least one sample fails the α=0.05 normality check, so Mann–Whitney U test is used: statistic=89128.500000, p=3.99596e-15.  
Decision: Reject H0; clear and rainy orders show a statistically detectable difference in delivery time.

### 2. Delivery time across cities

H0: all five city delivery-time means are equal.  
H1: at least one city differs.  
Method: Kruskal–Wallis test, chosen because at least one sampled weather group failed the normality check in test 1.  
Statistic=2.993592, p=0.558898.  
Decision: Fail to reject H0; this analysis does not establish a city-level delivery-time difference.

### 3. Payment mode and cancellation independence

H0: payment_mode and cancelled are independent.  
H1: they are associated.  
Observed frequencies:

|  | 0 | 1 |
| --- | --- | --- |
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

Expected frequencies under H0:

|  | 0 | 1 |
| --- | --- | --- |
| card | 1810.269022 | 126.730978 |
| cod | 1701.858487 | 119.141513 |
| upi | 4577.541388 | 320.458612 |
| wallet | 852.331104 | 59.668896 |

Chi-square statistic=182.224912, p=2.91723e-39, degrees of freedom=3.  
Decision: Reject H0; payment mode is associated with cancellation in this sample. A significant association does not show that payment mode causes cancellation; other factors or selection effects may explain it.

### 4. 95% confidence interval for mean delivery time

Using x̄ ± 1.96·s/√n: n=9,568, x̄=53.916607 minutes, s=14.557477, 95% CI **[53.624911, 54.208304] minutes**. A 95% confidence procedure would capture the true population mean in 95% of repeated samples constructed this way; it does not mean there is a 95% probability that this fixed interval contains the mean.

For test 1, a Type I error means concluding rain and clear delivery times differ when they do not; a Type II error means missing a real difference.
