"""Run the complete Part A cleaning, split, audit, statistical analysis."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

from src.cleaning import (MISSING_COLUMNS, clean_orders, 
                          flag_outliers, impute_train_test)

DATA, REPORTS = ROOT / "data", ROOT / "reports"
REPORTS.mkdir(exist_ok=True)
AUDIT = REPORTS / "partA_data_audit.md"
audit_rows: list[dict] = []


def md_table(frame: pd.DataFrame, index: bool = False) -> str:
    view = frame.copy()
    if index:
        view.insert(0, "", view.index.astype(str))
    headers = [str(c) for c in view.columns]
    rows = [[f"{v:.6f}" if isinstance(v, (float, np.floating)) else str(v) for v in row]
            for row in view.itertuples(index=False, name=None)]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)

def record(stage: str, rows: int, missing: int, note: str = "") -> None:
    audit_rows.append({"Stage": stage, "Rows": rows, "Missing cells†": missing, "Notes": note})

# Preserve the literal weather token NA until cleaning step 2.
raw = pd.read_csv(DATA / "orders.csv", keep_default_na=False, na_values=[""])
raw_rows = len(raw)
raw_missing = int(raw[MISSING_COLUMNS].isna().sum().sum())
clean_log: list[dict] = []
cleaned = clean_orders(raw, audit=clean_log)
record("Raw input", len(raw), raw_missing, "orders.csv loaded with literal NA preserved")
step_notes = ["400 duplicate rows removed", "Text NA in weather converted to missing", 
              "Currency numeric; both timestamp formats parsed explicitly", "Removed zero-item and negative-distance rows"]
for entry, note in zip(clean_log, step_notes):
    record(entry["stage"], entry["rows"], entry["missing"], note)

assert not cleaned.duplicated().any(), "duplicate rows remain"
assert set(cleaned.city.unique()) == {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}
assert (cleaned["items"] >= 1).all()
assert (cleaned["items"] >= 1).all()
assert (cleaned.loc[cleaned.distance_km.notna(), "distance_km"] > 0).all()
assert cleaned.order_ts.notna().all()
assert cleaned.order_ts.between(pd.Timestamp("2026-01-01 00:00"), pd.Timestamp("2026-04-30 23:59"), inclusive="both").all()
assert pd.api.types.is_numeric_dtype(cleaned.order_value_inr)
print(f"Cleaned row count: {len(cleaned):,}")


# Split before any statistics, fences, or imputation; all learned quantities use train only.
train, test = train_test_split(cleaned, test_size=0.20, random_state=42, stratify=cleaned.cancelled)
train, test = train.reset_index(drop=True), test.reset_index(drop=True)
train, test, fences = flag_outliers(train, test)
train.to_csv(DATA / "train.csv", index=False)
test.to_csv(DATA / "test.csv", index=False)
record("Outlier flags (train)", len(train), int(train[MISSING_COLUMNS].isna().sum().sum()), 
       f"{fences['train_flags']} flagged; train-only IQR fences [{fences['lower']:.3f}, {fences['upper']:.3f}]")
record("Outlier flags (test)", len(test), int(test[MISSING_COLUMNS].isna().sum().sum()), 
       f"{fences['test_flags']} flagged with the same train-only fences")
train_imp, test_imp, fills = impute_train_test(train, test)
train_imp.to_csv(DATA / "train_imputed.csv", index=False)
test_imp.to_csv(DATA / "test_imputed.csv", index=False)
record("Imputation (train)", len(train_imp), int(train_imp[MISSING_COLUMNS].isna().sum().sum()), 
       "Training medians and weather mode applied")
record("Imputation (test)", len(test_imp), int(test_imp[MISSING_COLUMNS].isna().sum().sum()), 
       "Same training fills applied; zero missing values")


# Training-only enrichment and descriptive tables.
restaurants = pd.read_csv(DATA / "restaurants.csv")
customers = pd.read_csv(DATA / "customers.csv").drop(columns=["city"])
merged = train_imp.merge(restaurants, on="restaurant_id", how="left", indicator="_merge_restaurant")
merged = merged.merge(customers, on="customer_id", how="left", indicator="_merge_customer")
assert not (merged._merge_restaurant == "left_only").any()
assert not (merged._merge_customer == "left_only").any()
city_weather = (merged.groupby(["city", "weather"], observed=False)
                .agg(mean_delivery_time_min=("delivery_time_min", "mean"), order_count=("order_id", "size"),
                     cancellation_rate=("cancelled", "mean")).reset_index())
city_over60 = (merged.assign(over_60=merged.delivery_time_min > 60).groupby("city", observed=False)
               .agg(percent_over_60=("over_60", lambda x: 100 * x.mean())).reset_index())


# NumPy calculation uses category masks and broadcasting, with no per-order Python loop.
cities = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
weathers = ["clear", "rain", "heavy_rain"]
delivery = merged.delivery_time_min.to_numpy(dtype=float)
city_arr = merged.city.to_numpy()
weather_arr = merged.weather.to_numpy()
city_mask = city_arr[:, None] == np.asarray(cities)[None, :]
weather_mask = weather_arr[:, None] == np.asarray(weathers)[None, :]
counts = city_mask.astype(np.int64).T @ weather_mask.astype(np.int64)
sums = city_mask.astype(float).T @ (delivery[:, None] * weather_mask.astype(float))
numpy_means = sums / counts
numpy_pct = np.array([100 * (delivery[city_arr == c] > 60).mean() for c in cities])
pandas_matrix = city_weather.pivot(index="city", columns="weather", 
                                   values="mean_delivery_time_min").reindex(index=cities, columns=weathers).to_numpy()
pandas_pct = city_over60.set_index("city").reindex(cities).percent_over_60.to_numpy()
matrix_diff = float(np.nanmax(np.abs(numpy_means - pandas_matrix)))
pct_diff = float(np.nanmax(np.abs(numpy_pct - pandas_pct)))
assert matrix_diff < 1e-6, f"NumPy/Pandas city-weather mismatch: {matrix_diff}"
assert pct_diff < 1e-6, f"NumPy/Pandas city percentage mismatch: {pct_diff}"
print(f"Maximum absolute difference: city-weather means={matrix_diff:.12g}; city >60 percentages={pct_diff:.12g}")


# Descriptive analysis on training data only (raw training split for missingness-aware correlation).
skew_rows = []
for col in ["delivery_time_min", "order_value_inr"]:
    series = train[col].astype(float)
    skew_rows.append({"Feature": col, "Raw skewness": series.skew(), "log1p skewness": np.log1p(series).skew()})
skew_table = pd.DataFrame(skew_rows)
corr_candidates = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used", "cancelled"]
corr = train[corr_candidates + ["delivery_time_min"]].corr(numeric_only=True)["delivery_time_min"].drop("delivery_time_min")
top_corr = pd.DataFrame({"Feature": corr.abs().sort_values(ascending=False).head(3).index, 
                         "Correlation with delivery_time_min": corr.reindex(corr.abs().sort_values(ascending=False).head(3).index).values})


# Defects are described from the raw file; corrections map to the required cleaning steps.
raw_weather_na = raw.weather.astype(str).str.strip().eq("NA")
raw_zero_items = pd.to_numeric(raw["items"], errors="coerce").eq(0)
raw_negative_distance = pd.to_numeric(raw.distance_km, errors="coerce").lt(0)
city_issue = raw.city.astype(str).str.strip().ne(raw.city.astype(str).str.strip().str.title()) | raw.city.astype(str).str.strip().eq("Bangalore")
value_text = raw.order_value_inr.astype(str).str.startswith("INR ")
date_text = raw.order_ts.astype(str).str.contains("/")
missing_rows = raw[MISSING_COLUMNS].isna().any(axis=1) | raw_weather_na
raw_ts = raw.order_ts.astype(str)
raw_year_first = raw_ts.str.match(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$")
raw_day_first = raw_ts.str.match(r"^\d{2}/\d{2}/\d{4} \d{2}:\d{2}$")
parsed_raw_dates = pd.Series(pd.NaT, index=raw.index, dtype="datetime64[ns]")
parsed_raw_dates.loc[raw_year_first] = pd.to_datetime(raw_ts.loc[raw_year_first], format="%Y-%m-%d %H:%M", errors="coerce")
parsed_raw_dates.loc[raw_day_first] = pd.to_datetime(raw_ts.loc[raw_day_first], format="%d/%m/%Y %H:%M", errors="coerce")
outside = ~parsed_raw_dates.between(pd.Timestamp("2026-01-01"), pd.Timestamp("2026-04-30 23:59"), inclusive="both")
quality = pd.DataFrame([
    {"Dimension": "Accuracy", "Defect and affected rows": f"{int(raw_zero_items.sum())} rows with items=0; {int(raw_negative_distance.sum())} with negative distance", "Cleaning step": "4: remove impossible values"},
    {"Dimension": "Completeness", "Defect and affected rows": f"{int(missing_rows.sum())} rows with missing cells and/or text NA ({int(raw_weather_na.sum())} weather text NA cells)", 
     "Cleaning step": "2 converts text NA; other missing values retained for train-only imputation"}, 
     {"Dimension": "Consistency", "Defect and affected rows": f"{int(date_text.sum())} day-first timestamps; {int(city_issue.sum())} nonstandard city strings; {int(value_text.sum())} currency strings", 
      "Cleaning step": "2 standardises city; 3 parses dates and numeric currency"},
    {"Dimension": "Timeliness", 
     "Defect and affected rows": f"{'none found, 0 rows' if int(outside.sum()) == 0 else f'{int(outside.sum())} rows outside 2026-01-01 through 2026-04-30'}", 
     "Cleaning step": "3 parses timestamps; assertion checks the stated window"},])

# Hypothesis tests use only the imputed training set.
clear = train_imp.loc[train_imp.weather.eq("clear"), "delivery_time_min"].sample(500, random_state=42).to_numpy()
rain = train_imp.loc[train_imp.weather.eq("rain"), "delivery_time_min"].sample(500, random_state=42).to_numpy()
sh_clear, sh_rain = stats.shapiro(clear), stats.shapiro(rain)
normal = sh_clear.pvalue >= 0.05 and sh_rain.pvalue >= 0.05
weather_test = stats.ttest_ind(clear, rain, equal_var=False) if normal else stats.mannwhitneyu(clear, rain, alternative="two-sided")
weather_name = "Welch independent two-sample t-test" if normal else "Mann–Whitney U test"
city_groups = [g.delivery_time_min.to_numpy() for _, g in train_imp.groupby("city", sort=False)]
city_test_name = "One-way ANOVA" if normal else "Kruskal–Wallis test"
city_test = stats.f_oneway(*city_groups) if normal else stats.kruskal(*city_groups)
contingency = pd.crosstab(train_imp.payment_mode, train_imp.cancelled).reindex(columns=[0, 1], fill_value=0)
chi = stats.chi2_contingency(contingency, correction=False)
observed = contingency
expected = pd.DataFrame(chi.expected_freq, index=contingency.index, columns=contingency.columns)
delivery_all = train_imp.delivery_time_min.to_numpy(dtype=float)
n = len(delivery_all)
xbar, s = float(delivery_all.mean()), float(delivery_all.std(ddof=1))
margin = 1.96 * s / np.sqrt(n)
ci = (xbar - margin, xbar + margin)

with AUDIT.open("w", encoding="utf-8") as f:
    f.write("# Part A: data audit and statistical analysis\n\n")
    f.write("All split-dependent estimates below use the training split only. The stratified 80/20 split uses seed 42 and occurs before outlier fences, imputation, exploratory statistics, or hypothesis tests. The test split is used only for applying training-learned fences and fill values.\n\n")
    f.write("## Cleaning and preparation log\n\n† Missing cells counts total missing values across distance_km, prep_time_min, rider_load, and weather.\n\n")
    f.write(md_table(pd.DataFrame(audit_rows)) + "\n\n")
    f.write(f"Cleaned rows: **{len(cleaned):,}**. Split sizes: train **{len(train):,}**, test **{len(test):,}**.\n\n")
    f.write(f"Outlier fences from training order_value_inr: Q1={fences['q1']:.3f}, Q3={fences['q3']:.3f}, IQR={fences['iqr']:.3f}, lower={fences['lower']:.3f}, upper={fences['upper']:.3f}. Flagged rows: train **{fences['train_flags']}**, test **{fences['test_flags']}**; flags are retained and values are neither capped nor removed.\n\n")
    f.write("Training fills applied to both splits: " + ", ".join(f"{k}={v}" for k, v in fills.items()) + ". Imputed files have zero missing cells.\n\n")
    f.write("## Enriched training tables\n\n")
    f.write("Restaurant and customer left joins had no unmatched records.\n\n### Mean delivery time, order count, and cancellation rate by city and weather\n\n")
    f.write(md_table(city_weather) + "\n\n### Percentage of deliveries above 60 minutes by city\n\n" + md_table(city_over60) + "\n\n")
    f.write("## NumPy cross-check\n\n")
    f.write(f"NumPy versus pandas maximum absolute difference: city-weather means **{matrix_diff:.12g}**; city >60 percentages **{pct_diff:.12g}** (required tolerance 1e-6).\n\n")
    f.write("NumPy city-weather mean matrix (rows in city order; columns clear, rain, heavy_rain):\n\n")
    f.write(md_table(pd.DataFrame(numpy_means, index=cities, columns=weathers), index=True) + "\n\n")
    f.write("## Exploratory analysis (training split)\n\n### Skewness before and after log1p transform\n\n" + md_table(skew_table) + "\n\n")
    f.write("### Three strongest numeric correlations with delivery time\n\n" + md_table(top_corr) + "\n\n")
    f.write("### Data quality\n\n" + md_table(quality) + "\n\n")
    f.write("## Hypothesis tests (imputed training split)\n\nSignificance level: **α = 0.05** for every test.\n\n")
    f.write("### 1. Clear versus rain delivery time\n\n")
    f.write(f"H0: clear and rain delivery-time distributions have equal central tendency (equal means under the parametric test).  \nH1: they differ.  \nShapiro–Wilk normality check, random sample of 500 per group (seed 42): clear W={sh_clear.statistic:.6f}, p={sh_clear.pvalue:.6g}; rain W={sh_rain.statistic:.6f}, p={sh_rain.pvalue:.6g}. " + ("Both samples pass the α=0.05 normality checks, so" if normal else "At least one sample fails the α=0.05 normality check, so") + f" {weather_name} is used: statistic={weather_test.statistic:.6f}, p={weather_test.pvalue:.6g}.  \nDecision: " + ("Reject H0; clear and rainy orders show a statistically detectable difference in delivery time." if weather_test.pvalue < .05 else "Fail to reject H0; the sample does not show a statistically detectable clear-versus-rain delivery-time difference.") + "\n\n")
    f.write("### 2. Delivery time across cities\n\n")
    f.write(f"H0: all five city delivery-time means are equal.  \nH1: at least one city differs.  \nMethod: {city_test_name}, chosen because " + ("both sampled weather groups passed" if normal else "at least one sampled weather group failed") + " the normality check in test 1.  \n" + f"Statistic={city_test.statistic:.6f}, p={city_test.pvalue:.6g}.  \nDecision: " + ("Reject H0; city-level delivery performance differs, so city-specific operations merit investigation." if city_test.pvalue < .05 else "Fail to reject H0; this analysis does not establish a city-level delivery-time difference.") + "\n\n")
    f.write("### 3. Payment mode and cancellation independence\n\n")
    f.write("H0: payment_mode and cancelled are independent.  \nH1: they are associated.  \nObserved frequencies:\n\n" + md_table(observed, index=True) + "\n\nExpected frequencies under H0:\n\n" + md_table(expected, index=True) + "\n\n")
    f.write(f"Chi-square statistic={chi.statistic:.6f}, p={chi.pvalue:.6g}, degrees of freedom={chi.dof}.  \nDecision: " + ("Reject H0; payment mode is associated with cancellation in this sample." if chi.pvalue < .05 else "Fail to reject H0; this sample does not show an association between payment mode and cancellation.") + " A significant association does not show that payment mode causes cancellation; other factors or selection effects may explain it.\n\n")
    f.write("### 4. 95% confidence interval for mean delivery time\n\n")
    f.write(f"Using x̄ ± 1.96·s/√n: n={n:,}, x̄={xbar:.6f} minutes, s={s:.6f}, 95% CI **[{ci[0]:.6f}, {ci[1]:.6f}] minutes**. A 95% confidence procedure would capture the true population mean in 95% of repeated samples constructed this way; it does not mean there is a 95% probability that this fixed interval contains the mean.\n\n")
    f.write("For test 1, a Type I error means concluding rain and clear delivery times differ when they do not; a Type II error means missing a real difference.\n")

print(f"Outlier flags: train={fences['train_flags']}, test={fences['test_flags']}; imputed missing cells: train={int(train_imp.isna().sum().sum())}, test={int(test_imp.isna().sum().sum())}")

