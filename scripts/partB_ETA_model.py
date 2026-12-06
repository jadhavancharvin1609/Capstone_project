"""Stage 1: ETA models, validation, error analysis, and saved pipeline."""
from __future__ import annotations

import hashlib, json, sys, warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd

from scipy.stats import loguniform
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from xgboost import XGBRegressor
import joblib

from src.features import (CATEGORICAL_FEATURES, EXCLUDED_COLUMNS, NUMERIC_FEATURES,
                          build_features)
DATA, REPORT, EXP, MODEL_DIR = ROOT / "data", ROOT / "reports" / "partB_eta_model.md", ROOT / "experiments", ROOT / "models"
EXP.mkdir(exist_ok=True); MODEL_DIR.mkdir(exist_ok=True)
train = pd.read_csv(DATA / "train.csv", keep_default_na=False, na_values=[""])
test = pd.read_csv(DATA / "test.csv", keep_default_na=False, na_values=[""])
y = train.delivery_time_min.astype(float)
train_fit, val = train_test_split(train, test_size=0.2, random_state=42)
y_fit, y_val = train_fit.delivery_time_min.astype(float), val.delivery_time_min.astype(float)
freq_counts = train.restaurant_id.value_counts().to_dict()
data_bash = hashlib.sha256((DATA / "train.csv").read_bytes()).hexdigest()
cv = KFold(n_splits=5, shuffle=True, random_state=42)
numeric_pipe = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
categorical_linear = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                               ("ohe", OneHotEncoder(drop="first", handle_unknown="ignore"))])
categorical_tree = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                             ("ohe", OneHotEncoder(handle_unknown="ignore"))])


def make_pipe(estimator, tree = False):
    cat = categorical_tree if tree else categorical_linear
    # Fresh preprocessing instances are essential because CV fits fold-local statistics.
    pre = ColumnTransformer([("num", Pipeline([("impute", SimpleImputer(strategy="median"))] +
                                                ([] if tree else [("scale", StandardScaler())])), NUMERIC_FEATURES),
                              ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                                                ("ohe", OneHotEncoder(**({"handle_unknown": "ignore"} if tree else {"drop": "first", "handle_unknown": "ignore"})))]),CATEGORICAL_FEATURES)],
                              remainder="drop")
    return Pipeline([("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts}, validate=False)),
                     ("preprocessor", pre), ("model", estimator)])


def rmse(actual, pred):
    return float(np.sqrt(mean_squared_error(actual, pred)))

def cv_result(pipe):
    scores = -cross_val_score(pipe, train_fit, y_fit, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=1)
    return float(scores.mean()), float(scores.std(ddof=1))


rows, candidates = [], []

def log_fit(name, params, pipe, cv_mean, cv_std, note=""):
    pipe.fit(train_fit, y_fit)
    val_rmse = rmse(y_val, pipe.predict(val))
    rows.append({"run_id": f"run_{len(rows)+1:03d}", "model": name, "data_version": data_bash,
                 "params_json": json.dumps(params, sort_keys=True), "cv_rmse_mean": cv_mean,
                 "cv_rmse_std": cv_std, "val_rmse": val_rmse, "test_rmse": "", "test_mae": "",
                 "test_r2": "", "notes": note})
    candidates.append({"name": name, "params": params, "pipe": pipe, "cv_mean": cv_mean,
                       "cv_std": cv_std, "val_rmse": val_rmse})
    return val_rmse


# Linear regression and odd-k search.
lin = make_pipe(LinearRegression())
lin_mean, lin_std = cv_result(lin)
log_fit("linear_regression", {}, lin, lin_mean, lin_std)
k_rows = []
for k in range(3, 32, 2):
    est = KNeighborsRegressor(n_neighbors=k, weights="uniform")
    pipe = make_pipe(est)
    mean, std = cv_result(pipe)
    val_score = log_fit("knn", {"n_neighbors": k}, pipe, mean, std)
    k_rows.append({"k": k, "mean_cv_rmse": mean, "std_cv_rmse": std, "val_rmse": val_score})
best_k = min(k_rows, key=lambda r: r["mean_cv_rmse"])["k"]

# Eight-point logarithmic regularisation grids; additionally demonstrates exhaustive grid search.
alphas = np.logspace(-3, 3, 8)
reg_results = {}
for label, cls, extra in [("ridge", Ridge, {}), ("lasso", Lasso, {"max_iter": 10000}),
                          ("elastic_net", ElasticNet, {"max_iter": 10000, "l1_ratio": .5})]:
    grid_rows = []
    for alpha in alphas:
        pipe = make_pipe(cls(alpha=float(alpha), **extra))
        mean, std = cv_result(pipe)
        val_score = log_fit(label, {"alpha": float(alpha), **extra}, pipe, mean, std)
        grid_rows.append({"alpha": alpha, "mean_cv_rmse": mean, "std_cv_rmse": std, "val_rmse": val_score})
    reg_results[label] = grid_rows

# Exhaustive GridSearchCV over the Ridge grid and a 20-draw randomized forest search.
ridge_search = Pipeline([("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts}, validate=False)),
                         ("preprocessor", make_pipe(Ridge()).named_steps["preprocessor"]),
                         ("model", Ridge())])
grid = __import__("sklearn.model_selection", fromlist=["GridSearchCV"]).GridSearchCV(
    ridge_search, {"model__alpha": alphas}, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=1, refit=True)
grid.fit(train_fit, y_fit)
forest_cv = KFold(n_splits=3, shuffle=True, random_state=42)
forest_base = make_pipe(RandomForestRegressor(random_state=42, n_jobs=2, oob_score=True, bootstrap=True), tree=True)
forest_search = RandomizedSearchCV(forest_base,
    {"model__n_estimators": [30, 50, 70], "model__max_depth": [10, 16, None],
    "model__min_samples_leaf": [3, 6, 10], "model__max_features": [0.7, 1.0]},
    n_iter=20, random_state=42, cv=forest_cv, scoring="neg_root_mean_squared_error", n_jobs=1, refit=True)
forest_search.fit(train_fit, y_fit)
forest_cv = -forest_search.cv_results_["mean_test_score"]
forest_std = forest_search.cv_results_["std_test_score"]
forest_rows = []
for i, row in enumerate(forest_search.cv_results_["params"]):
    params = {k.replace("model__", ""): v for k, v in row.items()}
    p = make_pipe(RandomForestRegressor(random_state=42, n_jobs=2, oob_score=True, bootstrap=True, **params), tree=True)
    val_score = log_fit("random_forest", params, p, float(forest_cv[i]), float(forest_std[i]))
    forest_rows.append({**params, "mean_cv_rmse": forest_cv[i], "std_cv_rmse": forest_std[i], "val_rmse": val_score})

# XGBoost early stopping uses the single ETA validation partition only; no CV estimator carries early stopping.
xb = make_pipe(XGBRegressor(n_estimators=1000, learning_rate=0.04, max_depth=5, min_child_weights=5,
                            subsample=0.85, colsample_bytree=0.85, objective="reg:squarederror",
                            eval_metric="rmse", early_stopping_rounds=40, n_jobs=4, random_state=42), tree=True)
xb.named_steps["features"].fit(train_fit)
F_fit, F_val = xb.named_steps["features"].transform(train_fit), xb.named_steps["features"].transform(val)
xb.named_steps["preprocessor"].fit(F_fit, y_fit)
X_fit = xb.named_steps["preprocessor"].transform(F_fit)
X_val = xb.named_steps["preprocessor"].transform(F_val)
xb.named_steps["model"].fit(X_fit, y_fit, eval_set=[(X_val, y_val)], verbose=False)
xgb_best_iter = int(xb.named_steps["model"].best_iteration)
xgb_iter = xgb_best_iter + 1
xgb_fixed = make_pipe(XGBRegressor(n_estimators=xgb_iter, learning_rate=0.04, max_depth=5, min_child_weights=5,
                      subsample=0.85, colsample_btree=0.85, objective="reg:squarederror",
                      eval_metric="rmse", n_jobs=4, random_state=42), tree=True)
xgb_mean, xgb_std = cv_result(xgb_fixed)
log_fit("xgboost", {"n_estimators": xgb_iter, "best_iteration": xgb_best_iter, "learning_rate": 0.04, "max_depth":5}, xgb_fixed, xgb_mean, xgb_std,
        "Fixed estimator count from validation early stopping; CV estimator has no early stopping.")

# Validate the complete one-hot design matrix with an intercept before choosing a linear candidate.
linear_design = lin.named_steps["features"].transform(train_fit)
linear_X = lin.named_steps["preprocessor"].fit_transform(linear_design, y_fit)
linear_dense = linear_X.toarray() if hasattr(linear_X, "toarray") else np.asarray(linear_X)
design_rank = int(np.linalg.matrix_rank(np.column_stack([np.ones(len(linear_dense)), linear_dense])))
expected_rank = linear_dense.shape[1] + 1
assert design_rank == expected_rank, f"linear design rank deficient: {design_rank} vs {expected_rank}"
print(f"Linear design rank with intercept: {design_rank}; X.shape[1] + 1 = {expected_rank}")

# Final model selection uses CV RMSE on the fit partition only, not the validation or test score.
chosen = min(candidates, key=lambda c: c["cv_mean"])
chosen_params = chosen["params"]
if chosen["name"] == "knn":
    final_est = KNeighborsRegressor(n_neighbors=int(chosen_params["n_neighbors"]))
elif chosen["name"] == "linear_regression": final_est = LinearRegression()
elif chosen["name"] == "ridge": final_est = Ridge(alpha=float(chosen_params["alpha"]))
elif chosen["name"] == "lasso": final_est = Lasso(alpha=float(chosen_params["alpha"]), max_iter=10000)
elif chosen["name"] == "elastic_net": final_est = ElasticNet(alpha=float(chosen_params["alpha"]), l1_ratio=0.5, max_iter=10000)
elif chosen["name"] == "random_forest": final_est = RandomForestRegressor(random_state=42, n_jobs=2, oob_score=True, bootstrap=True, **chosen_params)
else: final_est = XGBRegressor(n_estimators=int(chosen_params["n_estimators"]), learning_rate=0.04, max_depth=5, min_child_weight=5, subsample=0.85, 
                               colsample_bytree=0.85, objective="reg:squarederror", n_jobs=4, random_state=42)
final_pipe = make_pipe(final_est, tree=chosen["name"] in ["random_forest", "xgboost"])
final_pipe.fit(train, y)

# Test is touched only now for final chosen model and the explicitly requested reporting baselines.
yp = final_pipe.predict(test); yt = test.delivery_time_min.astype(float).to_numpy()
test_rmse, test_mae, test_r2 = rmse(yt, yp), float(mean_absolute_error(yt, yp)), float(r2_score(yt, yp))
baseline_rmse = rmse(yt, np.repeat(float(y.mean()), len(yt)))
rows.append({"run_id": "FINAL", "model": chosen["name"], "data_version": data_bash,
             "params_json": json.dumps(chosen_params, sort_keys=True), "CV_rmse_mean": chosen["cv_mean"],
             "test_mae": test_mae, "test_r2": test_r2, "notes": "chosen on CV only; test evaluated once after selection."})
pd.DataFrame(rows, columns=["run_id", "model", "data_version", "params_json", "cv_rmse_mean", "cv_rmse_std", "val_rmse",
                            "test_rmse", "test_mae", "test_r2", "notes"]).to_csv(EXP / "experiment_log.csv", index=False)


# Fit and compare the constructed random forest for OOB/validation/test reporting.
best_forest = min(forest_rows, key=lambda r: r["mean_cv_rmse"])
rf_report = make_pipe(RandomForestRegressor(random_state=42, n_jobs=2, oob_score=True, bootstrap=True,
                        **{k: best_forest[k] for k in ["n_estimators", "max_depth", "min_samples_leaf", "max_features"]}), tree=True)
rf_report.fit(train_fit, y_fit)
rf_val_r2 = float(r2_score(y_val, rf_report.predict(val)))
rf_oob = float(rf_report.named_steps["model"].oob_score_)
rf_test_r2 = float(r2_score(yt, rf_report.predict(test)))
rf_names = rf_report.named_steps["preprocessor"].get_feature_names_out()
impurity = pd.Series(rf_report.named_steps["model"].feature_importances_, index=rf_names).sort_values(ascending=False).head(5)
val_features = rf_report.named_steps["features"].transform(val)
val_transformed = rf_report.named_steps["preprocessor"].transform(val_features)
perm = permutation_importance(rf_report.named_steps["model"], val_transformed, y_val, n_repeats=5,
                              random_state=42, scoring="neg_root_mean_squared_error", n_jobs=1)
permutation = pd.Series(perm.importances_mean, index=rf_names).sort_values(ascending=False).head(5)


# Coefficients from a scaled linear regression fir on the 80% training portion.
linear_refit = make_pipe(LinearRegression()).fit(train_fit, y_fit)
coefs = pd.Series(linear_refit.named_steps["model"].coef_, index=linear_refit.named_steps["preprocessor"].get_feature_names_out())
top_coefs = coefs.reindex(coefs.abs().sort_values(ascending=False).head(3).index)
best_lasso = min(reg_results["lasso"], key=lambda r: r["mean_cv_rmse"])
lasso_pipe = make_pipe(Lasso(alpha=float(best_lasso["alpha"]), max_iter=10000)).fit(train_fit, y_fit)
lasso_coefs = pd.Series(lasso_pipe.named_steps["model"].coef_, index=lasso_pipe.named_steps["preprocessor"].get_feature_names_out())
zero_lasso = lasso_coefs[lasso_coefs == 0]

# Residual and segments on the single chosen test evaluation.
res = yt - yp
city_rows = []
for city, idx in test.groupby("city").groups.items():
    pos = test.index.get_indexer(idx)
    city_rows.append({"city": city, "n": len(pos), "rmse": rmse(yt[pos], yp[pos])})
dist = pd.to_numeric(test.distance_km, errors="coerce").to_numpy()
distance_rows = []
for name, mask in [("short (<3 km)", pd.notna(dist) & (dist <= 3)),
                   ("medium (>3 to 7 km)", pd.notna(dist) & (dist > 3) & (dist <= 7)),
                   ("long (>7 km)", pd.notna(dist) & (dist > 7)), ("distance missing", pd.isna(dist))]:
    distance_rows.append({"band": name, "n": int(mask.sum()), "rmse": rmse(yt[mask], yp[mask]),
                          "residual_sd": float(np.std(res[mask], ddof=1))})

def md(df):
    return "| " + " | ".join(map(str, df.columns)) + " |\n| " + " | ".join(["---"]*len(df.columns)) + " |\n" + "\n".join("| " + " | ".join(f"{v:.6f}" if isinstance(v, (float, np.floating)) else str(v) for v in row) + " |" for row in df.itertuples(index=False, name=None))

leak = pd.DataFrame([{"column": k, "Decision and reason": v} for k, v in EXCLUDED_COLUMNS.items()] + [
    {"Column": "prep_time_min", "Decision and reason": "Kept: assume the restaturants's current preparation estimate is available when ETA is first displayed; refresh it if live status changes."},
    {"Column": "rider_load", "Decision and reason": "Kept: assume current assigned rider workload is available to the ETA service at quote time."}])
coef_rows = []
ohe = linear_refit.named_steps["preprocessor"].named_transformers_["cat"].named_steps["ohe"]
cat_baselines = {c: ohe.categories_[i][0] for i,c in enumerate(CATEGORICAL_FEATURES)}
for name, value in top_coefs.items():
    feature = name.split("__", 1)[-1]
    if name.startswith("num__"):
        meaning = f"One standard-deviation increase in {feature} changes ETA by {value:+.3f} minutes"
    else:
        col = next(c for c in CATEGORICAL_FEATURES if feature.startswith(c + "_"))
        category = feature[len(col)+1:]
        meaning = f"{category} verses {cat_baselines[col]} baseline for {col}: {value:+.3f} minutes"
    coef_rows.append({"feature": name, "coefficient_minutes": value, "meaning": meaning})

with REPORT.open("w", encoding="utf-8") as f:
    f.write("# Partt B Stage 1 - Customer ETA\n\n")
    f.write("## Framing\n\nWe predict `delivery_time_min` (minutes), a supervised regression problem. RMSE is the success metric and is interpretable in minutes. The baseline always predicts the Part A training-set mean. The acceptance criterion is at least a 30% reduction in final test RMSE versus this baseline; the baseline's test RMSE is shown as a reporting figure only.\n\n")
    f.write(f"Baseline test RMSE: **{baseline_rmse:.3f} min**. Chosen model: **{chosen['name']}** (selected by 5-fold CV on the 80% ETA fit partition). Final test RMSE={test_rmse:.3f} min, MAE={test_mae:.3f} min, R²={test_r2:.4f}; reduction vs baseline={(1-test_rmse/baseline_rmse)*100:.2f}% — **{'meets' if test_rmse <= .7*baseline_rmse else 'does not meet'}** the 30% criterion.\n\n")
    f.write("## Features and leakage register\n\n`build_features` is the first saved-pipeline step. It adds restaurant metadata, hour/peak/cyclical encodings, a distance-by-rain interaction, distance bands, and restaurant frequency. Frequency counts are `train.restaurant_id.value_counts().to_dict()` and use the full training set; they do not use the target. All imputers, scalers, and one-hot categories are fitted within each training fold or on training data only. Numeric variables are median-imputed; categorical variables are most-frequent-imputed and one-hot encoded. Linear-family encoding uses `drop='first'`; the baseline for each categorical variable is its first sorted category in training. Trees retain the full one-hot encoding.\n\n")
    f.write(md(leak)+"\n\n")
    f.write(f"Linear design rank with intercept: **{design_rank}**, columns plus intercept: **{expected_rank}** (full column rank).\n\n")
    f.write("## Linear, KNN, regularisation\n\n5-fold CV uses shuffled folds with seed 42 on the ETA fit partition (the first 80% of Part A training).\n\n### KNN RMSE by k\n\n"+md(pd.DataFrame(k_rows))+"\n\n")
    f.write("### Linear regression: largest coefficients\n\n"+md(pd.DataFrame(coef_rows))+"\n\n")
    f.write("Continuous coefficients are minutes per one-unit increase after scaling; dummy coefficients are minute differences from the baseline category.\n\n### Regularisation grids\n\n")
    
    for lab, gr in reg_results.items(): f.write(f"#### {lab}\n\n"+md(pd.DataFrame(gr))+"\n\n")
    selected_alphas={lab:min(gr,key=lambda r:r["mean_cv_rmse"])["alpha"] for lab,gr in reg_results.items()}
    
    f.write("Selected strengths by minimum CV RMSE: "+", ".join(f"{lab} alpha={alpha:.6g}" for lab,alpha in selected_alphas.items())+".\n\n")
    f.write(f"Chosen Lasso alpha={best_lasso['alpha']:.6g}; **{len(zero_lasso)}** coefficients are exactly zero. Zeroed features: {', '.join(zero_lasso.index.tolist()) if len(zero_lasso) else 'none'}. A zero dummy means no estimated difference from its baseline category. Lasso's L1 penalty can drive coefficients exactly to zero; Ridge's L2 penalty shrinks coefficients continuously but generally does not set them exactly to zero.\n\n")
    f.write("## Ensembles and feature importance\n\n")
    f.write(f"Random forest OOB R²={rf_oob:.4f}; ETA validation R²={rf_val_r2:.4f}; test R² reporting figure={rf_test_r2:.4f}. Its constrained configuration is {json.dumps({k:best_forest[k] for k in ['n_estimators','max_depth','min_samples_leaf','max_features']})}. XGBoost early stopping best iteration: **{xgb_best_iter}** on the same ETA validation partition.\n\nImpurity importance:\n\n"+md(impurity.rename_axis("feature").reset_index(name="importance"))+"\n\nPermutation importance on ETA validation:\n\n"+md(permutation.rename_axis("feature").reset_index(name="importance_drop_rmse"))+"\n\nThe rankings may disagree because impurity importance favors variables with many possible split points, while permutation importance measures validation-score change and can divide credit across correlated features.\n\n")
    f.write("## Protocol and experiment log\n\nOne 80/20 ETA validation split (random_state=42) is shared by KNN/regularisation logging, forest OOB comparison, permutation importance, and XGBoost early stopping. Ridge uses exhaustive GridSearchCV over the eight-value alpha grid; the random forest uses RandomizedSearchCV for 20 sampled configurations. CV/search runs and their validation RMSE are in `experiments/experiment_log.csv`; test fields are blank except on the single FINAL row. No test score selected a model.\n\n")
    f.write("## Test residuals and segments\n\n")
    f.write(f"Residual (actual − predicted) mean={np.mean(res):.3f} min, standard deviation={np.std(res,ddof=1):.3f} min. A typical estimate is off by about {test_rmse:.1f} minutes (RMSE).\n\n### RMSE by city\n\n"+md(pd.DataFrame(city_rows))+"\n\n### RMSE by distance band\n\n"+md(pd.DataFrame(distance_rows))+"\n\n")
    
    spreads = [r["rmse"] for r in distance_rows[:3]]
    
    f.write(("The distance-band errors widen from short to long trips." if spreads[0] <= spreads[-1] else "The distance-band errors do not widen monotonically; the long-trip RMSE is not higher than the short-trip RMSE in this test split.")+" This pattern should be conveyed with a range or uncertainty cue, especially for the least reliable segment ("+max(distance_rows[:3], key=lambda r:r['rmse'])["band"]+").\n\n")
    f.write("Limitations: the synthetic data may not capture real-world disruptions, and restaurant/customer behavior can shift after training. Some quote-time signals (preparation estimate and rider load) may be stale or unavailable in a production feed, so the displayed ETA should be refreshed as operational status changes.\n\n")
    f.write("## Saved artefact\n\n")

joblib.dump(final_pipe, MODEL_DIR / "ETA_pipeline.joblib", compress=3)
artifact_hash = hashlib.sha256((MODEL_DIR / "ETA_pipeline.joblib").read_bytes()).hexdigest()
artifact_mb = (MODEL_DIR / "ETA_pipeline.joblib").stat().st_size / 1024**2
loaded = joblib.load(MODEL_DIR / "ETA_pipeline.joblib")
assert len(loaded.predict(test.head(5))) == 5

with REPORT.open("a", encoding="utf-8") as f:
    f.write(f"'models/ETA_pipeline.joblib' size={artifact_mb:.2f} MB; SHA-256 '{artifact_hash}'. It loaded successfully five test rows. Never load a model file from an untrusted source.\n")
print(f"ETA chosen{chosen['name']} RMSE={test_rmse:.3f}; baseline={baseline_rmse:.3f}; artifact={artifact_mb:.2f} MB; runs={len(rows)}")
