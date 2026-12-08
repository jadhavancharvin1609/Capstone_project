"""Stage 2: cancellation risk, imbalanced metrics, threshold costs, and SHAP."""
from __future__ import annotations
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from xgboost import XGBClassifier
import shap, joblib

from src.features import CATEGORICAL_FEATURES, EXCLUDED_COLUMNS, NUMERIC_FEATURES, build_features

DATA, REPORTS, MODELS = ROOT / "data", ROOT / "reports", ROOT / "models"
REPORTS.mkdir(exist_ok=True); MODELS.mkdir(exist_ok=True)
train = pd.read_csv(DATA/"train.csv", keep_default_na=False, na_values=[""])
test = pd.read_csv(DATA/"test.csv", keep_default_na=False, na_values=[""])
y = train.cancelled.astype(int).to_numpy(); yt = test.cancelled.astype(int).to_numpy()
freq = train.restaurant_id.value_counts().to_dict(); npos=int(y.sum()); nneg=int((y==0).sum()); pos_weight=nneg/npos
folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
num = Pipeline([("impute", SimpleImputer(strategy="median")),("scale", StandardScaler())])
cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),("ohe", OneHotEncoder(drop="first", handle_unknown="ignore"))])
cat_tree = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),("ohe", OneHotEncoder(handle_unknown="ignore"))])


def prep(tree=False):
    c = cat_tree if tree else cat
    npipe = Pipeline([("impute", SimpleImputer(strategy="median"))] + ([] if tree else [("scale", StandardScaler())]))
    return ColumnTransformer([("num", npipe, NUMERIC_FEATURES),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(**({"handle_unknown": "ignore"} if tree else {"drop": "first", "handle_unknown":"ignore"})))]), CATEGORICAL_FEATURES)], remainder="drop")

def pipeline(est, tree=False):
    return Pipeline([("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq}, validate=False)),
                     ("preprocessor", prep(tree)), ("model", est)])

def pr(ytrue, p): return float(average_precision_score(ytrue, p))

def metrics(ytrue, p, threshold = 0.5):
    pred = (p >= threshold).astype(int); tn, fp, fn, tp = confusion_matrix(ytrue, pred, labels=[0,1]).ravel()
    return {"tn":int(tn), "fp":int(fp), "fn":int(fn), "tp":int(tp),
        "precision": float(precision_score(ytrue, pred, zero_division=0)),
        "recall": float(recall_score(ytrue, pred, zero_division=0)),
        "f1": float(f1_score(ytrue, pred, zero_division=0)),
        "pr_auc": pr(ytrue, p),
        "roc_auc": float(roc_auc_score(ytrue, p))}

def cost(ytrue, pred):
    tn, fp, fn, tp = confusion_matrix(ytrue, pred, labels=[0, 1]).ravel()
    return float((120*fn+15*fp) / len(ytrue)*1000)

def mdt(frame):
    if frame.empty:return "(no rows)"
    lines = ["| " + " | ".join(map(str,frame.columns)) + " |", "| ", " | ".join(["---"]*len(frame.columns)) + " |"]
    for row in frame.itertuples(index = False, name=None):
        lines.append("| " + " | ".join(f"{v:.6f}" if isinstance(v, (float, np.floating)) else str(v) for v in row)+ " |")
    return "\n".join(lines)

# Requested leakage demonstration, isolated from leak-free training.
leak_cols = ["refund_issued", "delivery_time_min"]
leak_pipe = Pipeline([("impute", SimpleImputer(strategy="median")), ("model", LogisticRegression())])
leak_pipe.fit(train[leak_cols], y); leak_auc = float(roc_auc_score(yt, leak_pipe.predict_proba(test[leak_cols])[:,1]))

# Five fold-local pipelines, including SMOTE after preprocessing and inside each fit fold.
models = {
    "Logistic regression (default)": pipeline(LogisticRegression()),
    "Logistic regression (class_weight=balanced)": pipeline(LogisticRegression(class_weight="balanced")),
    "Logistic regression + SMOTE": ImbPipeline([("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq}, validate=False)),
        ("preprocessor", prep(False)), ("smote", SMOTE(random_state=42)), ("model", LogisticRegression())]),
    "Random forest (class_weight=balanced)": pipeline(RandomForestClassifier(n_estimators=150, min_samples_leaf=5,
        class_weight="balanced", random_state=42, n_jobs=2), tree=True),
    "XGBoost (scale_pos_weight)": pipeline(XGBClassifier(n_estimators=220, max_depth=3, learning_rate=0.04,
        min_child_weight=5, subsample=0.85, colsample_bytree=0.85, scale_pos_weight=pos_weight,
        eval_metric="logloss", n_jobs=4, random_state=42), tree=True)}

scorers = {"precision": "precision", "recall": "recall", "f1":"f1", "pr_auc": "average_precision", "roc_auc": "roc_auc"}
cv_rows = []

for name, model in models.items():
    cvres = cross_validate(model, train, y, cv=folds, scoring=scorers, n_jobs=1, return_train_score=False)
    cv_rows.append({"approach": name, "precision_mean": cvres["test_precision"].mean(), "recall_mean":cvres["test_recall"].mean(),
        "f1_mean": cvres["test_f1"].mean(), "pr_auc_mean":cvres["test_pr_auc"].mean(),
        "roc_auc_mean":cvres["test_roc_auc"].mean(), "pr_auc_std":cvres["test_pr_auc"].std(ddof=1)})
cv_table = pd.DataFrame(cv_rows).sort_values("pr_auc_mean", ascending=False).reset_index(drop=True)
best_name = cv_table.iloc[0].approach; best_template = models[best_name]
top_gap = float(cv_table.iloc[0].pr_auc_mean - cv_table.iloc[1].pr_auc_mean)
near_tie = top_gap<float(cv_table.iloc[0].pr_auc_std)

# Default and inverse-frequency weighted logistic models; exact confusion-cell metric checks.
log_default = clone(models["Logistic regression (default)"]).fit(train,y)
log_weighted = clone(models["Logistic regression (class_weight=balanced)"]).fit(train,y)
p_default = log_default.predict_proba(test)[:,1]; p_weighted = log_weighted.predict_proba(test)[:,1]

def check_manual(p):
    met=metrics(yt,p,.5)
    tp = met["tp"]
    fp = met["fp"]
    fn = met["fn"]

    manual_p = tp / (tp+fp) if (tp+fp) > 0 else 0.0
    manual_r = tp / (tp+fn) if (tp+fn) > 0 else 0.0
    manual_f = (
        (2*manual_p*manual_r) / (manual_p + manual_r)
        if (manual_p + manual_r) > 0
        else 0.0
    )
    assert abs(manual_p - met["precision"]) < 1e-12, (f"Precision mismatch: manual={manual_p!r}, met={met["precision"]!r},"
                                                      f"tp={tp}, fp={fp}, fn={fn}")
    assert abs(manual_r - met["recall"]) < 1e-12, (f"Recall mismatch: manual={manual_r!r}, met={met["recall"]!r},"
                                                   f"tp={tp}, fp={fp}, fn={fn}")
    assert abs(manual_f - met["f1"]) < 1e-12, (f"F1 mismatch: manual={manual_f!r}, met={met["f1"]!r},"
                                               f"tp={tp}, fp={fp}, fn={fn}")
    return met

default_metrics = check_manual(p_default); weighted_metrics = check_manual(p_weighted)
print("Confusion-cell precision, recall, and F1 assertions passed for both logistic models.")
log_five = pd.DataFrame({"order_id": test.order_id.head(5), "predicted_class_0.5": (p_default[:5]>=0.5).astype(int),
                         "predicted_probability": p_default[:5]})

# Interpretable tree, no depth limit versus a pruned decision tree.
tree_full = pipeline(DecisionTreeClassifier(criterion="gini", random_state=42), tree=True).fit(train,y)
tree_pruned = pipeline(DecisionTreeClassifier(criterion="gini", max_depth=5, min_samples_leaf=40, random_state=42), tree=True).fit(train,y)

def model_pr_auc(fitted, frame, yy): return pr(yy, fitted.predict_proba(frame)[:,1])
full_train_auc = model_pr_auc(tree_full, train, y); full_test_auc = model_pr_auc(tree_full, test, yt)
pruned_train_auc = model_pr_auc(tree_pruned, train, y); pruned_test_auc = model_pr_auc(tree_pruned, test, yt)
X_root = tree_full.named_steps["preprocessor"].transform(tree_full.named_steps["features"].transform(train))
root_counts = tree_full.named_steps["model"].tree_.value[0,0,:]
root_props=root_counts/root_counts.sum(); gini_manual=float(1-np.square(root_props).sum())
root_library=float(tree_full.named_steps["model"].tree_.impurity[0]); assert abs(gini_manual-root_library)<1e-9

print(f"Root Gini hand={gini_manual:.12f}, library={root_library:.12f}; assertion passed.")

tree_names=tree_pruned.named_steps["preprocessor"].get_feature_names_out()
rules=export_text(tree_pruned.named_steps["model"],feature_names=list(tree_names),max_depth=4,decimals=3)

# Select final leak-free approach by mean OOf PR_AUC, then cost threshold from OOf only.
oof_proba = cross_val_predict(clone(best_template), train, y, cv=folds, method="predict_proba", n_jobs=1)[:,1]
thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)
threshold_costs = [cost(y, (oof_proba >= t).astype(int)) for t in thresholds]
chosen_threshold = float(thresholds[int(np.argmin(threshold_costs))])
final_pipeline = clone(best_template).fit(train, y)
best_prob = final_pipeline.predict_proba(test)[:,1]
chosen_test = metrics(yt, best_prob, chosen_threshold); half_test = metrics(yt, best_prob, 0.5)
chosen_test_cost = cost(yt, (best_prob >= chosen_threshold).astype(int)); half_test_cost = cost(yt, (best_prob >= 0.5).astype(int))

(MODELS/"cancel_threshold.json").write_text(json.dumps({"threshold": chosen_threshold, "cost_fn_inr": 120, "cost_fp_inr": 15,
    "selection": "minimum OOF expected cost over thresholds 0.05 to 0.95, step 0.01",
    "oof_cost_inr_per_1000": min(threshold_costs)}, indent=2), encoding="utf-8")

# Explain a tree candidate with TreeExplainer; use the selected XGBoost when it won, else the XGBoost candidate.
if best_name == "XGBoost (scale_pos_weight)":
    explain_pipe = final_pipeline
else:
    explain_pipe = clone(models["XGBoost (scale_pos_weight)"]).fit(train, y)

explainer_model = explain_pipe.named_steps["model"]
Xtest = explain_pipe.named_steps["preprocessor"].transform(explain_pipe.named_steps["features"].transform(test))
Xtest_dense = Xtest.toarray() if hasattr(Xtest, "toarray") else np.asarray(Xtest)
explainer = shap.TreeExplainer(explainer_model)
sv = explainer.shap_values(Xtest_dense)

if isinstance(sv, list): sv = sv[-1]
sv = np.asarray(sv)
base = explainer.expected_value

if isinstance(base, (list, np.ndarray)): base = float(np.asarray(base).reshape(-1)[-1])
else: base = float(base)
feature_names = explain_pipe.named_steps["preprocessor"].get_feature_names_out()
global_shap = pd.DataFrame({"feature": feature_names,
                            "mean_abs_shap": np.abs(sv).mean(axis=0)}).sort_values("mean_abs_shap", ascending=False).head(5)
explain_probs = explain_pipe.predict_proba(test)[:,1]
target_indices = [int(np.argmax(explain_probs)), 
                  int(np.argsort(explain_probs)[len(explain_probs)//2]), 
                  int(np.argmin(explain_probs))]
examples = []
for label, ix in zip(["highest risk", "near-median risk", "lowest risk"], target_indices):
    margin = float(explainer_model.predict(Xtest[ix:ix+1], output_margin = True)[0])
    assert abs(base + float(sv[ix].sum()) - margin) < 1e-4
    topix = np.argsort(np.abs(sv[ix]))[-3:][::-1]
    contributions = [{"feature": str(feature_names[j]), "contribution_log_odds": float(sv[ix,j])} for j in topix]
    examples.append({"case": label, "order_id": int(test.order_id.iloc[ix]),
                     "probability": float(explain_probs[ix]),
                     "base_value": base, "raw_margin": margin, "top_contributions": contributions,
                     "plain_language": f"This {test.city.iloc[ix]} order has estimated cancellation risk {explain_probs[ix]:.1%}; operations can prioritize a confirmation call."})

joblib.dump(final_pipeline, MODELS/"cancel_pipeline.joblib", compress=3)
artifact_mb = (MODELS/"cancel_pipeline.joblib").stat().st_size/1024**2

leak_register = pd.DataFrame([{"column": k, "availability and decision": v} for k,v in EXCLUDED_COLUMNS.items()
                              if k not in {"refund_issued","delivery_time_min"}] + [
    {"column": "prep_time_min", "availability and decision": "Kept: use current restaurant preparation estimate at order time; refresh if not live."},
    {"column": "rider_load", "availability and decision": "Kept: assume current rider workload is available when the order is scored."},
    {"column": "refund_issued", "availability and decision": "Excluded: post-outcome event, unavailable at order time (leakage demonstration only)."},
    {"column": "delivery_time_min", "availability and decision": "Excluded: target only known after fulfillment; leakage demonstration only."}])
dummy_acc = float((yt==0).mean()); no_skill = float(y.mean())

with (REPORTS/"partB_Cancel_Risk.md").open("w", encoding="utf-8") as f:
    f.write("# Part B Stage 2 — Cancellation risk\n\n## Framing and imbalance\n\nPositive class: `cancelled=1`. Accuracy and ROC-AUC can hide poor performance on a rare positive class because a model can rank well while flagging few cancellations, and the large negative class dominates accuracy. Precision-recall AUC directly tracks the precision/recall trade-off on cancellations, so it is the headline comparison here.\n\n")
    f.write(f"Train: {nneg:,} completed, {npos:,} cancelled ({npos/len(y):.3%} positive). Test: {int((yt==0).sum()):,} completed, {int(yt.sum()):,} cancelled ({yt.mean():.3%}). Never-cancelled dummy test accuracy: **{dummy_acc:.4f}**. No-skill PR-AUC (positive rate): **{no_skill:.4f}**.\n\n")
    f.write("## Leakage audit\n\n")
    f.write(f"A deliberately leaky logistic regression using `refund_issued` and `delivery_time_min` achieved test ROC-AUC **{leak_auc:.4f}**. Both outcomes are unavailable when an order is placed, so all subsequent cancellation models exclude them.\n\n"+mdt(leak_register)+"\n\n")
    f.write("## Logistic regression at threshold 0.5\n\nDefault logistic confusion matrix (rows actual 0/1, columns predicted 0/1):\n\n"+mdt(pd.DataFrame([[default_metrics['tn'],default_metrics['fp']],[default_metrics['fn'],default_metrics['tp']]],index=['actual 0','actual 1'],columns=['predicted 0','predicted 1']).rename_axis(''))+"\n\n")
    f.write(f"Precision={default_metrics['precision']:.6f}, recall={default_metrics['recall']:.6f}, F1={default_metrics['f1']:.6f}. Hand-calculated from TP/FP/FN assertions passed.\n\nInverse-frequency class-weighted logistic confusion matrix:\n\n"+mdt(pd.DataFrame([[weighted_metrics['tn'],weighted_metrics['fp']],[weighted_metrics['fn'],weighted_metrics['tp']]],index=['actual 0','actual 1'],columns=['predicted 0','predicted 1']).rename_axis(''))+"\n\n")
    f.write(f"Precision={weighted_metrics['precision']:.6f}, recall={weighted_metrics['recall']:.6f}, F1={weighted_metrics['f1']:.6f}; hand calculation assertions passed.\n\nFive default-logistic predictions show that a probability is a score, while a class is the result of applying 0.5:\n\n"+mdt(log_five)+"\n\n")
    f.write("## Stratified 5-fold comparison\n\nAll five approaches use the same shuffled StratifiedKFold (seed 42). The SMOTE pipeline applies oversampling after fold-local feature building and preprocessing, so only training-fold observations are resampled; validation folds and test rows are untouched.\n\n"+mdt(cv_table)+"\n\n")
    f.write(f"Selected by mean CV PR-AUC: **{best_name}**. Top-two means differ by {top_gap:.5f}; the top model's fold standard deviation is {cv_table.iloc[0].pr_auc_std:.5f}. "+("This is within one fold standard deviation, so the leaders are a near-tie; the stated mean PR-AUC rule selects the top row." if near_tie else "The top mean is more than one top-model fold standard deviation above the second approach.")+"\n\n")
    f.write("## Decision tree and pruning\n\n")
    f.write(f"Unpruned tree PR-AUC: train={full_train_auc:.6f}, test={full_test_auc:.6f}; pruned tree (`max_depth=5`, `min_samples_leaf=40`) PR-AUC: train={pruned_train_auc:.6f}, test={pruned_test_auc:.6f}. Train-test gap changed from {full_train_auc-full_test_auc:.6f} to {pruned_train_auc-pruned_test_auc:.6f}. Root Gini hand calculation={gini_manual:.12f}, library={root_library:.12f}; assertion passed.\n\nPruned rules (depth at most 4):\n\n```text\n"+rules+"\n```\n\n")
    f.write("## Threshold by business cost\n\n")
    f.write(f"Out-of-fold probabilities from the selected approach chose threshold **{chosen_threshold:.2f}** (cost on OOF: INR {min(threshold_costs):.2f}/1,000 orders). Test at selected threshold: cost=INR {chosen_test_cost:.2f}/1,000, precision={chosen_test['precision']:.4f}, recall={chosen_test['recall']:.4f}, confusion TN/FP/FN/TP={chosen_test['tn']}/{chosen_test['fp']}/{chosen_test['fn']}/{chosen_test['tp']}. At 0.50: cost=INR {half_test_cost:.2f}/1,000, precision={half_test['precision']:.4f}, recall={half_test['recall']:.4f}, confusion TN/FP/FN/TP={half_test['tn']}/{half_test['fp']}/{half_test['fn']}/{half_test['tp']}. Threshold selection used training OOF predictions only.\n\n")
    f.write("## Tree explanation with SHAP\n\n")
    f.write(("The selected model is XGBoost;" if best_name=="XGBoost (scale_pos_weight)" else "Since the selected model is not tree-based, an XGBoost tree model is fitted for interpretation only;")+" SHAP values are checked against raw log-odds margins.\n\n"+mdt(global_shap)+"\n\n")
    
    for item in examples:
        f.write(f"**{item['case']}** (order {item['order_id']}): base={item['base_value']:.6f}, raw margin={item['raw_margin']:.6f}, probability={item['probability']:.4f}; contributions: "+", ".join(f"{c['feature']} {c['contribution_log_odds']:+.6f}" for c in item['top_contributions'])+f". {item['plain_language']}\n\n")
    f.write(f"## Saved artefacts\n\n`models/cancel_pipeline.joblib` size={artifact_mb:.2f} MB (limit 25 MB); `models/cancel_threshold.json` stores the training-OOF selected threshold. Never load model files from untrusted sources.\n")
print(f"Stage 2 best={best_name}; PR-AUC={cv_table.iloc[0].pr_auc_mean:.4f}; threshold={chosen_threshold:.2f}; SHAP assertions passed")