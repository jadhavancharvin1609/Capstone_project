"""Small release gate suite. Any failed gate returns a non-zero process status."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
RAW_FEATURES = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]

def load_frame(path):
    return pd.read_csv(path, keep_default_na=False, na_values=[""])

def gate_data_quality(train, pipe, expected_count, minority_floor=.05):
    reasons=[]
    y=train.cancelled
    if not y.isin([0,1]).all(): reasons.append("cancelled target is not binary")
    share=float(y.mean())
    if min(share,1-share)<minority_floor: reasons.append(f"minority class share {min(share,1-share):.4%} is below configurable {minority_floor:.2%} minimum")
    transformed=pipe.named_steps["features"].transform(train)
    matrix=pipe.named_steps["preprocessor"].transform(transformed)
    values=matrix.toarray() if hasattr(matrix,"toarray") else np.asarray(matrix)
    if not np.isfinite(values.astype(float)).all(): reasons.append("missing or non-finite values remain after pipeline imputation")
    if values.shape[1] != expected_count:
        reasons.append(f"transformed feature count {values.shape[1]} != expected {expected_count}")
    feature_names=pipe.named_steps["preprocessor"].get_feature_names_out()
    constant=np.flatnonzero(np.nanstd(values.astype(float),axis=0)<=1e-12)
    if len(constant): reasons.append("constant transformed feature(s): "+", ".join(map(str,feature_names[constant[:8]])))
    return not reasons, reasons or [f"data quality passed: target binary; minority share {min(share,1-share):.2%}; {expected_count} transformed features; pipeline imputation resolves missing values"]

def run(train_path=ROOT/"data/train.csv", test_path=ROOT/"data/test.csv", minority_floor=.05):
    train,test=load_frame(train_path),load_frame(test_path)
    eta=joblib.load(ROOT/"models/eta_pipeline.joblib"); cancel=joblib.load(ROOT/"models/cancel_pipeline.joblib")
    reasons={}
    eta_count=len(eta.named_steps["preprocessor"].get_feature_names_out())
    cancel_count=len(cancel.named_steps["preprocessor"].get_feature_names_out())
    data_ok,data_why=gate_data_quality(train,cancel,cancel_count,minority_floor)
    if eta_count != cancel_count:
        data_ok=False;data_why.append(f"ETA/cancel expected feature counts differ: {eta_count} vs {cancel_count}")
    reasons["data_quality"]=(data_ok,data_why)
    y_eta=test.delivery_time_min.astype(float).to_numpy(); eta_hat=eta.predict(test)
    baseline=np.repeat(float(train.delivery_time_min.mean()),len(test))
    rmse=float(mean_squared_error(y_eta,eta_hat)**.5); base_rmse=float(mean_squared_error(y_eta,baseline)**.5)
    prob=cancel.predict_proba(test)[:,1]; pr=float(average_precision_score(test.cancelled.astype(int),prob))
    positive_rate=float(test.cancelled.astype(int).mean())
    model_reasons=[]
    if rmse > .70*base_rmse: model_reasons.append(f"ETA RMSE {rmse:.4f} is not 30% below baseline {base_rmse:.4f}")
    if pr < 2*positive_rate: model_reasons.append(f"cancel PR-AUC {pr:.4f} is below twice positive rate {2*positive_rate:.4f}")
    if not np.isfinite(prob).all(): model_reasons.append("cancel probabilities contain NaN or infinity")
    reasons["model"]=(not model_reasons,model_reasons or [f"model passed: ETA RMSE {rmse:.4f} vs baseline {base_rmse:.4f}; PR-AUC {pr:.4f} >= 2x rate {2*positive_rate:.4f}; probabilities finite"])
    threshold=float(json.loads((ROOT/"models/cancel_threshold.json").read_text())["threshold"])
    labels=(prob>=threshold).astype(int)
    output_reasons=[]
    if not set(np.unique(labels)).issubset({0,1}): output_reasons.append("cancel labels outside {0,1}")
    if not np.isfinite(eta_hat).all() or not (eta_hat>0).all(): output_reasons.append("ETA outputs are not all positive and finite")
    reasons["output"]=(not output_reasons,output_reasons or [f"output passed: labels in {{0,1}}; ETA range {eta_hat.min():.3f} to {eta_hat.max():.3f} minutes"])
    for name,(passed,detail) in reasons.items():
        print(f"{name.upper()} GATE: {'PASS' if passed else 'FAIL'}")
        for item in detail: print(f"  - {item}")
    return all(v[0] for v in reasons.values())

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--train-path",default=str(ROOT/"data/train.csv"))
    parser.add_argument("--test-path",default=str(ROOT/"data/test.csv"))
    parser.add_argument("--minority-floor",type=float,default=.05,help="minimum minority-class share (default 0.05; lower only with documented rare-event justification)")
    args=parser.parse_args()
    raise SystemExit(0 if run(args.train_path,args.test_path,args.minority_floor) else 1)
