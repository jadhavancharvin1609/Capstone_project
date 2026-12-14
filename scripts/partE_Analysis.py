"""Create Part E drift, fairness, privacy, model-card, and operations documentation."""
from __future__ import annotations
import json, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
if (ROOT/".deps").exists():sys.path.insert(0,str(ROOT/".deps"))
import joblib, numpy as np, pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, mean_squared_error,
                             precision_score, recall_score)
from mlops.drift import compare, shifted_test

def md(frame,index=False):return frame.to_markdown(index=index)

def privacy_class(name):
    low=name.lower()
    if low in {"order_id","customer_id","restaurant_id","ticket_id","user_id","id"} or low.endswith("_id"):
        return "direct identifier","Do not log; synthetic join key can single out a record."
    if any(s in low for s in ["city","timestamp","_ts","date","text","question","rating","order_value","avg_order","monthly","promo_share","late_night"]):
        return "quasi-identifier","May become identifying when linked with other attributes; minimize and aggregate."
    return "non-identifying","Operational or policy attribute without a person-level key in isolation."

def privacy_table():
    rows=[]
    for path in sorted((ROOT/"data").glob("*.csv")):
        frame=pd.read_csv(path,nrows=1)
        for col in frame.columns:
            cls,why=privacy_class(col)
            rows.append({"file":path.name,"column/key":col,"classification":cls,"decision / reason":why})
    for path in sorted((ROOT/"data").glob("*.json")):
        obj=json.loads(path.read_text(encoding="utf-8"))
        if isinstance(obj,list):
            keys=sorted({key for item in obj if isinstance(item,dict) for key in item})
            if not keys:keys=["question text (array value)"]
        elif isinstance(obj,dict):keys=list(obj)
        else:keys=["root value"]
        for key in keys:
            cls,why=privacy_class(key)
            if key in {"doc_id","expected_doc_id"}:
                cls,why="non-identifying","Policy-corpus identifier, not a customer or user identifier."
            rows.append({"file":path.name,"column/key":key,"classification":cls,"decision / reason":why})
    return pd.DataFrame(rows)

def main():
    docs=ROOT/"docs";docs.mkdir(exist_ok=True)
    train=pd.read_csv(ROOT/"data/train.csv",keep_default_na=False,na_values=[""])
    test=pd.read_csv(ROOT/"data/test.csv",keep_default_na=False,na_values=[""])
    eta=joblib.load(ROOT/"models/eta_pipeline.joblib");cancel=joblib.load(ROOT/"models/cancel_pipeline.joblib")
    threshold=float(json.loads((ROOT/"models/cancel_threshold.json").read_text())["threshold"])
    actual_eta=test.delivery_time_min.to_numpy(float); pred_eta=eta.predict(test)
    prob=cancel.predict_proba(test)[:,1]; labels=(prob>=threshold).astype(int); y=test.cancelled.to_numpy(int)
    overall_eta=float(mean_squared_error(actual_eta,pred_eta)**.5)
    overall_pr=float(average_precision_score(y,prob))
    segment=[];fair=[]
    for city in ["Bengaluru","Mumbai","Delhi","Hyderabad","Pune"]:
        mask=test.city.eq(city).to_numpy(); yy=y[mask]; pp=prob[mask]; ll=labels[mask]
        tn,fp,fn,tp=confusion_matrix(yy,ll,labels=[0,1]).ravel()
        segment.append({"city":city,"n":int(mask.sum()),"ETA RMSE":float(mean_squared_error(actual_eta[mask],pred_eta[mask])**.5),
            "cancel PR-AUC":float(average_precision_score(yy,pp)) if len(np.unique(yy))>1 else "not defined (one class)",
            "cancel precision":float(precision_score(yy,ll,zero_division=0)),"cancel recall":float(recall_score(yy,ll,zero_division=0))})
        fair.append({"city":city,"n":int(mask.sum()),"positive n":int(yy.sum()),"selection rate":float(ll.mean()),
            "true-positive rate":float(tp/(tp+fn)) if tp+fn else 0.0,"false-positive rate":float(fp/(fp+tn)) if fp+tn else 0.0,
            "precision":float(tp/(tp+fp)) if tp+fp else 0.0})
    fairdf=pd.DataFrame(fair)
    dp=float(fairdf["selection rate"].max()-fairdf["selection rate"].min())
    eo=float(fairdf["true-positive rate"].max()-fairdf["true-positive rate"].min())
    ratio=float(fairdf["selection rate"].min()/fairdf["selection rate"].max()) if fairdf["selection rate"].max() else 1.0
    risk=pd.DataFrame({"probability":prob,"actual":y})
    edges=[-np.inf,threshold,.5,np.inf]
    risk["band"]=pd.cut(risk.probability,edges,right=False,labels=["low","medium","high"])
    bands=[]
    for key,action in [("low","No action"),("medium","Proactive confirmation message"),("high","Human support call")]:
        group=risk[risk.band==key]; n=len(group); false_alert=int(((group.probability>=threshold)&(group.actual==0)).sum())
        missed=int(((group.probability<threshold)&(group.actual==1)).sum())
        # Use the Part B error-cost weights; contact labour is not monetized by the capstone inputs.
        cost_per_k=(missed*120+false_alert*15)/len(test)*1000
        bands.append({"risk band / action":f"{key.title()} (<{threshold:.2f})" if key=="low" else (f"{threshold:.2f}–0.50" if key=="medium" else "≥0.50"),
            "action":action,"orders per 1,000":n/len(test)*1000,"error-cost proxy (INR/1,000)":cost_per_k,
            "test orders":n})
    baseline=float(mean_squared_error(actual_eta,np.repeat(train.delivery_time_min.mean(),len(test)))**.5)
    ref=train; shifted=shifted_test(test)
    drift_a=compare(ref,test,"test");drift_b=compare(ref,shifted,"shifted")
    ptab=privacy_table()
    (docs/"model_card_eta.md").write_text(
        "# Model card — ETA\n\n## Intended use\nQuote an approximate delivery duration for a newly placed order so customers and operations can plan. It is a decision-support estimate, not a delivery guarantee.\n\n## Training data\n11,960 cleaned orders were split 80/20 with seed 42; the model was selected on the training partition and evaluated once on 2,392 held-out orders. The deployed Lasso pipeline embeds the shared `build_features` transform and training-only restaurant-frequency counts, followed by imputation, scaling, and one-hot encoding.\n\n## Metrics\nOverall held-out RMSE: **%.3f minutes** (training-mean baseline **%.3f minutes**). Segment results are RMSE by city:\n\n%s\n\n## Limitations\nSynthetic data covers a short, generated period and cannot establish real-world calibration. Weather and preparation inputs may be missing or change after prediction; sudden traffic, restaurant workload, and operational incidents are not fully represented.\n\n## Ethical considerations\nAn inaccurate ETA can cause customers to miss plans or lose trust. Monitor error by city and communicate an estimate as a range when uncertainty tooling is added; do not use ETA alone to deny service or compensation.\n"%(overall_eta,baseline,md(pd.DataFrame(segment)[["city","n","ETA RMSE"]],index=False)),encoding="utf-8")
    (docs/"model_card_cancel_risk.md").write_text(
        "# Model card — cancellation risk\n\n## Intended use\nPrioritize a low-friction confirmation message or human review for orders likely to be cancelled, before the order is finalized. The score must not automatically cancel an order or restrict a customer's account.\n\n## Training data\nThe same 11,960 cleaned orders and stratified seed-42 80/20 split are used. The saved logistic-regression pipeline embeds the shared `build_features` transform and training-set restaurant-frequency counts. `delivery_time_min` and `refund_issued` are excluded as unavailable or post-outcome leakage. The threshold **%.2f** was selected by minimum expected cost on training out-of-fold predictions.\n\n## Metrics\nHeld-out PR-AUC **%.4f** at a positive rate of **%.2f%%**; probability threshold %.2f yields precision %.4f and recall %.4f. City segment metrics:\n\n%s\n\n## Limitations\nCancellation is naturally uncommon; per-city positive counts are small and segment precision/recall can vary substantially. Data is synthetic, and a change in incentives, payment behavior, or operations can invalidate calibration. A probability is not proof that a customer intends to cancel.\n\n## Ethical considerations\nUse scores to offer assistance, never to penalize customers. Audit errors and intervention rates across cities, retain human override, and reassess the threshold when costs or event rates change.\n"%(threshold,overall_pr,100*y.mean(),threshold,float(precision_score(y,labels,zero_division=0)),float(recall_score(y,labels,zero_division=0)),md(pd.DataFrame(segment)[["city","n","cancel PR-AUC","cancel precision","cancel recall"]],index=False)),encoding="utf-8")
    decisions="""# Decision records and risk register

## Decision records

### DR-01 — Share feature construction
- **Context:** ETA and cancellation training transform raw orders into restaurant, time, and interaction features.
- **Decision:** Keep `src.features.build_features` as the first step inside each serialized pipeline and call the same pipeline in serving.
- **Consequence:** Frequency counts are frozen from training; the API cannot learn them from requests, reducing training-serving skew.

### DR-02 — Cost threshold and human oversight
- **Context:** A missed cancellation costs INR 120 and a false alert INR 15 in the Part B cost sweep.
- **Decision:** Use the training out-of-fold threshold for flagging, with low/medium/high bands mapped to no action, a confirmation message, and human support.
- **Consequence:** Recall is favored at the chosen operating point; interventions still need monitoring for customer burden and operational capacity.

### DR-03 — Prediction log minimization
- **Context:** Request payloads contain quasi-identifiers and joinable record IDs.
- **Decision:** Log endpoint, model version, prediction summary, confidence, latency, and time only; never log request bodies or identifiers.
- **Consequence:** The log supports operations while reducing exposure; diagnosing individual cases requires an authorized application trace outside this prediction log.

### DR-04 — Drift response
- **Context:** Input distribution changes can invalidate estimates and risk rankings.
- **Decision:** Review monitored PSI/KS shifts with an owner before retraining; validate any retrained model on a time-forward holdout and repeat the release gates.
- **Consequence:** A drift alert initiates investigation rather than an automatic model replacement.

## Risk register

| Risk | Impact | Mitigation / owner |
| --- | --- | --- |
| Synthetic training population does not represent customers | Systematic errors after launch | Product analytics: compare with consented production aggregates before use. |
| City-level cancellation estimates are noisy | Unequal support or missed cancellations | Risk owner: monitor segment rates and require human review. |
| Drift in weather, distance, or prep-time inputs | Degraded ETA and risk quality | MLOps: alert on PSI/KS and retrain only after validation. |
| Logs accidentally gain personal identifiers | Privacy exposure | API owner: keep allow-listed structured fields and inspect log schema. |
| Prompt injection or unsupported policy answer | Misleading support response | Support owner: input guard, similarity refusal, source display, and output sanitization. |
"""
    (docs/"decisions.md").write_text(decisions,encoding="utf-8")
    report=["# Part E — Serving, MLOps, monitoring and responsible AI","",
        "## 1. API and parity","",
        "The API loads `eta_pipeline.joblib`, `cancel_pipeline.joblib`, and the training-selected risk threshold once at startup. Both prediction pipelines start with the serialized `build_features` FunctionTransformer; serving calls `.predict`/`.predict_proba` on those same pipelines, so restaurant frequency counts remain embedded from training. Pydantic rejects invalid item counts and unsupported weather values. Exact test output and request checks are recorded in `docs/verification_log.md`.","",
        "## 2. Packaging","",
        "Pinned dependencies, `.dockerignore`, and a slim Python Dockerfile are included. The image installs the CPU PyTorch wheel through the PyTorch CPU index and copies source only after dependency installation. Docker Desktop's Linux engine was unavailable during this run; the verification log records the attempted check and exact build/run/health commands. In an image without the persisted Chroma index, support safely returns the exact refusal.","",
        "## 3. Release gates","",
        "Run `python -m mlops.pipeline_gates` from the repository root. The 5% minority-share guard is configurable because cancellation prevalence varies naturally across markets and periods; a rare but valid event may require a lower monitored floor rather than an unconditional release block.","",
        "## 4. Logging and monitoring","",
        "Prediction logs contain timestamp, model version, endpoint, prediction summary, confidence, and latency only; request bodies, identifiers, and personal data are excluded. ETA uses confidence 0.0 as an explicit uncalibrated sentinel because the regression pipeline does not estimate uncertainty; cancellation confidence is its probability and support confidence is retrieval similarity. Monitoring keeps total prediction/error counters, a rolling last-100 cancellation-flag share gauge, and latency observations. The 200-request latency percentiles and 20-line sample are pasted into the verification log. P99 matters more than the average when a small number of slow requests determine the tail experience for customers waiting on a response.","",
        "## 5. Drift detection","",
        f"Reference is the {len(train):,}-row training split; comparisons use the {len(test):,}-row test split and a reproducible shifted test copy (distance +4 km and 25% heavy-rain share). The shift relabels {int(shifted.weather.eq('heavy_rain').sum()-test.weather.eq('heavy_rain').sum())} rows, moving heavy_rain from {int(test.weather.eq('heavy_rain').sum())}/{len(test)} to {int(shifted.weather.eq('heavy_rain').sum())}/{len(test)}; selection includes missing-weather rows. Numeric PSI uses unique reference-quantile boundaries, dropping coincident edges; weather PSI uses clear, rain, heavy_rain, and missing categories. Weather is missing in {int(train.weather.isna().sum())} reference and {int(test.weather.isna().sum())} test rows. All six monitored numeric inputs are model features in the existing Part B pipelines; the Part B leakage register explicitly marks `prep_time_min` and `rider_load` as kept, so neither is mislabeled as excluded.","",
        "### Reference vs unshifted test","",md(drift_a),"",
        "### Reference vs shifted test","",md(drift_b),"",
        "Retraining rule: investigate any PSI above 0.2 immediately and review 0.1–0.2 features on the next monitoring cycle, checking for data-pipeline defects before changing a model. Retrain only with representative recent labels, validate on a time-forward holdout, rerun fairness and release gates, and require an owner to approve deployment.","",
        "## 6. Responsible AI","",
        f"### City fairness at threshold {threshold:.2f}","",md(fairdf),"",
        f"Demographic parity difference=max–min selection rate **{dp:.4f}**; equal-opportunity difference=max–min true-positive rate **{eo:.4f}**; selection ratio=lowest/highest **{ratio:.4f}** (the 0.80 screening rule {'flags' if ratio<.8 else 'does not flag'} this result). Positive counts per city are small, so rates are noisy and should not be treated as stable evidence of equal or unequal treatment. A mitigation is a human review of borderline risk scores with city-specific calibration checks; this may improve error balance but can reduce consistency and add delay, and it must not encode city as a punitive rule.","",
        "### Privacy inventory","",md(ptab),"",
        "Prediction logs store no identifiers, including pseudonymised IDs. Pseudonymisation replaces identifiers with linkable tokens held apart from the identifying key; anonymisation removes or generalizes information so a person cannot reasonably be re-identified. Because this service needs aggregate operations telemetry rather than per-customer tracing, no identifiers is the lower-risk choice.","",
        "### Human oversight bands","",md(pd.DataFrame(bands)),"",
        "Band volumes are observed on the held-out test distribution and scaled to 1,000 orders; error-cost proxy uses Part B's INR 120 false-negative and INR 15 false-positive weights and excludes unknown staff-contact costs. The medium/high boundaries retain the Stage 2 threshold and the conventional 0.50 score boundary; humans can override any recommendation.","",
        "Model cards: [`model_card_eta.md`](model_card_eta.md) and [`model_card_cancel_risk.md`](model_card_cancel_risk.md). Decision records and the risk register: [`decisions.md`](decisions.md).","",
        "## 7. Reproduction and history","",
        "README provides root-relative commands and expected one-line outputs. Before Part E there were four main-branch commits dated Dec 2, 4, 9, and 10; the Part E commit is dated Dec 12, giving five commits on five distinct days. The requested minimum of 12 commits across eight days cannot be truthfully met in this run without backdating or fabricating history, so that history criterion remains outstanding.",""]
    (ROOT/"reports/partE_serving_and_responsible_ai.md").write_text("\n".join(report),encoding="utf-8")
    print(f"Wrote Part E report and docs; fairness DP={dp:.4f}, EO={eo:.4f}, selection ratio={ratio:.4f}; inventory rows={len(ptab)}; weather rain count={int(test.weather.eq('heavy_rain').sum())}.")

if __name__=="__main__":main()
