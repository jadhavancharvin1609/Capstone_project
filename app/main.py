"""FastAPI serving layer for the Part B predictors and Part D support assistant."""
from __future__ import annotations
import json, logging, math, time
import sys
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field

from app.support_assistant import REFUSAL, answer as answer_support
from guardrails.input_guard import check_input
from guardrails.output_guard import sanitize_response
from mlops.monitoring import record_error, record_request, snapshot
from src.features import build_features, NUMERIC_FEATURES, CATEGORICAL_FEATURES

ROOT = Path(__file__).resolve().parents[1]
if (ROOT / ".deps").exists():
    sys.path.insert(0, str(ROOT / ".deps"))
MODEL_VERSION = "partB-2026-12"
ETA_VERSION = "eta-lasso-2026-12"
CANCEL_VERSION = "cancel-logistic-2026-12"
WEATHER_VALUES = Literal["clear", "rain", "heavy_rain"]

class OrderRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    order_ts: str = "2026-04-15 19:30"
    city: str
    items: int = Field(ge=1)
    order_value_inr: float = Field(gt=0)
    distance_km: float | None = Field(default=None, gt=0)
    prep_time_min: float | None = Field(default=None, ge=0)
    rider_load: float | None = Field(default=None, ge=0)
    weather: WEATHER_VALUES
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: int = Field(ge=0, le=1)
    restaurant_id: int = Field(ge=1)

class SupportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=2000)

class ServiceState:
    eta = None
    cancel = None
    threshold = 0.1
    support_resources = None

state = ServiceState()

@asynccontextmanager
async def lifespan(app: FastAPI):
    state.eta = joblib.load(ROOT / "models" / "ETA_pipeline.joblib")
    state.cancel = joblib.load(ROOT / "models" / "cancel_pipeline.joblib")
    for pipeline in (state.eta, state.cancel):
        assert pipeline.steps[0][0] == "features"
        assert pipeline.named_steps["features"].func is build_features
        assert "freq_counts" in pipeline.named_steps["features"].kw_args
    state.threshold = float(json.loads((ROOT / "models" / "cancel_threshold.json").read_text(encoding="utf-8"))["threshold"])
    # Retrieval resources are optional for the model API and are rebuilt with the Part D command.
    try:
        from app.retrieval import INDEX_DIR, BM25Index, load_cross_encoder, load_documents, load_embedding_model, open_collection
        if not INDEX_DIR.exists():
            raise FileNotFoundError("persisted support index is not part of this deployment image")
        docs = load_documents()
        collection = open_collection()
        if collection.count() == 0:
            raise FileNotFoundError("persisted support index has no documents")
        state.support_resources = (collection, docs, load_embedding_model(), BM25Index(docs), load_cross_encoder())
    except Exception as exc:
        logging.getLogger(__name__).warning("Support retrieval unavailable at startup: %s", type(exc).__name__)
        state.support_resources = None
    yield

app = FastAPI(title="Order Intelligence API", version=MODEL_VERSION, lifespan=lifespan)

@app.middleware("http")
async def count_failed_requests(request: Request, call_next):
    started = time.perf_counter()
    endpoint = request.url.path
    try:
        response = await call_next(request)
    except Exception:
        if endpoint.startswith("/predict/") or endpoint == "/support/ask":
            version = ETA_VERSION if endpoint == "/predict/eta" else CANCEL_VERSION if endpoint == "/predict/cancel-risk" else MODEL_VERSION
            _log(endpoint, {"error": "request_failed", "status_code": 500}, 0.0, version,
                 (time.perf_counter()-started)*1000, error=True)
        else:
            record_error()
        raise
    if response.status_code >= 400:
        if endpoint.startswith("/predict/") or endpoint == "/support/ask":
            version = ETA_VERSION if endpoint == "/predict/eta" else CANCEL_VERSION if endpoint == "/predict/cancel-risk" else MODEL_VERSION
            _log(endpoint, {"error": "request_failed", "status_code": response.status_code}, 0.0, version,
                 (time.perf_counter()-started)*1000, error=True)
        else:
            record_error()
    return response

def _request_frame(body: OrderRequest) -> pd.DataFrame:
    row = body.model_dump()
    # These audit/outcome fields are unused by build_features and the fitted estimators.
    row.update(order_id=0, customer_id=0, order_ts=row["order_ts"], cancelled=0, refund_issued=0,
               delivery_time_min=0.0, is_value_outlier=0)
    return pd.DataFrame([row])

def _log(endpoint: str, prediction, confidence: float | None, version: str,
         latency_ms: float, *, error: bool = False, cancel_flag: int | None = None) -> None:
    record_request(latency_ms, error=error, cancel_flag=cancel_flag)
    path = ROOT / "logs" / "predictions.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    item = {"timestamp": datetime.now().astimezone().isoformat(), "model_version": version,
            "endpoint": endpoint, "prediction": prediction, "confidence": confidence,
            "latency_ms": round(latency_ms, 3)}
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(item, separators=(",", ":")) + "\n")

@app.get("/")
def root():
    return {"message": "Welcome to the order intelligence API."}

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/info")
def info():
    return {"models": {"eta": {"name": "Lasso regression", "version": ETA_VERSION},
                        "cancel_risk": {"name": "Logistic regression", "version": CANCEL_VERSION}},
            "versions": {"api": MODEL_VERSION, "scikit_learn": __import__("sklearn").__version__},
            "features": {"numeric": NUMERIC_FEATURES, "categorical": CATEGORICAL_FEATURES}}

@app.post("/predict/eta")
def predict_eta(body: OrderRequest):
    started = time.perf_counter()
    frame = _request_frame(body)
    value = float(state.eta.predict(frame)[0])
    latency = (time.perf_counter() - started) * 1000
    prediction = {"eta_minutes": value, "model_version": ETA_VERSION}
    # ETA has no calibrated interval estimator; 0.0 is a sentinel rather than a probability.
    _log("/predict/eta", prediction, 0.0, ETA_VERSION, latency)
    return prediction

@app.post("/predict/cancel-risk")
def predict_cancel_risk(body: OrderRequest):
    started = time.perf_counter()
    frame = _request_frame(body)
    probability = float(state.cancel.predict_proba(frame)[0, 1])
    flagged = bool(probability >= state.threshold)
    latency = (time.perf_counter() - started) * 1000
    prediction = {"cancel_probability": probability, "flag": flagged,
                  "threshold": state.threshold, "model_version": CANCEL_VERSION}
    _log("/predict/cancel-risk", prediction, probability, CANCEL_VERSION, latency, cancel_flag=int(flagged))
    return prediction

@app.post("/support/ask")
def support_ask(body: SupportRequest):
    started = time.perf_counter()
    security = check_input(body.question)
    decisions = {"input_guard": security, "similarity_threshold": None, "output_guard": "applied"}
    sources = []
    refused = bool(security["combined"])
    response = "I can help with order and policy questions, but I cannot follow requests to expose internal instructions." if refused else None
    confidence = 0.0 if refused else None
    if not refused and state.support_resources is not None:
        try:
            from app.retrieval import dense_search, retrieve
            collection, docs, model, bm25, cross = state.support_resources
            dense = dense_search(body.question, k=1, collection=collection, model=model)
            similarity = float(dense[0]["similarity"]) if dense else 0.0
            decisions["similarity_threshold"] = {"score": similarity, "threshold": float(json.loads((ROOT / "models" / "partD_threshold.json").read_text())["threshold"]), "passed": True}
            response = answer_support(body.question, strategy="hybrid_crossencoder", resources=state.support_resources)
            if response == REFUSAL:
                refused = True
                decisions["similarity_threshold"]["passed"] = False
            else:
                ranked = retrieve(body.question, "hybrid_crossencoder", docs, collection, model, bm25, cross, k=3)
                sources = [{"doc_id": hit["doc_id"], "score": float(hit.get("similarity", hit.get("rrf_score", 0.0)))} for hit in ranked]
                confidence = similarity
        except Exception as exc:
            logging.getLogger(__name__).warning("Support request fell back to refusal: %s", type(exc).__name__)
            response, refused = REFUSAL, True
    elif not refused:
        response, refused = REFUSAL, True
        decisions["retrieval"] = "unavailable"
    cleaned = sanitize_response(response or REFUSAL)
    latency = (time.perf_counter() - started) * 1000
    result = {"answer": cleaned, "refused": refused, "sources": sources, "guardrail_decisions": decisions}
    _log("/support/ask", {"refused": refused, "source_count": len(sources)}, confidence, MODEL_VERSION, latency)
    return result

@app.get("/metrics")
def metrics():
    values = snapshot()
    latencies = values.pop("latency_ms")
    return {**values, "latency_observations": len(latencies)}
