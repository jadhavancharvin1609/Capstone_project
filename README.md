# Zomato style order intelligence capstone
### Part A

Part A creates the synthetic inputs, cleans and audits the order data, makes a fixed stratified split, and records training-only descriptive and inferential analysis. Run from the repository root:

```powershell
python data/generate_data.py
python scripts/partA_clean_and_audit.py
```

The generator is deterministic (seed 2026). The analysis script uses an 80/20 split stratified on `cancelled` with seed 42. All learned outlier fences, fill values, exploratory statistics, and hypothesis tests use the training split only. The missing-value CSVs are retained for Part B cross-validation; the separate imputed files support the Part A joins and tests.

## `orders.csv` data dictionary

| Column | Meaning |
| --- | --- |
| `order_id` | Unique synthetic order identifier. |
| `customer_id` | Customer key; joins to `customers.csv`. |
| `restaurant_id` | Restaurant key; joins to `restaurants.csv`. |
| `order_ts` | Order timestamp, deliberately stored in year-first or day-first text format. |
| `city` | Customer city associated with the order; contains deliberate case, whitespace, and spelling variation. |
| `items` | Number of items in the order; includes impossible zero values and extreme baskets. |
| `order_value_inr` | Order value in INR; includes currency-formatted text and intentional extreme values. |
| `distance_km` | Delivery distance in kilometres; includes missing and negative values. |
| `prep_time_min` | Restaurant preparation time in minutes; includes missing values. |
| `rider_load` | Rider's current order load; includes missing values. |
| `weather` | Weather category (`clear`, `rain`, `heavy_rain`); includes missing values encoded as text `NA`. |
| `payment_mode` | Payment method (`upi`, `card`, `cod`, or `wallet`). |
| `promo_used` | Whether a promotion was used (0/1). |
| `delivery_time_min` | Delivery duration in minutes. |
| `cancelled` | Whether the order was cancelled (0/1); split stratification label. |
| `refund_issued` | Whether a refund was issued; deliberately leaky and not used in the correlation shortlist. |

## Other files

- `data/generate_data.py` — deterministic synthetic data generator; writes all raw input files below.
- `data/restaurants.csv` — 240 restaurant records with cuisine, rating, average preparation time, and price tier.
- `data/customers.csv` — 1,800 customer records with city, order activity, value, promotion, and late-night features.
- `data/anomaly_truth.csv` — order identifiers of the injected extreme-basket orders.
- `data/interactions.csv` — sparse user/restaurant rating interactions (`user_id`, `restaurant_id`, `rating`).
- `data/tickets.csv` — 600 support tickets with ticket ID, text, and category.
- `data/help_center.json` — help-centre policy documents with document IDs and text.
- `data/golden_set.json` — retrieval questions and expected help-centre document IDs.
- `data/train.csv` and `data/test.csv` — cleaned, stratified splits with missing values retained and `is_value_outlier` flags added.
- `data/train_imputed.csv` and `data/test_imputed.csv` — same splits after applying training-only numeric medians and weather mode.
- `src/cleaning.py` — reusable cleaning, outlier flagging, and train/test imputation functions.
- `scripts/partA_clean_and_audit.py` — Part A end-to-end pipeline and assertions.
- `reports/partA_data_audit.md` — cleaning audit, joins, NumPy cross-checks, exploratory analysis, and hypothesis tests.

## Dependencies

Python 3.10 or newer, NumPy, pandas, SciPy, and scikit-learn.


### Part B models

Install the requirements, generate the deterministic source files, and run the stages in order from the repository root:

```powershell
python -m pip install -r requirements.txt
python data/generate_data.py
python scripts/partA_clean_and_audit.py
python scripts/partB_eta_model.py
python scripts/partB_cancel_risk.py
python scripts/partB_neural_challenger.py
```

- `reports/partB_eta_model.md` and `experiments/experiment_log.csv` — the ETA model protocol, model comparisons, held-out error analysis, and run history.
- `reports/partB_cancel_risk.md` — cancellation validation, cost threshold, tree analysis, and SHAP explanations.
- `reports/partB_neural_challenger.md` — the neural network training history and comparison at the Stage 2 threshold.
- `models/eta_pipeline.joblib`, `models/cancel_pipeline.joblib`, `models/cancel_threshold.json`, and `models/cancel_mlp.pt` — saved serving pipelines, threshold, and neural checkpoint.

### Part C analysis

After the Part A data files have been generated and cleaned, run:

```powershell
python scripts/partC_customer_intelligence.py
```

- `reports/partC_customer_intelligence.md` — customer segments and PCA, anomaly detection and sensitivity, plus item-based rating validation and recommendations.

### Part D support assistant

Install the requirements, then rebuild the local index and generate the report:

```powershell
python scripts/partD_build_index.py
python scripts/partD_evaluate.py
```

The scripts run local embedding and cross-encoder inference. Ticket triage, answer generation, injection detection, and judging use deterministic stubs when a local instruction model is unavailable. The persisted Chroma folder and downloaded model cache are ignored by Git and can be rebuilt or downloaded again.

- `reports/partD_support_assistant.md` — prompt triage, retrieval metrics, threshold selection, guardrail tests, and judge evaluation.
- `app/` and `guardrails/` — importable support assistant, retrieval, input-security, and output privacy components.
- `prompts/` — triage, grounded-answer, and judge templates; the few-shot triage prompt is generated from the text-disjoint evaluation setup.

### Part E serving and responsible AI

`app/main.py` serves the saved Part B ETA and cancellation pipelines and the Part D policy assistant. The two model pipelines load once at startup and each starts with the serialized `src.features.build_features` transform, including restaurant counts learned from the training set. `mlops/` contains the release gates, monitoring state, and KS/PSI drift comparisons; `docs/` contains the verification log, model cards, and decision records. Prediction JSONL logs are written to `logs/predictions.jsonl` and ignored by Git.

### Reproduce from a clean checkout

Run these in order from the repository root in PowerShell. The expected summary lines are shown after each analysis command; scripts may also print their intermediate tables and checks.

```powershell
$env:PYTHONPATH = "."
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
python data/generate_data.py
python scripts/partA_clean_and_audit.py
python scripts/partB_eta_model.py
python scripts/partB_cancel_risk.py
python scripts/partB_neural_challenger.py
python scripts/partC_customer_intelligence.py
python scripts/partD_build_index.py
python scripts/partD_evaluate.py
python -m mlops.pipeline_gates
python scripts/partE_analysis.py
python -m tests.partE_verification
```

| Command | Key one-line result |
| --- | --- |
| `python data/generate_data.py` | `orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400` |
| `python scripts/partA_clean_and_audit.py` | `Cleaned row count: 11,960` |
| `python scripts/partB_eta_model.py` | `ETA chosen=lasso RMSE=4.919; baseline=14.750; artifact=0.00 MB; runs=62` |
| `python scripts/partB_cancel_risk.py` | `Stage 2 best=Logistic regression (default); PR-AUC=0.2622; threshold=0.10; SHAP assertions passed` |
| `python scripts/partB_neural_challenger.py` | `MLP params=4417; best epoch=6; threshold=0.10; validation reload assertion passed` |
| `python scripts/partC_customer_intelligence.py` | `Chosen K=3; anomaly methods evaluated; global RMSE=1.1751; item-based RMSE=1.0055` |
| `python scripts/partD_build_index.py` | `Indexed 18 help-centre docs; embedding dimension=384; all vectors have unit norm.` |
| `python scripts/partD_evaluate.py` | `Triage accuracy zero/few=1.000/1.000; best retriever=hybrid_crossencoder; threshold=0.25; report written.` |
| `python -m mlops.pipeline_gates` | `DATA_QUALITY GATE: PASS`, `MODEL GATE: PASS`, and `OUTPUT GATE: PASS` |
| `python scripts/partE_analysis.py` | `Wrote Part E report and docs; fairness DP=0.0663, EO=0.1697, selection ratio=0.6917; inventory rows=108; weather rain count=184.` |
| `python -m tests.partE_verification` | API parity passes for five rows; HTTP 422 and injection refusal pass; the command prints P50/P95/P99 for 200 requests and writes the complete output to [`docs/verification_log.md`](docs/verification_log.md). |

The final verification command uses FastAPI's lifespan-enabled TestClient and captures one passing plus one deliberately failing gate run. It also checks every log entry for request-body leakage and copies 20 sample lines into the verification log.

### Free local path and running the API

Sentence embeddings use `sentence-transformers/all-MiniLM-L6-v2`; reranking uses `cross-encoder/ms-marco-MiniLM-L-6-v2`, both running locally. No local instruction-tuned assistant model was available, so ticket triage, policy answer generation, security level 2, and judging use deterministic documented stubs. The Dockerfile uses the CPU-only PyTorch wheel index; Docker was not available in the local runtime because its Linux engine was stopped. The service can be run directly after the preceding setup:

```powershell
$env:PYTHONPATH = "."
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

In another terminal, check `http://127.0.0.1:8000/health` for `{"status":"ok"}` (or open `http://127.0.0.1:8000/docs` for interactive Swagger UI). For a container, ensure the Part D Chroma collection is build and persisted at `data/chroma_db` before building so it packaged into the image, then run `docker build -t order-intelligence:part-e .` and `docker run --rm -p 8000:8000 order-intelligence:part-e`. If `data/chroma_db` is missing at startup, `/support/ask` fails closed with the exact refusal.

 
 The current commit history records work on Dec 2, 4, 9, 10, and 12, 16 2026. The requested eight distinct commit dates are not claimed because adding backdated commits would misrepresent when the work occurred.
