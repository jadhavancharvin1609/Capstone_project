# Part E verification log

Commands run from the repository root with the saved Part B pipelines.

## Release-gate runs

```text
PASSING RELEASE GATES (exit 0)
DATA_QUALITY GATE: PASS
  - data quality passed: target binary; minority share 6.54%; 32 transformed features; pipeline imputation resolves missing values
MODEL GATE: PASS
  - model passed: ETA RMSE 4.9193 vs baseline 14.7496; PR-AUC 0.3405 >= 2x rate 0.1313; probabilities finite
OUTPUT GATE: PASS
  - output passed: labels in {0,1}; ETA range 19.162 to 139.501 minutes

DELIBERATELY FAILING RELEASE GATES (exit 1)
DATA_QUALITY GATE: FAIL
  - constant transformed feature(s): num__items
MODEL GATE: PASS
  - model passed: ETA RMSE 4.9193 vs baseline 14.7496; PR-AUC 0.3405 >= 2x rate 0.1313; probabilities finite
OUTPUT GATE: PASS
  - output passed: labels in {0,1}; ETA range 19.162 to 139.501 minutes
```

## FastAPI test-client run

The TestClient context manager entered the app lifespan, which loaded both serving pipelines once and checked that each begins with the serialized `build_features` transformer and embedded `freq_counts`.

```text
GET /: 200
GET /health: 200
GET /info: 200
POST /predict/eta: 200
POST /predict/cancel-risk: 200
POST /support/ask valid: 200
Offline/API parity: 5 ETA values and 5 cancellation probabilities match within 1e-9.
Invalid items=0: HTTP 422 (expected 422).
Prompt injection: HTTP 200, refused=True.
Simulated requests: 200; P50=19.071 ms; P95=40.543 ms; P99=49.732 ms.
Monitoring snapshot: {"cancel_flagged_share_last_100": 0.4, "cancel_risk_observations": 100, "total_errors": 1, "total_predictions": 215}
Last 20 privacy-safe structured log lines:
{"timestamp":"2026-12-14T10:37:18.193381+05:30","model_version":"eta-lasso-2026-12","endpoint":"/predict/eta","prediction":{"eta_minutes":49.78928414729871,"model_version":"eta-lasso-2026-12"},"confidence":0.0,"latency_ms":17.542}
{"timestamp":"2026-12-14T10:37:18.278049+05:30","model_version":"cancel-logistic-2026-12","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.18989253868969108,"flag":true,"threshold":0.1,"model_version":"cancel-logistic-2026-12"},"confidence":0.18989253868969108,"latency_ms":47.859}
{"timestamp":"2026-12-14T10:37:18.335178+05:30","model_version":"eta-lasso-2026-12","endpoint":"/predict/eta","prediction":{"eta_minutes":58.91825707583914,"model_version":"eta-lasso-2026-12"},"confidence":0.0,"latency_ms":43.179}
{"timestamp":"2026-12-14T10:37:18.374642+05:30","model_version":"cancel-logistic-2026-12","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.0067665296951837555,"flag":false,"threshold":0.1,"model_version":"cancel-logistic-2026-12"},"confidence":0.0067665296951837555,"latency_ms":30.226}
{"timestamp":"2026-12-14T10:37:18.412064+05:30","model_version":"eta-lasso-2026-12","endpoint":"/predict/eta","prediction":{"eta_minutes":58.49262479549351,"model_version":"eta-lasso-2026-12"},"confidence":0.0,"latency_ms":28.445}
{"timestamp":"2026-12-14T10:37:18.447065+05:30","model_version":"cancel-logistic-2026-12","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.02025120001236245,"flag":false,"threshold":0.1,"model_version":"cancel-logistic-2026-12"},"confidence":0.02025120001236245,"latency_ms":26.494}
{"timestamp":"2026-12-14T10:37:18.484030+05:30","model_version":"eta-lasso-2026-12","endpoint":"/predict/eta","prediction":{"eta_minutes":57.153011703157205,"model_version":"eta-lasso-2026-12"},"confidence":0.0,"latency_ms":22.17}
{"timestamp":"2026-12-14T10:37:18.513252+05:30","model_version":"cancel-logistic-2026-12","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.011864217380380286,"flag":false,"threshold":0.1,"model_version":"cancel-logistic-2026-12"},"confidence":0.011864217380380286,"latency_ms":22.099}
{"timestamp":"2026-12-14T10:37:18.545742+05:30","model_version":"eta-lasso-2026-12","endpoint":"/predict/eta","prediction":{"eta_minutes":35.18836999510835,"model_version":"eta-lasso-2026-12"},"confidence":0.0,"latency_ms":23.245}
{"timestamp":"2026-12-14T10:37:18.595628+05:30","model_version":"cancel-logistic-2026-12","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.5412529721081345,"flag":true,"threshold":0.1,"model_version":"cancel-logistic-2026-12"},"confidence":0.5412529721081345,"latency_ms":27.596}
{"timestamp":"2026-12-14T10:37:18.618758+05:30","model_version":"eta-lasso-2026-12","endpoint":"/predict/eta","prediction":{"eta_minutes":49.78928414729871,"model_version":"eta-lasso-2026-12"},"confidence":0.0,"latency_ms":17.436}
{"timestamp":"2026-12-14T10:37:18.651247+05:30","model_version":"cancel-logistic-2026-12","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.18989253868969108,"flag":true,"threshold":0.1,"model_version":"cancel-logistic-2026-12"},"confidence":0.18989253868969108,"latency_ms":19.36}
{"timestamp":"2026-12-14T10:37:18.693035+05:30","model_version":"eta-lasso-2026-12","endpoint":"/predict/eta","prediction":{"eta_minutes":58.91825707583914,"model_version":"eta-lasso-2026-12"},"confidence":0.0,"latency_ms":21.761}
{"timestamp":"2026-12-14T10:37:18.717053+05:30","model_version":"cancel-logistic-2026-12","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.0067665296951837555,"flag":false,"threshold":0.1,"model_version":"cancel-logistic-2026-12"},"confidence":0.0067665296951837555,"latency_ms":17.853}
{"timestamp":"2026-12-14T10:37:18.763862+05:30","model_version":"eta-lasso-2026-12","endpoint":"/predict/eta","prediction":{"eta_minutes":58.49262479549351,"model_version":"eta-lasso-2026-12"},"confidence":0.0,"latency_ms":40.956}
{"timestamp":"2026-12-14T10:37:18.799433+05:30","model_version":"cancel-logistic-2026-12","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.02025120001236245,"flag":false,"threshold":0.1,"model_version":"cancel-logistic-2026-12"},"confidence":0.02025120001236245,"latency_ms":24.242}
{"timestamp":"2026-12-14T10:37:18.823090+05:30","model_version":"eta-lasso-2026-12","endpoint":"/predict/eta","prediction":{"eta_minutes":57.153011703157205,"model_version":"eta-lasso-2026-12"},"confidence":0.0,"latency_ms":17.998}
{"timestamp":"2026-12-14T10:37:18.851060+05:30","model_version":"cancel-logistic-2026-12","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.011864217380380286,"flag":false,"threshold":0.1,"model_version":"cancel-logistic-2026-12"},"confidence":0.011864217380380286,"latency_ms":21.728}
{"timestamp":"2026-12-14T10:37:18.874200+05:30","model_version":"eta-lasso-2026-12","endpoint":"/predict/eta","prediction":{"eta_minutes":35.18836999510835,"model_version":"eta-lasso-2026-12"},"confidence":0.0,"latency_ms":17.734}
{"timestamp":"2026-12-14T10:37:18.900030+05:30","model_version":"cancel-logistic-2026-12","endpoint":"/predict/cancel-risk","prediction":{"cancel_probability":0.5412529721081345,"flag":true,"threshold":0.1,"model_version":"cancel-logistic-2026-12"},"confidence":0.5412529721081345,"latency_ms":19.655}
```

ETA confidence is logged as numeric `0.0`, an explicit uncalibrated sentinel because the regression pipeline provides no uncertainty estimate; cancellation confidence is the predicted probability.

## Docker verification alternative

`docker info --format '{{.ServerVersion}}'` could not connect to `npipe:////./pipe/dockerDesktopLinuxEngine`; Docker Desktop's Linux engine was unavailable, so image build/run and container `/health` could not be executed. The Dockerfile and exact commands are ready: `docker build -t order-intelligence:part-e .`, then `docker run --rm -p 8000:8000 order-intelligence:part-e`; with no Chroma folder in the image, support returns the required fail-closed refusal. The local API health endpoint returned HTTP 200 with `{'status':'ok'}`.

