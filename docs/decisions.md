# Decision records and risk register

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
