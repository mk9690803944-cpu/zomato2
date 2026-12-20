## Part E – API Verification

- GET /: Passed
- GET /health: Passed
- GET /info: Passed
- POST /predict/eta: Passed
- POST /predict/cancel-risk: Passed
- POST /support/ask: Passed
- Invalid items=0: Correctly returned HTTP 422
- Invalid weather: Correctly returned HTTP 422
- Prompt injection: Correctly refused
- Offline vs API parity: Verified on 5 complete test rows
- ETA and cancellation probability differences: Within 1e-9

Test command:
`python -m tests.api_checks`

Result:
`All API checks passed, including five-row offline parity.`



## Docker Verification

- Docker image: `zomato2-api`
- Base image: `python:3.13-slim`
- Architecture: ARM64
- Docker build: Successful
- Container startup: Successful
- Environment variables: Loaded securely using `--env-file .env`
- Health endpoint: `GET /health`
- Result: `{"status":"ok"}`
- Swagger documentation: Opened successfully at `/docs`
- API endpoints: All six endpoints visible.



## Release Gate Verification

- Data-quality gate: PASS
- Expected transformed feature count: 32
- Binary cancellation target: PASS
- No constant features: PASS
- Minimum minority-class share (5%): PASS
- Model gate: PASS
- ETA RMSE: 5.5805 minutes
- Baseline RMSE: 14.7496 minutes
- Cancellation PR-AUC requirement: PASS
- No NaN probabilities: PASS
- Output gate: PASS
- All ETA predictions positive: PASS
- Cancellation labels restricted to 0/1: PASS
- Deliberate failure test: FAIL as expected (constant city feature)
- Release correctly blocked: YES
- Original training data restored: YES
- Final release gate run: ALL PASSED

The 5% minority-class threshold is configurable because naturally rare events may have lower prevalence. It should be adjusted to the business context while maintaining sufficient positive examples for reliable model evaluation.



## Structured Logging and Monitoring

- Simulated prediction requests: 200
- Total predictions: 200
- Total errors: 0
- Cancellation flag share (last 100): 21%
- P50 latency: 3.673 ms
- P95 latency: 4.123 ms
- P99 latency: 4.592 ms

P99 latency measures the response time experienced by the slowest 1% of requests. It helps identify occasional slow responses that an average latency can hide.

### Sample Prediction Logs

Paste the 20 JSON records from your Terminal output here.


## Drift Detection

- Reference dataset: data/train.csv
- Baseline dataset: data/test.csv
- Shifted dataset: Test data with distance_km increased by 4 km.
- Weather shift: heavy_rain set to exactly 25% (598 of 2392 rows).
- Numeric drift: Two-sample Kolmogorov-Smirnov test and PSI.
- Categorical drift: Weather PSI.
- Baseline: All features show no drift.
- Shifted distance PSI: 4.894525 (significant drift).
- Shifted weather PSI: 0.232559 (significant drift).
- promo_used: One bin because it is binary.
- Quantile bins: Duplicate edges removed.

Retraining rule: Investigate features with PSI above 0.1 and consider retraining when PSI exceeds 0.2, after validating data quality and model performance.