# Project Decisions and Risk Register

## Decision Records

### Decision 1: ETA Model Selection
- **Context:** Multiple regression models were evaluated for delivery-time prediction.
- **Decision:** Select Lasso Regression with alpha 0.0215443469.
- **Consequence:** The selected model achieved test RMSE of 5.5805 minutes and R² of 0.8568.

### Decision 2: Cancellation Threshold
- **Context:** False negatives and false positives have different business costs.
- **Decision:** Select Logistic Regression with a threshold of 0.11 using five-fold out-of-fold probabilities and minimum business cost.
- **Consequence:** The decision prioritises reducing costly missed cancellations while accepting some additional false alerts.

### Decision 3: API Model Loading
- **Context:** Loading models for every API request would increase latency.
- **Decision:** Load saved pipelines once during FastAPI application startup.
- **Consequence:** Prediction requests reuse loaded models and avoid repeated model initialisation.

### Decision 4: Prediction Log Privacy
- **Context:** Operational monitoring requires prediction and latency information but does not require customer identity.
- **Decision:** Store model version, endpoint, prediction, confidence and latency without customer or order identifiers.
- **Consequence:** Monitoring remains useful while reducing exposure of personal information.

### Decision 5: Fairness Monitoring
- **Context:** City-level cancellation detection metrics show differences between groups.
- **Decision:** Monitor selection rate, TPR, FPR and precision by city.
- **Consequence:** Potential disparities can be investigated before making changes to thresholds or models.

## Risk Register

| Risk | Potential Impact | Mitigation |
|---|---|---|
| Data drift | Reduced prediction accuracy | Monitor PSI and KS statistics |
| Cancellation false negatives | Missed at-risk orders | Review threshold and improve recall |
| Cancellation false positives | Unnecessary customer contact | Human review and cost monitoring |
| City-level fairness differences | Unequal customer treatment | Regular fairness evaluation |
| Missing or poor-quality inputs | Incorrect predictions | Input validation and data-quality gates |
| Privacy exposure | Customer information disclosure | Data minimisation and identifier-free logs |
| Model failure | API service interruption | Health checks, logging and release gates |

## Review Policy

Review model performance, fairness, drift and operational risks periodically. Changes to models or thresholds must be validated before deployment.