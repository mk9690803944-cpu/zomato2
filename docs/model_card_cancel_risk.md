# Model Card: Cancellation Risk Prediction

## 1. Model Overview
- Model: Logistic Regression
- Model type: Binary classification
- Purpose: Estimate the probability of an order being cancelled.
- Model file: `models/cancel_pipeline.joblib`
- Decision threshold: 0.11

## 2. Intended Use
- Identify orders that may need additional attention.
- Support proactive customer communication.
- Help customer support prioritise potentially at-risk orders.

The model is a decision-support tool, not an automatic cancellation system.

## 3. Training Data
- Source: `data/train.csv`
- Training rows: 9,568
- Test rows: 2,392
- Target: `cancelled`
- Preprocessing and feature engineering are included in the saved pipeline.

## 4. Overall Performance

| Metric | Test Result |
|---|---:|
| ROC-AUC | 0.7621 |
| PR-AUC | 0.2555 |
| Decision threshold | 0.11 |
| False-negative cost | ₹120 |
| False-positive cost | ₹15 |

The threshold was selected using minimum business cost from five-fold out-of-fold training probabilities.

## 5. Performance by Segment

City-level fairness results at threshold 0.11:

| City | TPR | FPR | Precision |
|---|---:|---:|---:|
| Bengaluru | 0.3636 | 0.1443 | 0.1463 |
| Delhi | 0.5600 | 0.1082 | 0.2333 |
| Hyderabad | 0.5172 | 0.1033 | 0.2679 |
| Mumbai | 0.6897 | 0.1915 | 0.1739 |
| Pune | 0.4634 | 0.1157 | 0.2754 |

The city-level results show differences in detection performance and require continued monitoring.

## 6. Limitations
- Predictions are based on historical and simulated data.
- Model performance may change when customer or operational patterns change.
- False positives can cause unnecessary customer interventions.
- False negatives can miss orders that eventually get cancelled.
- The selected threshold reflects the assumed business costs.

## 7. Ethical Considerations
- City-level fairness metrics show a selection ratio of 0.6001, below the 0.80 warning threshold.
- Equal opportunity difference is 0.3260.
- Small cancellation counts per city make these estimates uncertain.
- Avoid unfairly penalising customers based on location or other proxy variables.
- Human review should remain available for important interventions.

## 8. Monitoring and Maintenance
- Monitor cancellation rates, precision, recall and fairness by city.
- Monitor input drift using PSI and statistical tests.
- Investigate significant drift before retraining.
- Review threshold and business costs periodically.
- Keep human oversight for customer-impacting actions.