# Model Card: ETA Prediction

## 1. Model Overview
- Model: Lasso Regression
- Model type: Supervised regression
- Purpose: Estimate food delivery time in minutes.
- Model file: `models/eta_pipeline.joblib`

## 2. Intended Use
- Demonstration of delivery ETA prediction.
- Supporting delivery planning and operational analysis.
- Providing estimated delivery times through the Zomato2 API.

Not intended for guaranteed delivery commitments or real-time rider tracking.

## 3. Training Data
- Source: `data/train.csv`
- Training rows: 9,568
- Test rows: 2,392
- Target: `delivery_time_min`
- Features: Engineered order, restaurant, distance, weather and operational features.
- Preprocessing and feature engineering are included in the saved pipeline.

## 4. Overall Performance

| Metric | Test Result |
|---|---:|
| RMSE | 5.5805 minutes |
| MAE | 4.1466 minutes |
| R² | 0.8568 |
| Baseline RMSE | 14.7496 minutes |

The model substantially improves on the baseline.

## 5. Performance by Segment
Detailed performance by city, distance and other operational segments has not yet been independently validated. These evaluations should be completed before production deployment.

## 6. Limitations
- Predictions depend on the quality and representativeness of training data.
- Unexpected traffic, weather and restaurant delays may affect accuracy.
- Historical patterns may not represent future operating conditions.
- Predictions are estimates, not live tracking information.

## 7. Ethical Considerations
- ETA errors can affect customer expectations and planning.
- Performance should be monitored across cities and operating conditions.
- Avoid presenting estimates as guaranteed delivery times.
- Monitor data drift and investigate performance deterioration.

## 8. Monitoring and Maintenance
- Monitor prediction latency and errors.
- Track input data drift.
- Evaluate model performance using new labelled data.
- Retrain only after validating data quality and model improvements.



## Performance by Segment

### By City

| City | Orders | RMSE | MAE | R² |
|---|---:|---:|---:|---:|
| Bengaluru | 518 | 5.28 | 4.10 | 0.866 |
| Delhi | 450 | 5.47 | 4.02 | 0.849 |
| Hyderabad | 426 | 5.44 | 3.88 | 0.873 |
| Mumbai | 525 | 5.42 | 4.08 | 0.860 |
| Pune | 473 | 6.26 | 4.63 | 0.836 |

### By Distance Band

| Distance Band | Orders | RMSE | MAE |
|---|---:|---:|---:|
| Short | 540 | 4.18 | 3.37 |
| Medium | 1,075 | 4.78 | 3.79 |
| Long | 467 | 5.34 | 4.31 |
| Very Long | 219 | 6.35 | 4.89 |
| Missing Distance | 91 | 14.18 | 10.29 |

### Segment-Level Limitations

Prediction errors increase with delivery distance. Orders with missing distance have substantially higher errors. Distance information should be validated before using ETA predictions operationally. Performance should also be monitored across cities.