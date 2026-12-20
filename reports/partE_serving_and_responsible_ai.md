## Fairness Analysis

Cancellation predictions were evaluated on the test dataset using the selected threshold of 0.11.

### Results by City

| City | Sample Count | Actual Cancellations | Selection Rate | TPR | FPR | Precision |
|---|---:|---:|---:|---:|---:|---:|
| Bengaluru | 518 | 33 | 0.1583 | 0.3636 | 0.1443 | 0.1463 |
| Delhi | 450 | 25 | 0.1333 | 0.5600 | 0.1082 | 0.2333 |
| Hyderabad | 426 | 29 | 0.1315 | 0.5172 | 0.1033 | 0.2679 |
| Mumbai | 525 | 29 | 0.2190 | 0.6897 | 0.1915 | 0.1739 |
| Pune | 473 | 41 | 0.1459 | 0.4634 | 0.1157 | 0.2754 |

### Fairness Metrics

- Demographic parity difference: 0.0876
- Equal opportunity difference: 0.3260
- Selection ratio: 0.6001
- Warning threshold: 0.80

### Interpretation

The selection ratio is below 0.80, indicating a potential disparity in cancellation-risk flagging across cities. Equal opportunity difference is also notable: the model's true positive rate varies between cities.

These results require investigation. City-level sample sizes and cancellation counts are limited, so the differences should not be treated as proof of discrimination.

### Mitigation

- Monitor fairness metrics by city regularly.
- Investigate differences in data quality and cancellation patterns.
- Review model calibration and threshold performance across cities.
- Consider threshold or model changes only after validation.
- Maintain human review for high-impact cancellation decisions.

Fairness improvements must be balanced against missed cancellations and unnecessary customer interventions.


## Privacy and Data Classification

### Classification Rules

- **Direct identifier:** A field that directly identifies an individual or a specific account/order.
- **Quasi-identifier:** A field that may identify or help distinguish someone when combined with other information.
- **Non-identifying:** A field that does not directly identify an individual on its own.

### CSV Data Classification

| File | Column | Classification |
|---|---|---|
| customers.csv | customer_id | Direct identifier |
| customers.csv | city | Quasi-identifier |
| customers.csv | monthly_orders | Non-identifying |
| customers.csv | avg_order_value_inr | Quasi-identifier |
| customers.csv | promo_share | Non-identifying |
| customers.csv | late_night_share | Non-identifying |
| orders.csv | order_id | Direct identifier |
| orders.csv | customer_id | Direct identifier |
| orders.csv | restaurant_id | Quasi-identifier |
| orders.csv | order_ts | Quasi-identifier |
| orders.csv | city | Quasi-identifier |
| orders.csv | items | Non-identifying |
| orders.csv | order_value_inr | Quasi-identifier |
| orders.csv | distance_km | Quasi-identifier |
| orders.csv | prep_time_min | Non-identifying |
| orders.csv | rider_load | Non-identifying |
| orders.csv | weather | Non-identifying |
| orders.csv | payment_mode | Quasi-identifier |
| orders.csv | promo_used | Non-identifying |
| orders.csv | delivery_time_min | Non-identifying |
| orders.csv | cancelled | Non-identifying |
| orders.csv | refund_issued | Non-identifying |
| restaurants.csv | restaurant_id | Quasi-identifier |
| restaurants.csv | cuisine | Non-identifying |
| restaurants.csv | rating | Non-identifying |
| restaurants.csv | avg_prep_min | Non-identifying |
| restaurants.csv | price_tier | Non-identifying |
| interactions.csv | user_id | Direct identifier |
| interactions.csv | restaurant_id | Quasi-identifier |
| interactions.csv | rating | Non-identifying |
| anomaly_truth.csv | order_id | Direct identifier |
| tickets.csv | ticket_id | Direct identifier |
| tickets.csv | text | Potentially identifying free text; treat as sensitive |
| tickets.csv | category | Non-identifying |

### Derived CSV Files

| File | Columns | Classification |
|---|---|---|
| train.csv | Same order columns as orders.csv, plus is_value_outlier | Same classifications as orders.csv; is_value_outlier is non-identifying |
| test.csv | Same columns as train.csv | Same classifications as train.csv |
| train_imputed.csv | Same columns as train.csv | Same classifications as train.csv |
| test_imputed.csv | Same columns as train.csv | Same classifications as train.csv |
| train_merged.csv | Order, customer and restaurant columns, plus merge indicators | Inherits classifications from source columns; merge indicators are non-identifying |

### JSON Data Classification

| File | Key | Classification |
|---|---|---|
| golden_set.json | question | Potentially identifying free text; treat as sensitive |
| golden_set.json | expected_doc_id | Non-identifying |
| help_center.json | doc_id | Non-identifying |
| help_center.json | text | Potentially identifying free text; treat as sensitive |

### Prediction Log Privacy Decision

Prediction logs should store no customer, order or other direct identifiers. They should retain only necessary operational fields such as timestamp, endpoint, model version, prediction, confidence and latency.

**Pseudonymisation:** Replacing identifying information with artificial identifiers while keeping a separate key that can reconnect the data to the individual.

**Anonymisation:** Irreversibly removing identifying information so that an individual cannot reasonably be re-identified.

This project uses data minimisation rather than storing pseudonymised customer identifiers in prediction logs. Free-text support messages and ticket content should not be written to operational prediction logs.



## Human Oversight Policy

Cancellation risk is divided into three operational bands using the selected
business-cost threshold of 0.11.

| Risk band | Probability | Expected orders per 1,000 | Action |
|---|---|---:|---|
| Low | Below 0.08 | 753.8 | No action |
| Medium | 0.08 to below 0.11 | 86.5 | Send proactive confirmation |
| High | 0.11 or above | 159.7 | Human support review |

The selected cancellation threshold of 0.11 minimises estimated business
cost at ₹6,208.19 per 1,000 orders in the threshold sweep.

False negatives cost ₹120 each, while false positives cost ₹15 each.
Human review is intended to reduce avoidable cancellation losses.

The model must not automatically cancel orders or penalise customers.
Human support staff make the final decision. Customers should have an
opportunity to correct inaccurate information.

Risk bands and expected volumes should be reviewed when significant
data drift or fairness issues are detected.



## Drift Detection

Drift was evaluated using the training dataset as the reference and the test dataset as the baseline. Numeric features were assessed using the Kolmogorov-Smirnov test and Population Stability Index (PSI). Weather was assessed using categorical PSI.

### Baseline Results

| Feature | KS statistic | PSI | Status |
|---|---:|---:|---|
| items | 0.0080 | 0.0007 | No drift |
| order_value_inr | 0.0133 | 0.0017 | No drift |
| distance_km | 0.0142 | 0.0031 | No drift |
| prep_time_min | 0.0144 | 0.0030 | No drift |
| rider_load | 0.0048 | 0.0009 | No drift |
| promo_used | 0.0080 | 0.0000 | No drift |
| weather | N/A | 0.0007 | No drift |

### Shifted Results

| Feature | PSI | Status |
|---|---:|---|
| distance_km | 4.8945 | Significant drift |
| weather | 0.2326 | Significant drift |

The shifted dataset increased distance_km by 4 km and changed the heavy-rain share to 25% (598 of 2,392 rows).

### Monitoring and Retraining Policy

- PSI below 0.10: no drift.
- PSI from 0.10 to 0.20: monitor and investigate.
- PSI above 0.20: significant drift; investigate data quality and model performance.
- Retraining should only be considered after confirming persistent drift and validating the updated model.