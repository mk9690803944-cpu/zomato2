# Part B — ETA Regression Model

## 1. Objective

The objective is to predict food delivery time in minutes using order,
restaurant, distance, weather and operational information.

The target variable is `delivery_time_min`.

The training dataset contains 9,568 rows and the test dataset contains
2,392 rows.

The test set was kept separate from model selection and hyperparameter
tuning. Final test evaluation was performed once.

---

## 2. Baseline Model

The baseline predicts the mean delivery time calculated from the training
data for every test observation.

| Metric | Result |
|---|---:|
| Baseline test RMSE | 14.75 minutes |
| Baseline test MAE | 11.36 minutes |
| Baseline prediction | 53.92 minutes |

The baseline provides a reference point for evaluating the regression
models.

---

## 3. Feature Engineering and Preprocessing

Feature engineering was implemented in `src/features.py` using
`build_features(df, freq_counts)`.

The feature engineering process includes:

- Joining restaurant information using `restaurant_id`.
- Extracting the hour from `order_ts`.
- Creating a peak-hour indicator for 19:00–21:00.
- Creating cyclic hour features using sine and cosine.
- Creating training-only restaurant frequency encoding.
- Creating a rain indicator.
- Creating a distance-rain interaction.
- Creating distance categories: short, medium, long and very long.
- Removing identifiers, target-related fields and unavailable or
  inappropriate prediction inputs.

The preprocessing pipeline uses median imputation and standard scaling
for numeric features, and most-frequent imputation and one-hot encoding
for categorical features.

For linear models, one-hot encoding uses `drop="first"` and
`handle_unknown="ignore"`.

The preprocessing steps are fitted on training data only.

### Leakage register

| Original column | Treatment | Reason |
|---|---|---|
| order_id | Excluded | Unique order identifier; not a generalizable predictor. |
| customer_id | Excluded | Identifier with potential memorization risk. |
| restaurant_id | Transformed | Used for training-only frequency encoding, then raw ID removed. |
| order_ts | Transformed | Used to derive hour, peak-hour and cyclic time features. |
| city | Retained | Location context available for prediction. |
| items | Retained | Order size information. |
| order_value_inr | Retained | Order value information. |
| distance_km | Retained | Delivery distance information. |
| prep_time_min | Excluded | Actual order preparation duration may only be known after the order is placed; not assumed available at initial ETA display. |
| rider_load | Retained conditionally | Assumed to be observable when ETA is generated. This must be verified in the production workflow; a post-dispatch value could cause leakage. |
| weather | Retained | Weather context. |
| payment_mode | Retained | Payment method known when the order is placed. |
| promo_used | Retained | Promotion information known at order time. |
| delivery_time_min | Excluded from features | This is the regression target. |
| cancelled | Excluded | Separate classification target and potentially a post-order outcome. |
| refund_issued | Excluded | Post-order outcome; would cause target leakage. |
| is_value_outlier | Excluded | Audit/data-quality flag, not an operational prediction input. |

Restaurant-level information joined from `restaurants.csv` includes
cuisine, rating, average preparation time and price tier.

`avg_prep_min` is a restaurant-level historical feature and is distinct
from the excluded order-specific `prep_time_min`.

### Feature availability considerations

The ETA model should only use information available at the moment an ETA
is displayed. In particular, the production system must verify that
`rider_load` is available at that point. If it is only measured after
dispatch or assignment, it must be excluded or replaced with an
appropriate pre-prediction estimate.

---

## 4. Linear Regression and KNN

Linear Regression and KNN regression were evaluated.

KNN was evaluated using odd values of K from 3 to 31, with five-fold
cross-validation and shuffle random state 42.

The best KNN configuration was:

| Model | Best parameter | CV RMSE |
|---|---:|---:|
| KNN Regressor | K = 13 | 7.1475 |

Linear Regression training RMSE was 5.4054.

### Top three Linear Regression coefficients

| Feature | Coefficient |
|---|---:|
| distance_km | 11.2084 |
| weather_heavy_rain | 4.9733 |
| avg_prep_min | 4.7846 |

Interpretation:

- Delivery distance has the strongest positive coefficient among these
  features.
- Heavy rain is associated with a higher predicted delivery duration
  relative to the reference weather category.
- Higher restaurant average preparation time is associated with longer
  predicted delivery duration.

The coefficients are based on the transformed feature matrix. Numeric
features are scaled, and categorical coefficients are relative to their
reference categories. These are associations, not proof of causation.

---

## 5. Regularization

Ridge, Lasso and ElasticNet were compared using cross-validation over
multiple regularization strengths.

| Model | Selected alpha | Additional parameter | CV RMSE |
|---|---:|---:|---:|
| Ridge | 10 | — | 5.4190 |
| Lasso | 0.021544 | — | 5.4131 |
| ElasticNet | 0.021544 | l1_ratio = 0.8 | 5.4157 |

Lasso was selected among these regularized linear models because it had
the lowest cross-validation RMSE.

### Lasso feature selection

Lasso set 17 coefficients to zero and retained 15 non-zero coefficients.

The zero-coefficient features were:

- numeric__items
- numeric__rating
- numeric__hour
- numeric__hour_sin
- numeric__restaurant_freq
- categorical__city_Delhi
- categorical__city_Mumbai
- categorical__city_Pune
- categorical__weather_rain
- categorical__payment_mode_cod
- categorical__payment_mode_wallet
- categorical__cuisine_Desserts
- categorical__cuisine_North Indian
- categorical__cuisine_Pizza
- categorical__cuisine_South Indian
- categorical__distance_band_medium
- categorical__distance_band_very_long

Ridge shrinks coefficients but generally does not force them to exactly
zero. Lasso can set coefficients to zero and therefore performs feature
selection. ElasticNet combines L1 and L2 regularization.

---

## 6. Random Forest and XGBoost

Both models were evaluated using a shared 80/20 training-only
train-validation split with random state 42.

### Random Forest

| Metric | Result |
|---|---:|
| OOB R-squared | 0.8376 |
| Validation RMSE | 5.7828 |
| Validation MAE | 4.4162 |
| Validation R-squared | 0.8366 |

The Random Forest used 300 trees, maximum depth 18, minimum leaf size
2, max_features 0.8, bootstrap sampling and out-of-bag evaluation.

Top five impurity-based importance features:

1. distance_km
2. avg_prep_min
3. distance_band_very_long
4. distance_rain_interaction
5. rider_load

Top five permutation importance features:

1. distance_km
2. avg_prep_min
3. distance_rain_interaction
4. rider_load
5. is_peak_hour

Distance and restaurant preparation characteristics were important
predictors in the Random Forest.

### XGBoost

| Metric | Result |
|---|---:|
| Best iteration | 173 |
| Validation RMSE | 5.5720 |
| Validation MAE | 4.2204 |
| Validation R-squared | 0.8483 |

Early stopping was used with the same validation split.

---

## 7. Hyperparameter Search and Experiment Tracking

The experiment log is stored at:

`experiments/experiment_log.csv`

The search experiments included:

- GridSearchCV for Ridge using eight alpha values.
- RandomizedSearchCV for Random Forest using 20 configurations.

The experiment log contains 28 search/model experiment rows and one
final evaluation row, for 29 rows total.

The log records model, data version, parameters, cross-validation
metrics, validation metrics and final test metrics.

The data version is based on the SHA256 hash of `data/train.csv`:

`3a76b940aa5a9eda062c62529c16cb2c53ec9411260c0b351a5b5b0c9333e875`

Only the FINAL row contains test metrics. Test metrics are blank for
all other experiment rows.

The final model was selected using validation RMSE, not test RMSE.

### Validation model selection

| Model | Validation RMSE | Validation MAE | Validation R-squared |
|---|---:|---:|---:|
| Lasso | 5.4076 | 4.0652 | 0.8572 |
| Ridge | 5.4133 | 4.0711 | 0.8569 |
| Random Forest | 5.7611 | 4.3927 | 0.8379 |
| XGBoost | 5.5945 | 4.2363 | 0.8471 |

Lasso was selected because it achieved the lowest validation RMSE.

---

## 8. Final Test Evaluation

The selected Lasso model was evaluated on the held-out test set once.

| Metric | Result |
|---|---:|
| Test rows | 2,392 |
| Test RMSE | 5.5805 minutes |
| Test MAE | 4.1466 minutes |
| Test R-squared | 0.8568 |

### Improvement over baseline

Baseline RMSE = 14.75 minutes.

Final RMSE = 5.5805 minutes.

RMSE improvement:

`((14.75 - 5.5805) / 14.75) * 100 = 62.17%`

The required improvement was at least 30%.

The final model achieved approximately 62.17% improvement over the
baseline and therefore exceeded the target.

---

## 9. Residual Analysis

Residuals are calculated as:

`Actual delivery time - Predicted delivery time`

| Residual statistic | Result |
|---|---:|
| Residual mean | 0.0066 minutes |
| Residual standard deviation | 5.5817 minutes |

The residual mean is close to zero, indicating little overall
systematic overprediction or underprediction.

### RMSE by city

| City | Rows | RMSE |
|---|---:|---:|
| Bengaluru | 518 | 5.2800 |
| Delhi | 450 | 5.4748 |
| Hyderabad | 426 | 5.4373 |
| Mumbai | 525 | 5.4221 |
| Pune | 473 | 6.2597 |

Pune has the highest city-level RMSE among these groups.

### RMSE by distance band

| Distance group | Rows | RMSE |
|---|---:|---:|
| Short | 540 | 4.1808 |
| Medium | 1,075 | 4.7821 |
| Long | 467 | 5.3412 |
| Very long | 219 | 6.3528 |
| Missing distance | 91 | 14.1841 |

Prediction error generally increases with delivery distance.

The missing-distance group has substantially higher error. This suggests
that missing distance information is an important limitation and should
be addressed in the production data pipeline.

Detailed residual outputs are saved in:

- `reports/partB_eta_city_residuals.csv`
- `reports/partB_eta_distance_residuals.csv`

Five sample test predictions are saved in:

`reports/partB_eta_five_test_predictions.csv`

---

## 10. Model Artifact

The final pipeline is saved at:

`models/eta_pipeline.joblib`

Recorded artifact details:

| Item | Result |
|---|---|
| File size | Approximately 0.003 MB |
| Maximum allowed size | 25 MB |
| SHA256 | `2efb4b558ad829f49dc530b3c3bdb09ddfef18f144830d1639f35c51d5b8dad2` |

The artifact is below the 25 MB size limit.

---

## 11. Design Matrix Rank Check

A separate corrected preprocessing diagnostic was performed.

The original diagnostic found an exact linear dependency involving
the standalone `is_rain` feature, the weather dummy variables and
the intercept.

The standalone `is_rain` feature was removed from
`NUMERIC_FEATURES`. It remains available in feature engineering for
construction of `distance_rain_interaction`.

Corrected rank diagnostic:

| Check | Result |
|---|---:|
| Training rows | 9,568 |
| Feature matrix columns | 31 |
| Feature matrix rank | 31 |
| Design matrix columns including intercept | 32 |
| Design matrix rank | 32 |
| Full rank | True |

The corrected diagnostic confirms that the design matrix has full
column rank.

Important reproducibility note:
The saved final pipeline and its one-time test results were produced
before this preprocessing correction. The corrected rank diagnostic
was performed separately. The saved artifact was not refitted or
re-evaluated on the test set after the correction. Therefore, the
reported final test metrics belong to the original saved pipeline,
not a refitted corrected pipeline.

---

## 12. Limitations and Business Interpretation

1. Missing delivery distance is associated with much higher prediction
   error. Distance collection and imputation should be improved.
2. Very long-distance orders have higher RMSE than short-distance orders.
3. Pune has higher error than the other evaluated cities and may benefit
   from additional local data.
4. Rider load must be verified as available at the exact time the ETA
   is generated.
5. Historical restaurant preparation averages may not reflect current
   kitchen conditions.
6. Weather and operational conditions can change after the prediction
   is generated.
7. Predictions are estimates, not guaranteed delivery times.

The model can support customer-facing ETA estimates and operational
planning. Monitoring should track error by city, distance group,
missing-data status and changing operating conditions.

---

## 13. Conclusion

The Lasso regression model achieved a test RMSE of 5.5805 minutes and
test MAE of 4.1466 minutes, with an R-squared of 0.8568.

It improved RMSE by approximately 62.17% compared with the mean
baseline, exceeding the required 30% improvement.

The final artifact, experiment log, residual analysis, feature
importance results, sample predictions and rank diagnostic are saved
in the project folders.

The test evaluation was performed once, after model selection.
