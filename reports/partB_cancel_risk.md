
# Part B — Cancellation Risk Prediction

## Task 9: Class Imbalance and Baselines

### Dataset distribution

| Metric | Training | Testing |
|---|---:|---:|
| Total orders | 9568 | 2392 |
| Not cancelled | 8942 | 2235 |
| Cancelled | 626 | 157 |
| Cancellation rate | 6.54% | 6.56% |

### Baseline results

- Dummy model: always predicts no cancellation (class 0).
- Dummy test accuracy: 0.9344 (93.44%).
- No-skill PR-AUC: 0.0654.
- Dummy model cancellation predictions: 0.

### Why accuracy and ROC-AUC are insufficient

Accuracy is misleading because 93.46% of training orders are not cancelled. A model predicting every order as not cancelled achieves high accuracy while detecting no cancellations.

ROC-AUC alone does not show how effectively the model identifies the rare positive class at useful precision levels. PR-AUC focuses on precision and recall for cancelled orders, making it more informative for this imbalanced problem.




## Task 10: Target Leakage Demonstration

### Deliberately leaky experiment

Features used:
- refund_issued
- delivery_time_min

Model: Logistic Regression

Test ROC-AUC: 0.9975

### Interpretation

The ROC-AUC of 0.9975 is exceptionally high because the model uses information generated after the order outcome, particularly refund information and delivery time. These features are unavailable when an order is placed, so this result demonstrates target leakage rather than genuine predictive performance.

This model is used only for the leakage demonstration and is excluded from model selection and deployment.

### Leakage register

| Feature | Decision | Reason |
|---|---|---|
| refund_issued | Excluded | Post-outcome information |
| delivery_time_min | Excluded | Not available at order time |
| prep_time_min | Excluded | Not available at order time under the project definition |
| rider_load | Excluded | Not available at order time under the project definition |

The legitimate cancellation model uses only information available when the order is placed.



## Task 11: Logistic Regression Classification Metrics

Both models were trained on the training set and evaluated on the test set using the default classification threshold of 0.50.

### Default Logistic Regression

**Confusion matrix**

| | Predicted not cancelled | Predicted cancelled |
|---|---:|---:|
| Actual not cancelled | 2232 (TN) | 3 (FP) |
| Actual cancelled | 150 (FN) | 7 (TP) |

| Metric | Library | Manual verification |
|---|---:|---:|
| Precision | 0.7000 | 0.7000 |
| Recall | 0.0446 | 0.0446 |
| F1 Score | 0.0838 | 0.0838 |

Manual calculations matched the library metrics.

### Balanced Logistic Regression

**Confusion matrix**

| | Predicted not cancelled | Predicted cancelled |
|---|---:|---:|
| Actual not cancelled | 1602 (TN) | 633 (FP) |
| Actual cancelled | 47 (FN) | 110 (TP) |

| Metric | Library | Manual verification |
|---|---:|---:|
| Precision | 0.1480 | 0.1480 |
| Recall | 0.7006 | 0.7006 |
| F1 Score | 0.2444 | 0.2444 |

Manual calculations matched the library metrics.

### Comparison and interpretation

Default Logistic Regression has high precision (0.7000) but very low recall (0.0446), detecting only 7 of 157 cancelled orders.

Balanced Logistic Regression increases recall to 0.7006 and detects 110 cancelled orders, but produces 633 false positives and lower precision (0.1480).

This demonstrates the trade-off between missing cancelled orders and generating unnecessary confirmation calls. The business-cost threshold will be optimized separately using out-of-fold training probabilities.

### Five test-order predictions

| Order ID | Actual | Default prediction | Default probability | Balanced prediction | Balanced probability |
|---:|---:|---:|---:|---:|---:|
| 100376 | 0 | 0 | 0.034380 | 0 | 0.297064 |
| 105045 | 0 | 0 | 0.039422 | 0 | 0.366405 |
| 105272 | 0 | 0 | 0.020459 | 0 | 0.200439 |
| 104708 | 0 | 0 | 0.021288 | 0 | 0.238868 |
| 101619 | 1 | 0 | 0.145743 | 1 | 0.703952 |

Results were saved to `reports/partB_cancel_metrics.csv`.



## Task 12: Five-Model Cross-Validation Comparison

Used Stratified 5-Fold Cross-Validation with shuffle=True and random_state=42. The same folds were used for all five approaches.

SMOTE was applied only within each training fold using an imbalanced-learn Pipeline. Validation folds were never oversampled.

### Results

| Model | Mean Precision | Mean Recall | Mean F1 | Mean PR-AUC | Std PR-AUC | Mean ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.3814 | 0.0208 | 0.0392 | 0.2071 | 0.0240 | 0.7417 |
| Balanced Logistic Regression | 0.1363 | 0.6454 | 0.2250 | 0.2016 | 0.0240 | 0.7387 |
| Logistic Regression + SMOTE | 0.1352 | 0.6310 | 0.2226 | 0.2033 | 0.0214 | 0.7354 |
| Random Forest | 0.2899 | 0.0607 | 0.0993 | 0.1871 | 0.0165 | 0.7210 |
| XGBoost | 0.1677 | 0.4473 | 0.2438 | 0.1877 | 0.0243 | 0.7204 |

### Model selection

Standard Logistic Regression was selected because it achieved the highest mean CV PR-AUC of 0.2071.

Logistic Regression + SMOTE achieved the second-highest mean PR-AUC of 0.2033. The difference of 0.0038 is smaller than the fold-to-fold standard deviation, indicating a near tie. Nevertheless, standard Logistic Regression is selected according to the highest mean CV PR-AUC criterion.

The default Logistic Regression threshold produces low recall. The classification threshold will be optimized separately using out-of-fold training probabilities and the specified business costs.



## Task 13: Decision Tree, Pruning and Gini Impurity

### Unpruned Decision Tree

A Decision Tree Classifier using the Gini criterion was trained without a depth limit.

| Metric | Result |
|---|---:|
| Training PR-AUC | 1.0000 |
| Test PR-AUC | 0.0728 |
| Train-test PR-AUC gap | 0.9272 |

The unpruned tree achieved perfect training PR-AUC but poor test PR-AUC. This large gap indicates severe overfitting.

### Root Gini Impurity Verification

The root Gini impurity was calculated manually using:

\[
Gini = 1-\sum_{i=1}^{2}p_i^2
\]

| Calculation | Result |
|---|---:|
| Manual root Gini | 0.1222916096 |
| Library root Gini | 0.1222916096 |

The difference was within the required tolerance of \(10^{-9}\). Manual verification passed.

### Pruned Decision Tree

Pruning parameters were selected using 5-fold stratified cross-validation on the training set only.

| Parameter | Selected value |
|---|---:|
| max_depth | 5 |
| min_samples_leaf | 10 |
| Best mean CV PR-AUC | 0.1563 |

| Metric | Result |
|---|---:|
| Training PR-AUC | 0.2454 |
| Test PR-AUC | 0.1936 |
| Train-test PR-AUC gap | 0.0518 |

### Comparison and Interpretation

Pruning reduced training PR-AUC from 1.0000 to 0.2454 while improving test PR-AUC from 0.0728 to 0.1936.

The unpruned tree severely overfits the training data. The pruned tree has a substantially smaller train-test gap and better test performance, indicating improved generalization.

The selected pruned tree rules up to depth 4 are saved in `reports/partB_cancel_tree_rules.txt`.

### Saved Outputs

- `reports/partB_cancel_tree.csv`
- `reports/partB_cancel_tree_rules.txt`
- `reports/partB_cancel_tree_params.json`


## Task 14: Business-Cost Threshold Optimization

### Threshold selection method

Out-of-fold cancellation probabilities were generated for all 9,568 training orders using 5-fold stratified cross-validation.

The threshold was swept from 0.05 to 0.95 in increments of 0.01. The business costs were:

- False negative: ₹120
- False positive: ₹15

The selected threshold minimized:

\[
Cost/1000 = \frac{120(FN)+15(FP)}{N}\times1000
\]

### Selected threshold

| Metric | Result |
|---|---:|
| Selected threshold | 0.11 |
| Training OOF cost per 1,000 orders | ₹6,208.19 |
| Training OOF precision | 0.1907 |
| Training OOF recall | 0.4457 |
| Training OOF F1 | 0.2671 |

### Final test comparison

| Metric | Default threshold 0.50 | Optimized threshold 0.11 |
|---|---:|---:|
| TN | 2232 | 1933 |
| FP | 3 | 302 |
| FN | 150 | 77 |
| TP | 7 | 80 |
| Precision | 0.7000 | 0.2094 |
| Recall | 0.0446 | 0.5096 |
| F1 | 0.0838 | 0.2968 |
| Cost per 1,000 orders | ₹7,543.90 | ₹5,756.69 |

### Interpretation

The optimized threshold increases test recall from 0.0446 to 0.5096, detecting 80 cancellations instead of 7.

Although false positives increase from 3 to 302, the overall business cost decreases from ₹7,543.90 to ₹5,756.69 per 1,000 orders.

This represents an estimated reduction of ₹1,787.21 per 1,000 orders on the test set. The optimized threshold was selected using training out-of-fold probabilities and then evaluated on the test set without further adjustment.

### Saved outputs

- `models/cancel_threshold.json`
- `reports/partB_cancel_threshold_sweep.csv`




## Task 15: SHAP Model Explainability

### XGBoost model

An XGBoost classifier was trained on the training dataset for tree-based model explainability.

- Training rows: 9,568
- Test rows: 2,392
- Positive class weight: 14.2843
- Processed features: 31

XGBoost was used for SHAP analysis as required. Logistic Regression remains the selected final model based on cross-validation PR-AUC.

### Global feature importance

Features were ranked using mean absolute SHAP values across the test set.

| Rank | Feature | Mean Absolute SHAP |
|---:|---|---:|
| 1 | Order value | 0.531138 |
| 2 | Distance | 0.523144 |
| 3 | COD payment mode | 0.449847 |
| 4 | Promo used | 0.281199 |
| 5 | Average preparation time | 0.207537 |

Order value, delivery distance and COD payment mode had the highest global SHAP importance in this XGBoost model.

### SHAP additivity verification

The SHAP base value was 0.257572.

The maximum absolute difference between the reconstructed raw model output and XGBoost's actual raw prediction was 0.00000429.

The verification passed the required tolerance of 0.0001.

### Individual test-order explanations

**1. Highest predicted risk**

- Order ID: 101997
- Actual cancellation: 0
- Predicted cancellation probability: 0.9418
- Base value: 0.257572
- Raw prediction: 2.784792

Top three contributions:

| Feature | SHAP contribution | Effect |
|---|---:|---|
| Items | +0.037638 | Increases risk |
| Order value | -0.042259 | Decreases risk |
| Distance | +1.396631 | Increases risk |

Distance is the strongest positive contribution among these three features.

**2. Near-median predicted risk**

- Order ID: 104051
- Actual cancellation: 0
- Predicted cancellation probability: 0.2163
- Base value: 0.257572
- Raw prediction: -1.287385

| Feature | SHAP contribution | Effect |
|---|---:|---|
| Items | -0.196709 | Decreases risk |
| Order value | -0.525074 | Decreases risk |
| Distance | -0.789024 | Decreases risk |

All three contributions reduce the model's predicted cancellation risk.

**3. Lowest predicted risk**

- Order ID: 108900
- Actual cancellation: 0
- Predicted cancellation probability: 0.0045
- Base value: 0.257572
- Raw prediction: -5.400374

| Feature | SHAP contribution | Effect |
|---|---:|---|
| Items | -0.227360 | Decreases risk |
| Order value | -1.701397 | Decreases risk |
| Distance | -0.769732 | Decreases risk |

Order value has the strongest negative contribution among these three features.

### Interpretation and limitations

SHAP explains how individual features contribute to the model's prediction. Positive SHAP values increase the raw cancellation score, while negative values decrease it.

The highest-risk order was not actually cancelled. This demonstrates that model predictions are risk estimates, not guaranteed outcomes. SHAP contributions describe model behaviour and do not establish causal relationships.

### Saved outputs

- `reports/partB_cancel_shap_importance.csv`
- `reports/partB_cancel_shap_explanations.md`



