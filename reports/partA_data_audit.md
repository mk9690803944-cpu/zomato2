# Part A — Data Cleaning Audit

| Cleaning step | Rows remaining | Missing values in four fields |
|---|---:|---:|
| Raw data | 12400 | 1245 |
| Step 1: Remove exact duplicates | 12000 | 1200 |
| Step 2: Standardize strings | 12000 | 1440 |
| Step 3: Convert data types | 12000 | 1440 |
| Step 4: Remove impossible values | 11960 | 1437 |


## 1. Train/Test Split

- Cleaned rows: 11,960
- Training rows: 9,568
- Testing rows: 2,392
- Random state: 42
- Stratification column: cancelled
- Training cancellation rate: 6.54%
- Testing cancellation rate: 6.56%

## 2. Outlier Detection

- Method: IQR
- Lower fence: -589.0
- Upper fence: 2059.0
- Training outliers: 124
- Testing outliers: 30
- Outliers were flagged and retained.

## 3. Missing Value Imputation

- Numeric columns: Training median
- Weather column: Training mode (clear)
- Training missing values after imputation: 0
- Testing missing values after imputation: 0
- Imputation statistics were calculated using training data only.

## 4. Restaurant and Customer Merge

- Training rows after merge: 9,568
- Restaurant unmatched rows: 0
- Customer unmatched rows: 0
- Join type: Left join
- Merge validation: Successful

## 5. Exploratory Data Analysis

| Metric | Before log1p | After log1p |
|---|---:|---:|
| Delivery time skewness | 0.7173 | -0.0730 |
| Order value skewness | 10.5778 | 0.6741 |

Top correlations with delivery time:

| Feature | Correlation |
|---|---:|
| Distance | 0.782005 |
| Preparation time | 0.370282 |
| Rider load | 0.191450 |

## 6. Data Quality

| Dimension | Score |
|---|---:|
| Accuracy | 100% |
| Completeness | 100% |
| Consistency | 100% |
| Timeliness | 100% |

## 7. Hypothesis Testing

### Weather and Delivery Time

- Clear sample size: 500
- Rain sample size: 500
- Shapiro-Wilk tests: Both samples non-normal.
- Test selected: Mann-Whitney U
- U statistic: 89128.5
- P-value: 3.995956e-15
- Conclusion: Significant difference between clear and rain delivery times.

### Delivery Time Across Cities

- Shapiro-Wilk tests: All five city samples non-normal.
- Test selected: Kruskal-Wallis
- H statistic: 2.993592
- P-value: 0.558898
- Conclusion: No statistically significant difference across cities.

### Payment Mode and Cancellation

- Test selected: Chi-square
- Chi-square statistic: 182.224912
- Degrees of freedom: 3
- P-value: 2.917233e-39
- Conclusion: Significant association between payment mode and cancellation.
- Association does not establish causation.

## 8. 95% Confidence Interval

- Sample mean: 53.9166 minutes
- Margin of error: 0.2917 minutes
- Lower limit: 53.6249 minutes
- Upper limit: 54.2083 minutes
- Confidence level: 95%

## 9. Type I and Type II Errors

- Type I Error: Rejecting a true null hypothesis.
- Type II Error: Failing to reject a false null hypothesis.

## 10. NumPy and Pandas Validation

- City delay percentage comparison: Maximum difference 0.0
- City/weather mean delivery time matrix: Maximum difference approximately 1.42e-14
- Both comparisons passed the 1e-6 tolerance check.
