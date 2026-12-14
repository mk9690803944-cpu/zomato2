import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from sklearn.model_selection import train_test_split
from src.cleaning import clean_orders

# Load raw data using the required NA handling.
orders = pd.read_csv(
    "data/orders.csv",
    keep_default_na=False,
    na_values=[""],
)

# Clean orders.
cleaned = clean_orders(orders)

# Split 80% training and 20% testing.
train, test = train_test_split(
    cleaned,
    test_size=0.20,
    random_state=42,
    stratify=cleaned["cancelled"],
)

# Outlier detection using training data only.
q1 = train["order_value_inr"].quantile(0.25)
q3 = train["order_value_inr"].quantile(0.75)

iqr = q3 - q1

lower_fence = q1 - 1.5 * iqr
upper_fence = q3 + 1.5 * iqr

# Apply training-derived limits to both datasets.
train["is_value_outlier"] = (
    (train["order_value_inr"] < lower_fence)
    | (train["order_value_inr"] > upper_fence)
)

test["is_value_outlier"] = (
    (test["order_value_inr"] < lower_fence)
    | (test["order_value_inr"] > upper_fence)
)

print("IQR lower fence:", round(lower_fence, 2))
print("IQR upper fence:", round(upper_fence, 2))
print("Training outliers:", int(train["is_value_outlier"].sum()))
print("Testing outliers:", int(test["is_value_outlier"].sum()))

# Save datasets with outlier flags.
train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)




# Imputation: calculate values using training data only.
train_imputed = train.copy()
test_imputed = test.copy()

numeric_columns = train_imputed.select_dtypes(
    include="number"
).columns

# Calculate training medians.
train_medians = train_imputed[numeric_columns].median()

# Apply the same training medians to both datasets.
train_imputed[numeric_columns] = train_imputed[numeric_columns].fillna(
    train_medians
)

test_imputed[numeric_columns] = test_imputed[numeric_columns].fillna(
    train_medians
)

# Calculate weather mode from training data only.
weather_mode = train_imputed["weather"].mode().iloc[0]

train_imputed["weather"] = train_imputed["weather"].fillna(weather_mode)
test_imputed["weather"] = test_imputed["weather"].fillna(weather_mode)

# Verify no missing values remain.
assert train_imputed.isna().sum().sum() == 0
assert test_imputed.isna().sum().sum() == 0

# Save imputed datasets separately.
train_imputed.to_csv("data/train_imputed.csv", index=False)
test_imputed.to_csv("data/test_imputed.csv", index=False)

print("Weather mode:", weather_mode)
print("Training missing values:", train_imputed.isna().sum().sum())
print("Testing missing values:", test_imputed.isna().sum().sum())
print("Imputation completed successfully.")


# ==========================================
# MERGE TRAINING DATA WITH RESTAURANTS
# AND CUSTOMERS
# ==========================================

restaurants = pd.read_csv("data/restaurants.csv")
customers = pd.read_csv("data/customers.csv")

# Verify join keys are unique.
assert restaurants["restaurant_id"].is_unique
assert customers["customer_id"].is_unique

# First left join: orders with restaurants.
train_merged = train_imputed.merge(
    restaurants,
    on="restaurant_id",
    how="left",
    indicator="_merge_restaurant",
)

# Verify every order matched a restaurant.
print("\nRestaurant merge results:")
print(train_merged["_merge_restaurant"].value_counts())

assert (train_merged["_merge_restaurant"] == "both").all()

# Remove customer city to avoid duplicate city columns.
customers_for_merge = customers.drop(columns=["city"])

# Second left join: add customer information.
train_merged = train_merged.merge(
    customers_for_merge,
    on="customer_id",
    how="left",
    indicator="_merge_customer",
)

# Verify every order matched a customer.
print("\nCustomer merge results:")
print(train_merged["_merge_customer"].value_counts())

assert (train_merged["_merge_customer"] == "both").all()

# Save merged training dataset.
train_merged.to_csv("data/train_merged.csv", index=False)

print("\nMerged training rows:", len(train_merged))
print("Merged columns:", len(train_merged.columns))
print("Restaurant unmatched:", (train_merged["_merge_restaurant"] == "left_only").sum())
print("Customer unmatched:", (train_merged["_merge_customer"] == "left_only").sum())
print("Training merge completed successfully.")

# ==========================================
# CITY AND WEATHER GROUP ANALYSIS
# ==========================================

# Average delivery time, order count and cancellation rate.
city_weather_summary = (
    train_merged.groupby(["city", "weather"])
    .agg(
        mean_delivery_time=("delivery_time_min", "mean"),
        order_count=("order_id", "count"),
        cancellation_rate=("cancelled", "mean"),
    )
    .reset_index()
)

print("\nCITY AND WEATHER SUMMARY:")
print(city_weather_summary.to_string(index=False))

# Percentage of deliveries taking more than 60 minutes.
city_delay_summary = (
    train_merged.groupby("city")
    .agg(
        total_orders=("order_id", "count"),
        delayed_orders=("delivery_time_min", lambda x: (x > 60).sum()),
    )
    .reset_index()
)

city_delay_summary["percentage_over_60_min"] = (
    city_delay_summary["delayed_orders"]
    / city_delay_summary["total_orders"]
    * 100
)

print("\nCITY DELAY SUMMARY:")
print(city_delay_summary.to_string(index=False))

# Save summary tables.
city_weather_summary.to_csv(
    "reports/city_weather_summary.csv", index=False
)

city_delay_summary.to_csv(
    "reports/city_delay_summary.csv", index=False
)

print("\nCity and weather analysis completed successfully.")




# ==========================================
# NUMPY ANALYSIS
# ==========================================

import numpy as np

cities = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune"]
weather_types = ["clear", "heavy_rain", "rain"]

# Convert required columns into NumPy arrays.
city_array = train_merged["city"].to_numpy()
weather_array = train_merged["weather"].to_numpy()
delivery_array = train_merged["delivery_time_min"].to_numpy(dtype=float)

# NumPy: percentage of deliveries over 60 minutes by city.
numpy_delay_percentages = []

for city in cities:
    city_mask = city_array == city
    delayed_mask = city_mask & (delivery_array > 60)

    percentage = (
        delayed_mask.sum() / city_mask.sum()
    ) * 100

    numpy_delay_percentages.append(percentage)

numpy_delay_percentages = np.array(numpy_delay_percentages)

# Pandas comparison.
pandas_delay_percentages = (
    city_delay_summary.set_index("city")
    .loc[cities, "percentage_over_60_min"]
    .to_numpy()
)

delay_difference = np.abs(
    numpy_delay_percentages - pandas_delay_percentages
)

print("\nNUMPY VS PANDAS DELAY COMPARISON:")
print("NumPy percentages:", numpy_delay_percentages)
print("Pandas percentages:", pandas_delay_percentages)
print("Maximum absolute difference:", delay_difference.max())

assert np.allclose(
    numpy_delay_percentages,
    pandas_delay_percentages,
    atol=1e-6,
)

# NumPy: 5 x 3 mean delivery-time matrix.
numpy_matrix = np.array([
    [
        delivery_array[
            (city_array == city) & (weather_array == weather)
        ].mean()
        for weather in weather_types
    ]
    for city in cities
])

# Pandas comparison.
pandas_matrix = (
    train_merged.pivot_table(
        index="city",
        columns="weather",
        values="delivery_time_min",
        aggfunc="mean",
    )
    .loc[cities, weather_types]
    .to_numpy()
)

matrix_difference = np.abs(numpy_matrix - pandas_matrix)

print("\nNUMPY 5 x 3 MEAN DELIVERY-TIME MATRIX:")
print(numpy_matrix)

print("\nMaximum matrix absolute difference:", matrix_difference.max())

assert np.allclose(
    numpy_matrix,
    pandas_matrix,
    atol=1e-6,
)

print("\nNumPy and Pandas results match successfully.")



# ==========================================
# EDA: SKEWNESS ANALYSIS
# ==========================================

# Calculate skewness before log transformation.
delivery_skew_before = train_imputed["delivery_time_min"].skew()
value_skew_before = train_imputed["order_value_inr"].skew()

# Log1p handles zero values safely.
delivery_log = np.log1p(train_imputed["delivery_time_min"])
value_log = np.log1p(train_imputed["order_value_inr"])

# Calculate skewness after log transformation.
delivery_skew_after = delivery_log.skew()
value_skew_after = value_log.skew()

print("\nSKEWNESS ANALYSIS:")
print("Delivery time skewness before:", delivery_skew_before)
print("Delivery time skewness after:", delivery_skew_after)
print("Order value skewness before:", value_skew_before)
print("Order value skewness after:", value_skew_after)



# ==========================================
# TOP 3 CORRELATIONS WITH DELIVERY TIME
# ==========================================

correlation_data = train_imputed.select_dtypes(include="number")

correlations = (
    correlation_data.corr()["delivery_time_min"]
    .drop("delivery_time_min")
    .dropna()
)

top_3_correlations = correlations.reindex(
    correlations.abs().sort_values(ascending=False).index
).head(3)

print("\nTOP 3 CORRELATIONS WITH DELIVERY TIME:")
print(top_3_correlations)



# ==========================================
# DATA QUALITY ASSESSMENT
# ==========================================

total_cells = train_imputed.shape[0] * train_imputed.shape[1]

# Accuracy: proportion of records passing basic validity checks.
valid_records = (
    (train_imputed["items"] >= 1)
    & (train_imputed["distance_km"] > 0)
    & train_imputed["order_ts"].notna()
    & (train_imputed["order_value_inr"] >= 0)
)

accuracy = valid_records.mean() * 100

# Completeness: proportion of non-missing cells.
completeness = (
    train_imputed.notna().sum().sum() / total_cells
) * 100

# Consistency: proportion of city values matching the allowed set.
allowed_cities = {
    "Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"
}

consistency = (
    train_imputed["city"].isin(allowed_cities).mean()
) * 100

# Timeliness: proportion of timestamps within the required period.
timeliness = (
    train_imputed["order_ts"].between(
        pd.Timestamp("2026-01-01"),
        pd.Timestamp("2026-04-30 23:59"),
    ).mean()
) * 100

quality_table = pd.DataFrame({
    "Metric": ["Accuracy", "Completeness", "Consistency", "Timeliness"],
    "Score_Percent": [
        accuracy,
        completeness,
        consistency,
        timeliness,
    ],
})

print("\nDATA QUALITY ASSESSMENT:")
print(quality_table.to_string(index=False))



# ==========================================
# HYPOTHESIS TESTING: NORMALITY
# ==========================================

from scipy.stats import shapiro

clear_sample = train_imputed.loc[
    train_imputed["weather"] == "clear",
    "delivery_time_min"
].sample(n=500, random_state=42)

rain_sample = train_imputed.loc[
    train_imputed["weather"] == "rain",
    "delivery_time_min"
].sample(n=500, random_state=42)

clear_stat, clear_p = shapiro(clear_sample)
rain_stat, rain_p = shapiro(rain_sample)

print("\nSHAPIRO-WILK NORMALITY TEST:")
print("Clear weather statistic:", clear_stat)
print("Clear weather p-value:", clear_p)
print("Rain weather statistic:", rain_stat)
print("Rain weather p-value:", rain_p)

alpha = 0.05

print("\nNORMALITY INTERPRETATION:")
print(
    "Clear weather:",
    "Normal distribution" if clear_p > alpha else "Not normally distributed"
)

print(
    "Rain weather:",
    "Normal distribution" if rain_p > alpha else "Not normally distributed"
)




# ==========================================
# HYPOTHESIS TEST: CLEAR VS RAIN
# ==========================================

from scipy.stats import mannwhitneyu

u_statistic, u_p_value = mannwhitneyu(
    clear_sample,
    rain_sample,
    alternative="two-sided"
)

print("\nMANN-WHITNEY U TEST:")
print("U statistic:", u_statistic)
print("P-value:", u_p_value)

if u_p_value < 0.05:
    print("Result: Significant difference in delivery times.")
else:
    print("Result: No significant difference in delivery times.")

print("Significance level: 0.05")




# ==========================================
# CITY-WISE NORMALITY TEST
# ==========================================

print("\nCITY-WISE SHAPIRO-WILK TEST:")

city_samples = {}

for city in cities:
    sample = train_imputed.loc[
        train_imputed["city"] == city,
        "delivery_time_min"
    ].sample(n=500, random_state=42)

    city_samples[city] = sample

    statistic, p_value = shapiro(sample)

    print(
        f"{city}: statistic={statistic:.6f}, "
        f"p-value={p_value:.10f}"
    )

    print(
        "Normal" if p_value > 0.05
        else "Not normally distributed"
    )




# ==========================================
# HYPOTHESIS TEST: FIVE CITIES
# ==========================================

from scipy.stats import kruskal

city_delivery_samples = [
    train_imputed.loc[
        train_imputed["city"] == city,
        "delivery_time_min"
    ]
    for city in cities
]

h_statistic, h_p_value = kruskal(*city_delivery_samples)

print("\nKRUSKAL-WALLIS TEST:")
print("H statistic:", h_statistic)
print("P-value:", h_p_value)

if h_p_value < 0.05:
    print("Result: Significant difference among city delivery times.")
else:
    print("Result: No significant difference among city delivery times.")

print("Significance level: 0.05")




# ==========================================
# CHI-SQUARE TEST: PAYMENT MODE VS CANCELLATION
# ==========================================

from scipy.stats import chi2_contingency

observed_table = pd.crosstab(
    train_imputed["payment_mode"],
    train_imputed["cancelled"]
)

chi2_stat, chi2_p, degrees_freedom, expected_values = (
    chi2_contingency(observed_table)
)

expected_table = pd.DataFrame(
    expected_values,
    index=observed_table.index,
    columns=observed_table.columns,
)

print("\nCHI-SQUARE TEST: PAYMENT MODE VS CANCELLATION")

print("\nOBSERVED FREQUENCIES:")
print(observed_table)

print("\nEXPECTED FREQUENCIES:")
print(expected_table.round(2))

print("\nCHI-SQUARE RESULTS:")
print("Chi-square statistic:", chi2_stat)
print("Degrees of freedom:", degrees_freedom)
print("P-value:", chi2_p)

if chi2_p < 0.05:
    print("Result: Significant association between payment mode and cancellation.")
else:
    print("Result: No significant association between payment mode and cancellation.")

print("Significance level: 0.05")




# ==========================================
# 95% CONFIDENCE INTERVAL FOR MEAN DELIVERY TIME
# ==========================================

delivery_times = train_imputed["delivery_time_min"]

sample_mean = delivery_times.mean()
sample_std = delivery_times.std(ddof=1)
sample_size = len(delivery_times)

margin_of_error = (
    1.96 * sample_std / np.sqrt(sample_size)
)

lower_ci = sample_mean - margin_of_error
upper_ci = sample_mean + margin_of_error

print("\n95% CONFIDENCE INTERVAL:")
print("Sample mean:", sample_mean)
print("Sample standard deviation:", sample_std)
print("Sample size:", sample_size)
print("Margin of error:", margin_of_error)
print("Lower limit:", lower_ci)
print("Upper limit:", upper_ci)

print(
    f"We are 95% confident that the population mean delivery "
    f"time lies between {lower_ci:.2f} and {upper_ci:.2f} minutes."
)




# Verify split.
assert len(train) == 9568
assert len(test) == 2392
assert set(train.index).isdisjoint(set(test.index))
train_rate = train["cancelled"].mean()
test_rate = test["cancelled"].mean()

assert abs(train_rate - test_rate) < 0.01

print("Training cancellation rate:", round(train_rate, 4))
print("Testing cancellation rate:", round(test_rate, 4))

print("Cleaned rows:", len(cleaned))
print("Training rows:", len(train))
print("Testing rows:", len(test))
print("Train/test split completed successfully.")



# ==========================================
# TYPE I AND TYPE II ERRORS
# ==========================================

print("\nTYPE I AND TYPE II ERRORS:")

print(
    "Type I Error: Rejecting a true null hypothesis. "
    "Example: Concluding that weather affects delivery time "
    "when there is actually no effect."
)

print(
    "Type II Error: Failing to reject a false null hypothesis. "
    "Example: Concluding that weather does not affect delivery time "
    "when an actual effect exists."
)


# ==========================================
# APPEND PART A ANALYSIS RESULTS TO AUDIT REPORT
# ==========================================

with open("reports/partA_data_audit.md", "a", encoding="utf-8") as report:

    report.write("""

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
""")

print("\\nPart A analysis results appended to audit report.")