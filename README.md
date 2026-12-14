# Zomato Food Delivery Data Analysis and Machine Learning

## Project Overview

This project analyzes Zomato-style food delivery data to understand delivery performance, cancellations, restaurant operations, customer behavior, and factors affecting delivery time.

## Dataset Files

The project uses three datasets:

- `data/orders.csv` — Food delivery order records.
- `data/restaurants.csv` — Restaurant information.
- `data/customers.csv` — Customer information.

## Data Dictionary

### 1. Orders Dataset

| Column | Description |
|---|---|
| order_id | Unique order identifier |
| customer_id | Customer identifier |
| restaurant_id | Restaurant identifier |
| order_ts | Date and time when the order was placed |
| city | City where the order was placed |
| items | Number of items in the order |
| order_value_inr | Order value in Indian rupees |
| distance_km | Delivery distance in kilometers |
| prep_time_min | Restaurant food preparation time in minutes |
| rider_load | Rider workload |
| weather | Weather conditions during delivery |
| payment_mode | Payment method used |
| promo_used | Indicates whether a promotion was used |
| delivery_time_min | Total delivery time in minutes |
| cancelled | Indicates whether the order was cancelled |
| refund_issued | Indicates whether a refund was issued |

### 2. Restaurants Dataset

| Column | Description |
|---|---|
| restaurant_id | Unique restaurant identifier |
| cuisine | Restaurant cuisine category |
| rating | Restaurant rating |
| avg_prep_min | Average food preparation time in minutes |
| price_tier | Restaurant price category |

### 3. Customers Dataset

| Column | Description |
|---|---|
| customer_id | Unique customer identifier |
| city | Customer's registered city |
| monthly_orders | Number of orders placed per month |
| avg_order_value_inr | Average customer order value in INR |
| promo_share | Share of orders using promotions |
| late_night_share | Share of orders placed late at night |

## Part A — Data Cleaning and Statistical Audit

Part A includes:

1. Data inspection and cleaning.
2. Duplicate removal and string standardization.
3. Data type conversion.
4. Removal of impossible values.
5. Stratified 80/20 training and testing split.
6. IQR-based outlier detection.
7. Missing value imputation using training data statistics.
8. Restaurant and customer data merging.
9. City and weather analysis.
10. NumPy and Pandas validation.
11. Exploratory data analysis.
12. Statistical hypothesis testing.
13. 95% confidence interval calculation.

## Generated Files

- `data/train.csv` — Training dataset.
- `data/test.csv` — Testing dataset.
- `data/train_imputed.csv` — Imputed training dataset.
- `data/test_imputed.csv` — Imputed testing dataset.
- `data/train_merged.csv` — Merged training dataset.
- `reports/partA_data_audit.md` — Data cleaning and statistical audit report.
- `reports/city_weather_summary.csv` — City and weather summary.
- `reports/city_delay_summary.csv` — City-wise delivery delay summary.

## Reproducibility

Run Part A using:

```bash
python scripts/partA_clean_and_audit.py
```