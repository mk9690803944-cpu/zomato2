# Part C — Customer Intelligence

## 1. Customer Segmentation

K-Means was evaluated for K=2 to K=7 using WCSS and Dunn Index.

K=3 was selected because it achieved the highest Dunn Index (0.3342) and a substantial reduction in WCSS compared with K=2.

### Segment Profiles

| Segment | Customers | Monthly Orders | Average Order Value | Promo Share | Late-Night Share |
|---|---:|---:|---:|---:|---:|
| 0 | 338 | 5.076 | 647.268 | 0.150 | 0.402 |
| 1 | 842 | 3.063 | 280.618 | 0.101 | 0.054 |
| 2 | 620 | 9.008 | 421.314 | 0.451 | 0.097 |

### Business Actions

- Segment 0 — Late-Night Premium Customers: Offer late-night priority delivery and premium restaurant partnerships.
- Segment 1 — Low-Frequency Value Customers: Use first-order discounts and targeted reactivation offers.
- Segment 2 — Frequent Promotion Seekers: Offer personalised loyalty rewards and controlled promotional bundles.

## 2. PCA Analysis

| Component | Explained Variance |
|---|---:|
| PC1 | 0.534105 |
| PC2 | 0.404573 |
| PC3 | 0.033699 |
| PC4 | 0.027622 |

Three principal components are required to explain at least 95% of the variance.

PCA reduces dimensionality while preserving as much variance as possible. However, it may lose information, and the transformed components can be harder to interpret than the original features.

## 3. Anomaly Detection

| Method | Flagged | TP | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Z-score | 120 | 120 | 1.0000 | 1.000 | 1.0000 |
| IQR | 156 | 120 | 0.7692 | 1.000 | 0.8696 |
| Isolation Forest | 120 | 117 | 0.9750 | 0.975 | 0.9750 |

### Isolation Forest Sensitivity

| Contamination | Flagged | TP | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| 0.005 | 60 | 60 | 1.000 | 0.500 | 0.6667 |
| 0.010 | 120 | 117 | 0.975 | 0.975 | 0.9750 |
| 0.020 | 240 | 120 | 0.500 | 1.000 | 0.6667 |

### Deployment Recommendation

Isolation Forest with 1% contamination is recommended because it provides a strong balance between precision and recall, achieving an F1 score of 0.975. The order-value skewness is 10.4566, indicating a highly right-skewed distribution. Z-score detection can be unreliable under strong skew because extreme observations influence the mean and standard deviation, potentially masking anomalies. Although Z-score achieved perfect results on this dataset, that performance may not generalise to future data.

## 4. Item-Based Collaborative Filtering

The interaction dataset contains:

- Users: 2,996
- Restaurants: 80
- Ratings: 19,694
- Matrix sparsity: 91.7832%
- Duplicate user-restaurant pairs: 0

An 80/20 train-test split was performed using random_state=42. User ratings were mean-centred using training data only. Item-item cosine similarity was calculated using the training matrix.

### RMSE Comparison

| Model | RMSE |
|---|---:|
| Global Mean Baseline | 1.1938 |
| Item-Based Collaborative Filtering | 1.0162 |

Item-based collaborative filtering outperformed the global mean baseline.

### Recommendation Method

The system recommends restaurants not previously rated by a user. Predictions use the user's mean rating and similarity-weighted deviations from that mean. Only positive similarities are used. If no positive neighbours are available, the user's mean rating is returned. Recommendations are sorted by predicted rating, with smaller restaurant IDs breaking ties.

### Top 5 Recommendations

**User 1:** 71, 58, 56, 46, 6

**User 2:** 42, 68, 10, 8, 59

**User 3:** 1, 11, 12, 13, 14