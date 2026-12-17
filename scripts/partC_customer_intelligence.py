import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances


# ==========================================
# PART C — CUSTOMER SEGMENTATION
# ==========================================

customers = pd.read_csv("data/customers.csv")

features = [
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share",
]

X = customers[features].copy()

# Standardise features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# ==========================================
# DUNN INDEX
# ==========================================

def calculate_dunn_index(X, labels):
    distances = pairwise_distances(X)

    unique_clusters = np.unique(labels)

    # Maximum intra-cluster distance
    max_intra = 0

    for cluster in unique_clusters:
        cluster_points = distances[np.ix_(labels == cluster, labels == cluster)]

        if len(cluster_points) > 0:
            max_intra = max(max_intra, cluster_points.max())

    # Minimum inter-cluster distance
    min_inter = np.inf

    for i, cluster_a in enumerate(unique_clusters):
        for cluster_b in unique_clusters[i + 1:]:
            between = distances[np.ix_(labels == cluster_a, labels == cluster_b)]
            min_inter = min(min_inter, between.min())

    return min_inter / max_intra if max_intra > 0 else 0


# ==========================================
# TEST K = 2 TO 7
# ==========================================

results = []

for k in range(2, 8):

    model = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42,
    )

    labels = model.fit_predict(X_scaled)

    dunn = calculate_dunn_index(X_scaled, labels)

    results.append({
        "K": k,
        "WCSS": model.inertia_,
        "Dunn_Index": dunn,
    })

results_df = pd.DataFrame(results)

print("\nCUSTOMER SEGMENTATION RESULTS")
print(results_df.round(4).to_string(index=False))

# Save results
results_df.to_csv(
    "reports/partC_k_selection.csv",
    index=False,
)

print("\nSaved: reports/partC_k_selection.csv")



# ==========================================
# SEGMENT PROFILES AND PCA
# ==========================================

from sklearn.decomposition import PCA

BEST_K = 3

final_model = KMeans(
    n_clusters=BEST_K,
    n_init=10,
    random_state=42,
)

customers["segment"] = final_model.fit_predict(X_scaled)

# Segment profiles using original unscaled features
profile = customers.groupby("segment")[features].mean()

profile.insert(
    0,
    "customer_count",
    customers.groupby("segment").size(),
)

print("\nCUSTOMER SEGMENT PROFILES")
print(profile.round(3).to_string())

profile.to_csv("reports/partC_segment_profiles.csv")

# PCA on standardised features
pca = PCA()
X_pca = pca.fit_transform(X_scaled)

explained = pca.explained_variance_ratio_

print("\nPCA EXPLAINED VARIANCE")
for i, value in enumerate(explained, start=1):
    print(f"PC{i}: {value:.6f}")

cumulative = np.cumsum(explained)
components_95 = int(np.argmax(cumulative >= 0.95) + 1)

print("\nComponents needed for 95% variance:", components_95)
print("Total explained variance:", explained.sum())

# PCA coordinates of each cluster centroid
centroid_pca = pd.DataFrame(
    pca.transform(final_model.cluster_centers_),
    columns=["PC1", "PC2", "PC3", "PC4"],
)

centroid_pca.insert(0, "segment", range(BEST_K))

print("\nPCA CLUSTER CENTROIDS")
print(centroid_pca[["segment", "PC1", "PC2"]].round(4).to_string(index=False))

centroid_pca.to_csv(
    "reports/partC_pca_centroids.csv",
    index=False,
)

print("\nSaved segment profiles and PCA results.")

# ==========================================
# BUSINESS INTERPRETATION
# ==========================================

business_actions = {
    0: {
        "segment_name": "Late-Night Premium Customers",
        "action": "Offer late-night priority delivery and premium restaurant partnerships."
    },
    1: {
        "segment_name": "Low-Frequency Value Customers",
        "action": "Use first-order discounts and targeted reactivation offers."
    },
    2: {
        "segment_name": "Frequent Promotion Seekers",
        "action": "Offer personalised loyalty rewards and controlled promotional bundles."
    }
}

profile["segment_name"] = [
    business_actions[i]["segment_name"] for i in profile.index
]

profile["business_action"] = [
    business_actions[i]["action"] for i in profile.index
]

profile.to_csv("reports/partC_segment_profiles.csv")

# Save PCA explained variance
pca_report = pd.DataFrame({
    "component": ["PC1", "PC2", "PC3", "PC4"],
    "explained_variance_ratio": explained,
    "cumulative_variance": cumulative,
})

pca_report.to_csv(
    "reports/partC_pca_variance.csv",
    index=False,
)

print("\nBUSINESS SEGMENT INTERPRETATION")
print(profile[["segment_name", "business_action"]].to_string())

print("\nPCA variance report saved.")

# ==========================================
# ANOMALY DETECTION
# ==========================================

from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import precision_score, recall_score, f1_score

# Clean orders using Part A cleaning function
from src.cleaning import clean_orders

raw_orders = pd.read_csv(
    "data/orders.csv",
    keep_default_na=False,
    na_values=[""],
)

cleaned_orders = clean_orders(raw_orders)

# Combine cleaned orders and impute numeric missing values
anomaly_data = cleaned_orders.copy()

anomaly_features = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
]

imputer = SimpleImputer(strategy="median")
X_anomaly = imputer.fit_transform(anomaly_data[anomaly_features])

# Ground truth
truth_ids = set(
    pd.read_csv("data/anomaly_truth.csv")["order_id"]
)

y_true = anomaly_data["order_id"].isin(truth_ids).astype(int)

# Z-score method
values = anomaly_data["order_value_inr"]
z_scores = (values - values.mean()) / values.std()
z_flags = (z_scores.abs() > 3).astype(int)

# IQR method
q1 = values.quantile(0.25)
q3 = values.quantile(0.75)
iqr = q3 - q1

iqr_flags = (
    (values < q1 - 1.5 * iqr)
    | (values > q3 + 1.5 * iqr)
).astype(int)

# Isolation Forest
iso = IsolationForest(
    contamination=0.01,
    random_state=42,
)

iso_flags = (iso.fit_predict(X_anomaly) == -1).astype(int)

# Evaluation
methods = {
    "Z-score": z_flags,
    "IQR": iqr_flags,
    "Isolation Forest": iso_flags,
}

anomaly_results = []

for name, predictions in methods.items():
    anomaly_results.append({
        "method": name,
        "flagged_count": int(predictions.sum()),
        "TP": int(((predictions == 1) & (y_true == 1)).sum()),
        "precision": precision_score(y_true, predictions, zero_division=0),
        "recall": recall_score(y_true, predictions, zero_division=0),
        "F1": f1_score(y_true, predictions, zero_division=0),
    })

anomaly_report = pd.DataFrame(anomaly_results)

print("\nANOMALY DETECTION RESULTS")
print(anomaly_report.round(4).to_string(index=False))

anomaly_report.to_csv(
    "reports/partC_anomaly_comparison.csv",
    index=False,
)

print("\nSaved: reports/partC_anomaly_comparison.csv")


# ==========================================
# ISOLATION FOREST SENSITIVITY
# ==========================================

sensitivity_results = []

for contamination in [0.005, 0.01, 0.02]:

    model = IsolationForest(
        contamination=contamination,
        random_state=42,
    )

    predictions = (model.fit_predict(X_anomaly) == -1).astype(int)

    sensitivity_results.append({
        "contamination": contamination,
        "flagged_count": int(predictions.sum()),
        "TP": int(((predictions == 1) & (y_true == 1)).sum()),
        "precision": precision_score(y_true, predictions, zero_division=0),
        "recall": recall_score(y_true, predictions, zero_division=0),
        "F1": f1_score(y_true, predictions, zero_division=0),
    })

sensitivity_df = pd.DataFrame(sensitivity_results)

print("\nISOLATION FOREST SENSITIVITY")
print(sensitivity_df.round(4).to_string(index=False))

sensitivity_df.to_csv(
    "reports/partC_anomaly_sensitivity.csv",
    index=False,
)

print("\nSaved: reports/partC_anomaly_sensitivity.csv")




# ==========================================
# ITEM-BASED COLLABORATIVE FILTERING
# ==========================================

from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import mean_squared_error

ratings = pd.read_csv("data/interactions.csv")

# 80/20 train-test split
train = ratings.sample(frac=0.8, random_state=42)
test = ratings.drop(train.index)

print("\nCOLLABORATIVE FILTERING")
print("Training ratings:", len(train))
print("Testing ratings:", len(test))


# ==========================================
# USER MEAN-CENTRING AND ITEM SIMILARITY
# ==========================================

# Create user-item training matrix
train_matrix = train.pivot(
    index="user_id",
    columns="restaurant_id",
    values="rating",
)

# Calculate each user's mean rating using training data only
user_means = train_matrix.mean(axis=1)

# Calculate global training mean
global_mean = train["rating"].mean()

# Mean-centre ratings
centered_matrix = train_matrix.sub(user_means, axis=0)

# Replace unrated restaurant entries with zero
centered_matrix = centered_matrix.fillna(0)

# Calculate item-item cosine similarity
item_similarity = cosine_similarity(centered_matrix.T)

item_similarity_df = pd.DataFrame(
    item_similarity,
    index=centered_matrix.columns,
    columns=centered_matrix.columns,
)

print("\nUSER MEAN-CENTRING")
print("Users in training matrix:", len(user_means))
print("Restaurants in training matrix:", len(train_matrix.columns))
print("Global training mean:", round(global_mean, 4))

print("\nITEM SIMILARITY MATRIX")
print("Shape:", item_similarity_df.shape)
print("Similarity calculation completed successfully.")




# ==========================================
# ITEM-BASED PREDICTION FUNCTION
# ==========================================

def predict_rating(user_id, restaurant_id):

    if user_id not in user_means.index:
        return global_mean

    user_mean = user_means.loc[user_id]

    if restaurant_id not in item_similarity_df.columns:
        return user_mean

    user_ratings = train_matrix.loc[user_id].dropna()

    similarities = item_similarity_df.loc[
        restaurant_id,
        user_ratings.index
    ]

    # Exclude the target restaurant itself
    similarities = similarities.drop(
        labels=[restaurant_id],
        errors="ignore"
    )

    # Keep only positive similarities
    similarities = similarities[similarities > 0]

    if similarities.empty:
        return user_mean

    ratings_centered = user_ratings[similarities.index] - user_mean

    prediction = user_mean + (
        (similarities * ratings_centered).sum()
        / similarities.abs().sum()
    )

    return float(np.clip(prediction, 1, 5))


# ==========================================
# RMSE EVALUATION
# ==========================================

test_predictions = []

for row in test.itertuples(index=False):

    prediction = predict_rating(
        row.user_id,
        row.restaurant_id
    )

    test_predictions.append(prediction)

global_predictions = np.full(
    len(test),
    global_mean
)

global_rmse = np.sqrt(
    mean_squared_error(test["rating"], global_predictions)
)

item_rmse = np.sqrt(
    mean_squared_error(test["rating"], test_predictions)
)

print("\nCOLLABORATIVE FILTERING RMSE")
print("Global Mean RMSE:", round(global_rmse, 4))
print("Item-Based RMSE:", round(item_rmse, 4))



# ==========================================
# FINAL MODEL — REFIT ALL RATINGS
# ==========================================

full_matrix = ratings.pivot(
    index="user_id",
    columns="restaurant_id",
    values="rating",
)

full_user_means = full_matrix.mean(axis=1)
full_global_mean = ratings["rating"].mean()

full_centered = full_matrix.sub(
    full_user_means,
    axis=0
).fillna(0)

full_similarity = cosine_similarity(full_centered.T)

full_similarity_df = pd.DataFrame(
    full_similarity,
    index=full_centered.columns,
    columns=full_centered.columns,
)


# ==========================================
# TOP 5 RECOMMENDATIONS
# ==========================================

def recommend_restaurants(user_id, top_n=5):

    if user_id not in full_matrix.index:
        return []

    user_ratings = full_matrix.loc[user_id].dropna()
    user_mean = full_user_means.loc[user_id]

    candidates = [
        restaurant_id
        for restaurant_id in full_matrix.columns
        if restaurant_id not in user_ratings.index
    ]

    recommendations = []

    for restaurant_id in candidates:

        similarities = full_similarity_df.loc[
            restaurant_id,
            user_ratings.index
        ]

        similarities = similarities[similarities > 0]

        if similarities.empty:
            prediction = user_mean
        else:
            centered_ratings = (
                user_ratings[similarities.index] - user_mean
            )

            prediction = user_mean + (
                (similarities * centered_ratings).sum()
                / similarities.abs().sum()
            )

        prediction = float(np.clip(prediction, 1, 5))

        recommendations.append({
            "restaurant_id": restaurant_id,
            "predicted_rating": round(prediction, 6),
        })

    recommendations.sort(
        key=lambda x: (
            -x["predicted_rating"],
            x["restaurant_id"]
        )
    )

    return recommendations[:top_n]


print("\nTOP 5 RESTAURANT RECOMMENDATIONS")

for user_id in [1, 2, 3]:

    print(f"\nUser {user_id}")

    for recommendation in recommend_restaurants(user_id):
        print(recommendation)