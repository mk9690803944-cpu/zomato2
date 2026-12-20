from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURES = [
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share",
]

BUSINESS_ACTIONS = {
    0: {
        "segment_name": "Late-Night Premium Customers",
        "business_action": "Offer late-night priority delivery and premium restaurant partnerships.",
    },
    1: {
        "segment_name": "Low-Frequency Value Customers",
        "business_action": "Use first-order discounts and targeted reactivation offers.",
    },
    2: {
        "segment_name": "Frequent Promotion Seekers",
        "business_action": "Offer personalised loyalty rewards and controlled promotional bundles.",
    },
}


def build_segmentation_model():
    customers = pd.read_csv(
        PROJECT_ROOT / "data" / "customers.csv"
    )

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(customers[FEATURES])

    model = KMeans(
        n_clusters=3,
        n_init=10,
        random_state=42,
    )

    customers["segment"] = model.fit_predict(X_scaled)

    customers["segment_name"] = customers["segment"].map(
        lambda x: BUSINESS_ACTIONS[x]["segment_name"]
    )

    customers["business_action"] = customers["segment"].map(
        lambda x: BUSINESS_ACTIONS[x]["business_action"]
    )

    return customers, scaler, model


def predict_customer_segment(customer_data, scaler, model):
    X = customer_data[FEATURES]
    X_scaled = scaler.transform(X)

    return model.predict(X_scaled)
