from pathlib import Path

import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer

from src.cleaning import clean_orders


PROJECT_ROOT = Path(__file__).resolve().parents[2]

ANOMALY_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
]


def build_anomaly_model():
    raw_orders = pd.read_csv(
        PROJECT_ROOT / "data" / "orders.csv",
        keep_default_na=False,
        na_values=[""],
    )

    orders = clean_orders(raw_orders)

    imputer = SimpleImputer(strategy="median")
    X = imputer.fit_transform(orders[ANOMALY_FEATURES])

    model = IsolationForest(
        contamination=0.01,
        random_state=42,
    )

    model.fit(X)

    return imputer, model


def detect_anomalies(orders, imputer, model):
    X = imputer.transform(orders[ANOMALY_FEATURES])

    predictions = model.predict(X)
    scores = model.decision_function(X)

    results = orders.copy()
    results["anomaly_flag"] = (predictions == -1).astype(int)
    results["anomaly_score"] = scores
    results["anomaly_status"] = results["anomaly_flag"].map({
        0: "Normal",
        1: "Anomaly",
    })

    return results
