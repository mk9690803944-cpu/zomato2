from pathlib import Path

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_prediction_models():
    eta_model = joblib.load(
        PROJECT_ROOT / "models" / "eta_pipeline.joblib"
    )

    cancel_model = joblib.load(
        PROJECT_ROOT / "models" / "cancel_pipeline.joblib"
    )

    return eta_model, cancel_model


def predict_eta(order_data, eta_model):
    return float(eta_model.predict(order_data)[0])


def predict_cancellation(order_data, cancel_model):
    probability = float(cancel_model.predict_proba(order_data)[0, 1])

    threshold = 0.11

    return {
        "probability": probability,
        "threshold": threshold,
        "high_risk": probability >= threshold,
    }
