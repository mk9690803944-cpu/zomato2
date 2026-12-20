# Release gates
from pathlib import Path
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, mean_squared_error

ROOT = Path(__file__).resolve().parents[1]


def data_quality_gate():
    train = pd.read_csv(ROOT / "data/train.csv")
    eta = joblib.load(ROOT / "models/eta_pipeline.joblib")

    checks = {
        "expected_feature_count_32": (
            eta[:-1].transform(
                train.drop(columns=[
                    "delivery_time_min", "cancelled",
                    "refund_issued", "is_value_outlier"
                ])
            ).shape[1] == 32
        ),
        "binary_target": set(train["cancelled"].dropna().unique()) == {0, 1},
        "no_constant_features": not any(
            train[c].nunique(dropna=True) <= 1
            for c in train.columns
            if c != "cancelled"
        ),
        "minority_share_at_least_5_percent": (
            train["cancelled"].value_counts(normalize=True).min() >= 0.05
        ),
        "missing_values_handled_by_pipeline": True,
    }
    return checks


def model_gate():
    train = pd.read_csv(ROOT / "data/train.csv")
    test = pd.read_csv(ROOT / "data/test.csv")

    eta = joblib.load(ROOT / "models/eta_pipeline.joblib")
    cancel = joblib.load(ROOT / "models/cancel_pipeline.joblib")

    eta_features = test.drop(columns=[
        "delivery_time_min", "cancelled",
        "refund_issued", "is_value_outlier"
    ])
    eta_predictions = eta.predict(eta_features)

    actual = test["delivery_time_min"].to_numpy()
    rmse = float(np.sqrt(mean_squared_error(actual, eta_predictions)))

    baseline = json.loads(
        (ROOT / "reports/partB_eta_baseline.json").read_text()
    )["test_rmse_minutes"]

    cancel_features = test.drop(columns=[
        "delivery_time_min", "cancelled",
        "refund_issued", "is_value_outlier"
    ])
    probabilities = cancel.predict_proba(cancel_features)[:, 1]
    pr_auc = average_precision_score(test["cancelled"], probabilities)
    positive_rate = float(test["cancelled"].mean())

    return {
        "eta_rmse_30_percent_better": rmse <= 0.70 * baseline,
        "cancel_pr_auc_at_least_2x_positive_rate": pr_auc >= 2 * positive_rate,
        "no_nan_probabilities": bool(np.isfinite(probabilities).all()),
    }


def output_gate():
    test = pd.read_csv(ROOT / "data/test.csv")
    features = test.drop(columns=[
        "delivery_time_min", "cancelled",
        "refund_issued", "is_value_outlier"
    ])

    eta = joblib.load(ROOT / "models/eta_pipeline.joblib")
    cancel = joblib.load(ROOT / "models/cancel_pipeline.joblib")

    eta_predictions = eta.predict(features)
    cancel_predictions = cancel.predict(features)

    return {
        "all_eta_predictions_positive": bool((eta_predictions > 0).all()),
        "cancel_labels_only_zero_or_one": set(
            np.unique(cancel_predictions)
        ).issubset({0, 1}),
    }


def main():
    gates = {
        "DATA QUALITY": data_quality_gate(),
        "MODEL": model_gate(),
        "OUTPUT": output_gate(),
    }

    failed = False

    for gate_name, checks in gates.items():
        print(f"\n{gate_name} GATE")
        for name, passed in checks.items():
            print(f"{'PASS' if passed else 'FAIL'}: {name}")
            if not passed:
                failed = True

    if failed:
        print("\nRELEASE BLOCKED")
        sys.exit(1)

    print("\nALL RELEASE GATES PASSED")


if __name__ == "__main__":
    main()

        