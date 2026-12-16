
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import Lasso
from sklearn.metrics import (
    root_mean_squared_error,
    mean_absolute_error,
    r2_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.features import build_features
from src.eta_preprocessing import build_preprocessor


ROOT = Path(__file__).resolve().parents[1]

TRAIN_FILE = ROOT / "data" / "train.csv"
TEST_FILE = ROOT / "data" / "test.csv"

MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
EXPERIMENT_FILE = ROOT / "experiments" / "experiment_log.csv"

TARGET = "delivery_time_min"
RANDOM_STATE = 42
LASSO_ALPHA = 0.0215443469


def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def make_pipeline(freq_counts):
    return Pipeline([
        (
            "features",
            FunctionTransformer(
                build_features,
                kw_args={"freq_counts": freq_counts},
                validate=False,
            ),
        ),
        ("preprocessor", build_preprocessor(drop_first=True)),
        (
            "model",
            Lasso(
                alpha=LASSO_ALPHA,
                max_iter=20000,
            ),
        ),
    ])


def calculate_metrics(y_true, predictions):
    return {
        "rmse": float(root_mean_squared_error(y_true, predictions)),
        "mae": float(mean_absolute_error(y_true, predictions)),
        "r2": float(r2_score(y_true, predictions)),
    }


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("FINAL ETA MODEL EVALUATION")
    print("--------------------------")

    # 1. Load training data.
    train = pd.read_csv(TRAIN_FILE)

    X_train = train.drop(columns=[TARGET])
    y_train = train[TARGET]

    # Restaurant frequencies are calculated only from training data.
    freq_counts = X_train["restaurant_id"].value_counts().to_dict()

    # 2. Train final selected model on all training rows.
    final_pipeline = make_pipeline(freq_counts)

    print("Training final Lasso pipeline...")
    final_pipeline.fit(X_train, y_train)

    # 3. Save final pipeline before test evaluation.
    model_path = MODEL_DIR / "eta_pipeline.joblib"
    joblib.dump(final_pipeline, model_path, compress=3)

    model_size_mb = model_path.stat().st_size / (1024 * 1024)
    model_hash = sha256_file(model_path)

    print("\nMODEL SAVED")
    print("Path:", model_path.relative_to(ROOT))
    print("Size MB:", round(model_size_mb, 3))
    print("SHA-256:", model_hash)

    if model_size_mb >= 25:
        raise RuntimeError("Saved model exceeds the 25 MB assignment limit.")

    # 4. Load test data and evaluate exactly once.
    test = pd.read_csv(TEST_FILE)

    X_test = test.drop(columns=[TARGET])
    y_test = test[TARGET]

    print("\nEvaluating the untouched test set once...")
    test_predictions = final_pipeline.predict(X_test)

    overall = calculate_metrics(y_test, test_predictions)

    residuals = y_test.to_numpy() - test_predictions

    residual_mean = float(np.mean(residuals))
    residual_std = float(np.std(residuals, ddof=1))

    print("\nFINAL TEST METRICS")
    print("------------------")
    print("Test rows:", len(test))
    print("RMSE:", round(overall["rmse"], 4), "minutes")
    print("MAE:", round(overall["mae"], 4), "minutes")
    print("R2:", round(overall["r2"], 4))
    print("Residual mean:", round(residual_mean, 4))
    print("Residual standard deviation:", round(residual_std, 4))

    # 5. City-wise residual analysis.
    city_results = []

    city_values = test["city"].fillna("Unknown")

    for city in sorted(city_values.unique()):
        mask = city_values.to_numpy() == city

        city_metrics = calculate_metrics(
            y_test.to_numpy()[mask],
            test_predictions[mask],
        )

        city_results.append({
            "city": city,
            "rows": int(mask.sum()),
            "rmse": city_metrics["rmse"],
            "mae": city_metrics["mae"],
            "r2": city_metrics["r2"],
            "residual_mean": float(np.mean(residuals[mask])),
            "residual_std": float(
                np.std(residuals[mask], ddof=1)
            ) if mask.sum() > 1 else 0.0,
        })

    city_df = pd.DataFrame(city_results)
    city_df.to_csv(
        REPORT_DIR / "partB_eta_city_residuals.csv",
        index=False,
    )

    print("\nCITY-WISE TEST RESULTS")
    print(city_df.to_string(index=False))

    # 6. Distance-band residual analysis.
    distance = test["distance_km"]

    distance_band = pd.cut(
        distance,
        bins=[-np.inf, 2, 5, 8, np.inf],
        labels=["short", "medium", "long", "very_long"],
    )

    distance_results = []

    for band in ["short", "medium", "long", "very_long"]:
        mask = distance_band.astype(object).to_numpy() == band

        if mask.sum() == 0:
            continue

        metrics = calculate_metrics(
            y_test.to_numpy()[mask],
            test_predictions[mask],
        )

        distance_results.append({
            "distance_band": band,
            "rows": int(mask.sum()),
            "rmse": metrics["rmse"],
            "mae": metrics["mae"],
            "residual_mean": float(np.mean(residuals[mask])),
            "residual_std": float(
                np.std(residuals[mask], ddof=1)
            ) if mask.sum() > 1 else 0.0,
        })

    missing_mask = distance.isna().to_numpy()

    if missing_mask.sum() > 0:
        missing_metrics = calculate_metrics(
            y_test.to_numpy()[missing_mask],
            test_predictions[missing_mask],
        )

        distance_results.append({
            "distance_band": "missing_distance",
            "rows": int(missing_mask.sum()),
            "rmse": missing_metrics["rmse"],
            "mae": missing_metrics["mae"],
            "residual_mean": float(np.mean(residuals[missing_mask])),
            "residual_std": float(
                np.std(residuals[missing_mask], ddof=1)
            ) if missing_mask.sum() > 1 else 0.0,
        })

    distance_df = pd.DataFrame(distance_results)

    distance_df.to_csv(
        REPORT_DIR / "partB_eta_distance_residuals.csv",
        index=False,
    )

    print("\nDISTANCE-BAND TEST RESULTS")
    print(distance_df.to_string(index=False))

    # 7. Save five example predictions.
    sample_predictions = pd.DataFrame({
        "actual_delivery_time_min": y_test.iloc[:5].to_numpy(),
        "predicted_delivery_time_min": test_predictions[:5],
        "residual_min": residuals[:5],
    })

    sample_predictions.to_csv(
        REPORT_DIR / "partB_eta_five_test_predictions.csv",
        index=False,
    )

    print("\nFIVE TEST PREDICTIONS")
    print(sample_predictions.to_string(index=False))

    # 8. Update experiment log with exactly one FINAL row.
    experiments = pd.read_csv(EXPERIMENT_FILE)

    if "run_id" not in experiments.columns:
        raise ValueError("Experiment log is missing run_id.")

    if (experiments["run_id"].astype(str) == "FINAL").any():
        raise RuntimeError(
            "A FINAL row already exists. Refusing to evaluate or append again."
        )

    data_hash = sha256_file(TRAIN_FILE)

    final_row = {
        "run_id": "FINAL",
        "model": "Lasso",
        "data_version": data_hash,
        "params_json": json.dumps({
            "alpha": LASSO_ALPHA,
            "max_iter": 20000,
            "random_state": RANDOM_STATE,
        }),
        "cv_rmse_mean": np.nan,
        "cv_rmse_std": np.nan,
        "val_rmse": float(
    json.load(open(REPORT_DIR / "partB_eta_model_selection.json"))[
        "selected_validation_rmse"
    ]
     ),
        "test_rmse": overall["rmse"],
        "test_mae": overall["mae"],
        "test_r2": overall["r2"],
        "notes": (
            "Selected by lowest validation RMSE. "
            "Refitted on all training data. "
            "Test evaluated once after model selection."
        ),
    }

    experiments = pd.concat(
        [experiments, pd.DataFrame([final_row])],
        ignore_index=True,
    )

    experiments.to_csv(EXPERIMENT_FILE, index=False)

    # 9. Save final evaluation summary.
    summary = {
        "selected_model": "Lasso",
        "selection_rule": "Lowest validation RMSE",
        "validation_rmse": float(
    json.load(open(REPORT_DIR / "partB_eta_model_selection.json"))[
        "selected_validation_rmse"
    ]
    ),
        "test_rows": int(len(test)),
        "test_rmse": overall["rmse"],
        "test_mae": overall["mae"],
        "test_r2": overall["r2"],
        "residual_mean": residual_mean,
        "residual_std": residual_std,
        "model_path": "models/eta_pipeline.joblib",
        "model_size_mb": model_size_mb,
        "model_sha256": model_hash,
        "training_data_sha256": data_hash,
        "missing_distance_rows": int(missing_mask.sum()),
    }

    with open(
        REPORT_DIR / "partB_eta_final_results.json",
        "w",
    ) as file:
        json.dump(summary, file, indent=4)

    print("\nFINAL EXPERIMENT LOG ROW ADDED")
    print("Experiment rows:", len(experiments))
    print("FINAL rows:", (experiments["run_id"] == "FINAL").sum())

    print("\nFINAL ETA EVALUATION COMPLETED.")


if __name__ == "__main__":
    main()
