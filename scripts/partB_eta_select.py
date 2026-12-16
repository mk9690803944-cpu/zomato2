
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import Lasso, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score

from xgboost import XGBRegressor

from src.features import build_features
from src.eta_preprocessing import build_preprocessor


ROOT = Path(__file__).resolve().parents[1]
TRAIN_FILE = ROOT / "data" / "train.csv"
OUTPUT_DIR = ROOT / "reports"
TARGET = "delivery_time_min"
RANDOM_STATE = 42


def make_pipeline(model, freq_counts):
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
        ("model", model),
    ])


def evaluate(model, X_val, y_val):
    predictions = model.predict(X_val)

    return {
        "validation_rmse": float(
            root_mean_squared_error(y_val, predictions)
        ),
        "validation_mae": float(
            mean_absolute_error(y_val, predictions)
        ),
        "validation_r2": float(
            r2_score(y_val, predictions)
        ),
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(TRAIN_FILE)

    X = train.drop(columns=[TARGET])
    y = train[TARGET]


    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
    )
    freq_counts = X_train["restaurant_id"].value_counts().to_dict()


    candidates = {
        "Lasso": Lasso(alpha=0.0215443469, max_iter=20000),
        "Ridge": Ridge(alpha=10.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=300,
            max_depth=18,
            min_samples_leaf=2,
            max_features=0.8,
            bootstrap=True,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=174,
            max_depth=6,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
    }

    results = []

    print("FINAL ETA CANDIDATE COMPARISON")
    print("-----------------------------")
    print("Training rows:", len(X_train))
    print("Validation rows:", len(X_val))

    for name, estimator in candidates.items():
        print(f"\nTraining {name}...")

        model = make_pipeline(estimator, freq_counts)

        model.fit(X_train, y_train)

        metrics = evaluate(model, X_val, y_val)

        results.append({
            "model": name,
            **metrics,
        })

        print("Validation RMSE:", round(metrics["validation_rmse"], 4))
        print("Validation MAE:", round(metrics["validation_mae"], 4))
        print("Validation R2:", round(metrics["validation_r2"], 4))

    results_df = pd.DataFrame(results).sort_values(
        "validation_rmse"
    )

    results_df.to_csv(
        OUTPUT_DIR / "partB_eta_model_comparison.csv",
        index=False,
    )

    best_model = results_df.iloc[0]

    summary = {
        "selection_rule": "Lowest validation RMSE",
        "selected_model": str(best_model["model"]),
        "selected_validation_rmse": float(
            best_model["validation_rmse"]
        ),
        "selected_validation_mae": float(
            best_model["validation_mae"]
        ),
        "selected_validation_r2": float(
            best_model["validation_r2"]
        ),
        "test_set_used_for_selection": False,
    }

    with open(
        OUTPUT_DIR / "partB_eta_model_selection.json",
        "w",
    ) as file:
        json.dump(summary, file, indent=4)

    print("\nMODEL COMPARISON")
    print("----------------")
    print(results_df.to_string(index=False))

    print("\nSELECTED MODEL:", summary["selected_model"])
    print("Selection based on validation RMSE only.")

    print("\nSaved:")
    print("reports/partB_eta_model_comparison.csv")
    print("reports/partB_eta_model_selection.json")


if __name__ == "__main__":
    main()
