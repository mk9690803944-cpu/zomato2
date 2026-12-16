
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import randint, uniform

from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import (
    train_test_split,
    KFold,
    GridSearchCV,
    RandomizedSearchCV,
)
from sklearn.metrics import root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.features import build_features
from src.eta_preprocessing import build_preprocessor


ROOT = Path(__file__).resolve().parents[1]
TRAIN_FILE = ROOT / "data" / "train.csv"
OUTPUT_DIR = ROOT / "experiments"
TARGET = "delivery_time_min"
RANDOM_STATE = 42


def make_eta_pipeline(model, freq_counts):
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


def calculate_hash(file_path):
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(TRAIN_FILE)

    X = train.drop(columns=[TARGET])
    y = train[TARGET]

    # Training-only restaurant frequency counts
    freq_counts = train["restaurant_id"].value_counts().to_dict()

    # Same 80/20 split as the advanced ETA experiment
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
    )

    # Same five-fold CV protocol
    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    data_hash = calculate_hash(TRAIN_FILE)

    experiment_rows = []

    print("TASK 6: ETA MODEL EXPERIMENTS")
    print("----------------------------")
    print("Training rows:", len(X_train))
    print("Validation rows:", len(X_val))
    print("SHA-256:", data_hash)

    # ------------------------------------------------
    # EXPERIMENT 1: EXHAUSTIVE GRID SEARCH - RIDGE
    # ------------------------------------------------

    print("\nGRID SEARCH: RIDGE REGRESSION")
    print("----------------------------")

    ridge_pipeline = make_eta_pipeline(
        Ridge(),
        freq_counts,
    )

    ridge_grid = {
        "model__alpha": [
            0.01, 0.1, 1, 5, 10, 25, 50, 100
        ]
    }

    ridge_search = GridSearchCV(
        estimator=ridge_pipeline,
        param_grid=ridge_grid,
        scoring="neg_root_mean_squared_error",
        cv=cv,
        n_jobs=-1,
        refit=False,
        return_train_score=False,
    )

    ridge_search.fit(X_train, y_train)

    for index, row in enumerate(ridge_search.cv_results_["params"]):

        model = make_eta_pipeline(
            Ridge(alpha=row["model__alpha"]),
            freq_counts,
        )

        model.fit(X_train, y_train)

        val_predictions = model.predict(X_val)

        val_rmse = root_mean_squared_error(
            y_val,
            val_predictions,
        )

        experiment_rows.append({
            "run_id": f"RIDGE_{index + 1:02d}",
            "model": "Ridge",
            "data_version": data_hash,
            "params_json": json.dumps(row, sort_keys=True),
            "cv_rmse_mean": -float(
                ridge_search.cv_results_["mean_test_score"][index]
            ),
            "cv_rmse_std": float(
                ridge_search.cv_results_["std_test_score"][index]
            ),
            "val_rmse": float(val_rmse),
            "test_rmse": None,
            "test_mae": None,
            "test_r2": None,
            "notes": "Exhaustive GridSearchCV; validation on shared 80/20 split",
        })

        print(
            f"Ridge {index + 1}/8 | "
            f"CV RMSE: {experiment_rows[-1]['cv_rmse_mean']:.4f} | "
            f"Validation RMSE: {val_rmse:.4f}"
        )

    # ------------------------------------------------
    # EXPERIMENT 2: RANDOMIZED SEARCH - RANDOM FOREST
    # ------------------------------------------------

    print("\nRANDOMIZED SEARCH: RANDOM FOREST")
    print("--------------------------------")

    rf_pipeline = make_eta_pipeline(
        RandomForestRegressor(
            bootstrap=True,
            n_jobs=1,
            random_state=RANDOM_STATE,
        ),
        freq_counts,
    )

    rf_distributions = {
        "model__n_estimators": randint(100, 401),
        "model__max_depth": [8, 12, 16, 20, None],
        "model__min_samples_split": randint(2, 11),
        "model__min_samples_leaf": randint(1, 5),
        "model__max_features": uniform(0.5, 0.5),
    }

    rf_search = RandomizedSearchCV(
        estimator=rf_pipeline,
        param_distributions=rf_distributions,
        n_iter=20,
        scoring="neg_root_mean_squared_error",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        refit=False,
        return_train_score=False,
    )

    rf_search.fit(X_train, y_train)

    for index, params in enumerate(rf_search.cv_results_["params"]):

        model = make_eta_pipeline(
            RandomForestRegressor(
                bootstrap=True,
                n_jobs=-1,
                random_state=RANDOM_STATE,
                **{
                    key.replace("model__", ""): value
                    for key, value in params.items()
                },
            ),
            freq_counts,
        )

        model.fit(X_train, y_train)

        val_predictions = model.predict(X_val)

        val_rmse = root_mean_squared_error(
            y_val,
            val_predictions,
        )

        experiment_rows.append({
            "run_id": f"RF_{index + 1:02d}",
            "model": "RandomForest",
            "data_version": data_hash,
            "params_json": json.dumps(params, sort_keys=True),
            "cv_rmse_mean": -float(
                rf_search.cv_results_["mean_test_score"][index]
            ),
            "cv_rmse_std": float(
                rf_search.cv_results_["std_test_score"][index]
            ),
            "val_rmse": float(val_rmse),
            "test_rmse": None,
            "test_mae": None,
            "test_r2": None,
            "notes": "RandomizedSearchCV; validation on shared 80/20 split",
        })

        print(
            f"Random Forest {index + 1}/20 | "
            f"CV RMSE: {experiment_rows[-1]['cv_rmse_mean']:.4f} | "
            f"Validation RMSE: {val_rmse:.4f}"
        )

    # ------------------------------------------------
    # SAVE EXPERIMENT LOG
    # ------------------------------------------------

    columns = [
        "run_id",
        "model",
        "data_version",
        "params_json",
        "cv_rmse_mean",
        "cv_rmse_std",
        "val_rmse",
        "test_rmse",
        "test_mae",
        "test_r2",
        "notes",
    ]

    experiment_log = pd.DataFrame(
        experiment_rows,
        columns=columns,
    )

    output_file = OUTPUT_DIR / "experiment_log.csv"

    experiment_log.to_csv(
        output_file,
        index=False,
    )

    print("\nEXPERIMENT LOG SAVED")
    print("--------------------")
    print("Total experiments:", len(experiment_log))
    print("Ridge experiments:", len(
        experiment_log[experiment_log["model"] == "Ridge"]
    ))
    print("Random Forest experiments:", len(
        experiment_log[experiment_log["model"] == "RandomForest"]
    ))
    print("Test metrics populated:", int(
        experiment_log["test_rmse"].notna().sum()
    ))
    print("Saved:", output_file)


if __name__ == "__main__":
    main()
