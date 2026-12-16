import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.preprocessing import FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor

from src.features import build_features
from src.eta_preprocessing import build_preprocessor



TRAIN_FILE = ROOT / "data" / "train.csv"
OUTPUT_DIR = ROOT / "reports"

TARGET = "delivery_time_min"
RANDOM_STATE = 42


def make_eta_pipeline(model, freq_counts):
    return Pipeline(
        steps=[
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
        ]
    )


def main():
    train = pd.read_csv(TRAIN_FILE)

    X_train = train.drop(columns=[TARGET])
    y_train = train[TARGET]

    # Training-only restaurant frequency counts
    freq_counts = train["restaurant_id"].value_counts().to_dict()

    # Five-fold shuffled cross-validation
    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    # ----------------------------------
    # 1. Linear Regression
    # ----------------------------------
    linear_pipeline = make_eta_pipeline(
        LinearRegression(),
        freq_counts,
    )

    linear_pipeline.fit(X_train, y_train)

    linear_predictions = linear_pipeline.predict(X_train)

    linear_rmse = np.sqrt(
        np.mean((y_train - linear_predictions) ** 2)
    )

    preprocessor = linear_pipeline.named_steps["preprocessor"]

    feature_names = preprocessor.get_feature_names_out()

    coefficients = linear_pipeline.named_steps["model"].coef_

    coefficient_table = pd.DataFrame({
        "feature": feature_names,
        "coefficient_minutes": coefficients,
        "absolute_coefficient": np.abs(coefficients),
    })

    top_three = coefficient_table.nlargest(
        3,
        "absolute_coefficient"
    )

    # ----------------------------------
    # 2. KNN Regression: choose k
    # ----------------------------------
    k_results = []

    for k in range(3, 32, 2):

        knn_pipeline = make_eta_pipeline(
            KNeighborsRegressor(n_neighbors=k),
            freq_counts,
        )

        scores = cross_val_score(
            knn_pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring="neg_root_mean_squared_error",
            n_jobs=-1,
        )

        mean_rmse = -scores.mean()
        std_rmse = scores.std()

        k_results.append({
            "k": k,
            "mean_cv_rmse": mean_rmse,
            "std_cv_rmse": std_rmse,
        })

        print(
            f"k={k:2d} | "
            f"Mean CV RMSE={mean_rmse:.4f} | "
            f"Std={std_rmse:.4f}"
        )

    k_table = pd.DataFrame(k_results)

    best_result = k_table.loc[
        k_table["mean_cv_rmse"].idxmin()
    ]

    best_k = int(best_result["k"])

    # ----------------------------------
    # 3. Save results
    # ----------------------------------
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    k_table.to_csv(
        OUTPUT_DIR / "partB_eta_knn_cv.csv",
        index=False,
    )

    top_three.to_csv(
        OUTPUT_DIR / "partB_eta_linear_coefficients.csv",
        index=False,
    )

    results = {
        "linear_training_rmse": float(linear_rmse),
        "best_knn_k": best_k,
        "best_knn_cv_rmse": float(best_result["mean_cv_rmse"]),
        "top_three_linear_coefficients": top_three.to_dict(
            orient="records"
        ),
    }

    with open(
        OUTPUT_DIR / "partB_eta_linear_knn_results.json",
        "w",
    ) as file:
        json.dump(results, file, indent=4)

    print("\nLINEAR REGRESSION")
    print("-----------------")
    print(f"Training RMSE: {linear_rmse:.4f} minutes")

    print("\nTOP THREE LINEAR COEFFICIENTS")
    print("-----------------------------")
    print(top_three.to_string(index=False))

    print("\nKNN CROSS-VALIDATION RESULTS")
    print("----------------------------")
    print(k_table.to_string(index=False))

    print(f"\nBEST K: {best_k}")
    print(
        f"BEST KNN CV RMSE: "
        f"{best_result['mean_cv_rmse']:.4f} minutes"
    )

    print("\nRESULT FILES SAVED SUCCESSFULLY")


if __name__ == "__main__":
    main()
