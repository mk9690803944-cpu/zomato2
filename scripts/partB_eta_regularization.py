
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.metrics import root_mean_squared_error

from src.features import build_features
from src.eta_preprocessing import build_preprocessor
from sklearn.preprocessing import FunctionTransformer
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parents[1]

TRAIN_FILE = ROOT / "data" / "train.csv"
OUTPUT_DIR = ROOT / "reports"

TARGET = "delivery_time_min"
RANDOM_STATE = 42

ALPHAS = np.logspace(-3, 3, 10)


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


def main():
    train = pd.read_csv(TRAIN_FILE)

    X = train.drop(columns=[TARGET])
    y = train[TARGET]

    freq_counts = train["restaurant_id"].value_counts().to_dict()

    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    models = {
        "Ridge": (
            Ridge(),
            {"model__alpha": ALPHAS},
        ),
        "Lasso": (
            Lasso(max_iter=20000),
            {"model__alpha": ALPHAS},
        ),
        "ElasticNet": (
            ElasticNet(max_iter=20000),
            {
                "model__alpha": ALPHAS,
                "model__l1_ratio": [0.2, 0.5, 0.8],
            },
        ),
    }

    results = []
    fitted_models = {}

    for name, (model, parameters) in models.items():
        print(f"\nRunning {name} cross-validation...")

        pipeline = make_pipeline(model, freq_counts)

        search = GridSearchCV(
            estimator=pipeline,
            param_grid=parameters,
            scoring="neg_root_mean_squared_error",
            cv=cv,
            n_jobs=-1,
            return_train_score=True,
        )

        search.fit(X, y)

        best_index = search.best_index_
        best_cv_rmse = -search.best_score_
        best_cv_std = search.cv_results_[
            "std_test_score"
        ][best_index]

        best_model = search.best_estimator_
        fitted_models[name] = best_model

        results.append({
            "model": name,
            "best_params": search.best_params_,
            "best_cv_rmse": float(best_cv_rmse),
            "cv_rmse_std": float(best_cv_std),
        })

        print("Best parameters:", search.best_params_)
        print(f"Best CV RMSE: {best_cv_rmse:.4f}")
        print(f"CV RMSE standard deviation: {best_cv_std:.4f}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUTPUT_DIR / "partB_eta_regularization.csv",
        index=False,
    )

    with open(
        OUTPUT_DIR / "partB_eta_regularization.json",
        "w",
    ) as file:
        json.dump(results, file, indent=4)

    # Lasso coefficient analysis
    lasso = fitted_models["Lasso"]

    feature_names = (
        lasso.named_steps["preprocessor"]
        .get_feature_names_out()
    )

    coefficients = lasso.named_steps["model"].coef_

    lasso_table = pd.DataFrame({
        "feature": feature_names,
        "coefficient": coefficients,
    })

    zero_coefficients = lasso_table[
        np.isclose(lasso_table["coefficient"], 0)
    ]

    nonzero_coefficients = lasso_table[
        ~np.isclose(lasso_table["coefficient"], 0)
    ]

    lasso_table.to_csv(
        OUTPUT_DIR / "partB_eta_lasso_coefficients.csv",
        index=False,
    )

    print("\nREGULARIZATION SUMMARY")
    print("----------------------")
    print(results_df.to_string(index=False))

    print("\nLASSO ZERO COEFFICIENTS")
    print("----------------------")
    print("Number of zero coefficients:", len(zero_coefficients))
    print(zero_coefficients["feature"].tolist())

    print("\nLASSO RETAINED FEATURES")
    print("-----------------------")
    print("Number of nonzero coefficients:", len(nonzero_coefficients))

    print("\nRESULT FILES SAVED SUCCESSFULLY")


if __name__ == "__main__":
    main()
