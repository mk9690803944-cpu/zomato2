
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
)

from xgboost import XGBRegressor

from src.features import build_features
from src.eta_preprocessing import build_preprocessor


ROOT = Path(__file__).resolve().parents[1]
TRAIN_FILE = ROOT / "data" / "train.csv"
OUTPUT_DIR = ROOT / "reports"
TARGET = "delivery_time_min"
RANDOM_STATE = 42


def make_pipeline(model, freq_counts, drop_first=False):
    return Pipeline([
        (
            "features",
            FunctionTransformer(
                build_features,
                kw_args={"freq_counts": freq_counts},
                validate=False,
            ),
        ),
        ("preprocessor", build_preprocessor(drop_first=drop_first)),
        ("model", model),
    ])


def evaluate_model(model, X, y):
    predictions = model.predict(X)

    return {
        "rmse": float(np.sqrt(mean_squared_error(y, predictions))),
        "mae": float(mean_absolute_error(y, predictions)),
        "r2": float(r2_score(y, predictions)),
    }


def main():
    train = pd.read_csv(TRAIN_FILE)

    X = train.drop(columns=[TARGET])
    y = train[TARGET]

    # Frequency counts calculated from the training dataset only.
    freq_counts = train["restaurant_id"].value_counts().to_dict()

    # One shared 80/20 validation split for both models.
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
    )

    print("ETA VALIDATION SPLIT")
    print("--------------------")
    print("Training rows:", len(X_train))
    print("Validation rows:", len(X_val))

    results = {}

    # --------------------------------------------------
    # RANDOM FOREST WITH OUT-OF-BAG EVALUATION
    # --------------------------------------------------

    print("\nRANDOM FOREST")
    print("-------------")

    rf = RandomForestRegressor(
        n_estimators=300,
        max_depth=18,
        min_samples_leaf=2,
        max_features=0.8,
        bootstrap=True,
        oob_score=True,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )

    rf_pipeline = make_pipeline(rf, freq_counts, drop_first=False)

    rf_pipeline.fit(X_train, y_train)

    rf_val_metrics = evaluate_model(rf_pipeline, X_val, y_val)

    rf_oob_r2 = float(
        rf_pipeline.named_steps["model"].oob_score_
    )

    print("OOB R2:", round(rf_oob_r2, 4))
    print("Validation RMSE:", round(rf_val_metrics["rmse"], 4))
    print("Validation MAE:", round(rf_val_metrics["mae"], 4))
    print("Validation R2:", round(rf_val_metrics["r2"], 4))

    results["Random Forest"] = {
        "oob_r2": rf_oob_r2,
        "validation": rf_val_metrics,
    }

    # Feature importance
    feature_names = (
        rf_pipeline.named_steps["preprocessor"].get_feature_names_out()
    )

    impurity_importance = pd.DataFrame({
        "feature": feature_names,
        "importance": rf_pipeline.named_steps["model"].feature_importances_,
    }).sort_values("importance", ascending=False)

    impurity_importance.to_csv(
        OUTPUT_DIR / "partB_eta_rf_impurity_importance.csv",
        index=False,
    )

    # Permutation importance on the validation set
    from sklearn.inspection import permutation_importance

    transformed_val = rf_pipeline.named_steps["features"].transform(X_val)
    preprocessed_val = rf_pipeline.named_steps["preprocessor"].transform(
        transformed_val
    )

    permutation = permutation_importance(
        rf_pipeline.named_steps["model"],
        preprocessed_val,
        y_val,
        scoring="neg_root_mean_squared_error",
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    permutation_df = pd.DataFrame({
        "feature": feature_names,
        "importance_mean": permutation.importances_mean,
        "importance_std": permutation.importances_std,
    }).sort_values("importance_mean", ascending=False)

    permutation_df.to_csv(
        OUTPUT_DIR / "partB_eta_rf_permutation_importance.csv",
        index=False,
    )

    print("\nTOP 5 RANDOM FOREST IMPURITY FEATURES")
    print(impurity_importance.head(5).to_string(index=False))

    print("\nTOP 5 RANDOM FOREST PERMUTATION FEATURES")
    print(permutation_df.head(5).to_string(index=False))

    # --------------------------------------------------
    # XGBOOST WITH EARLY STOPPING
    # --------------------------------------------------

    print("\nXGBOOST")
    print("-------")

    # Preprocess using training data only.
    xgb_preprocessor = make_pipeline(
        XGBRegressor(
            n_estimators=1000,
            max_depth=6,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            eval_metric="rmse",
            early_stopping_rounds=30,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        freq_counts,
        drop_first=False,
    )

    # Fit the feature and preprocessing stages on the training split.
    X_train_features = xgb_preprocessor.named_steps["features"].fit_transform(
        X_train, y_train
    )
    X_val_features = xgb_preprocessor.named_steps["features"].transform(X_val)

    fitted_preprocessor = xgb_preprocessor.named_steps["preprocessor"]

    X_train_processed = fitted_preprocessor.fit_transform(X_train_features, y_train)
    X_val_processed = fitted_preprocessor.transform(X_val_features)

    xgb_model = xgb_preprocessor.named_steps["model"]

    xgb_model.fit(
        X_train_processed,
        y_train,
        eval_set=[(X_val_processed, y_val)],
        verbose=False,
    )

    xgb_val_predictions = xgb_model.predict(X_val_processed)

    xgb_val_metrics = {
        "rmse": float(
            np.sqrt(mean_squared_error(y_val, xgb_val_predictions))
        ),
        "mae": float(mean_absolute_error(y_val, xgb_val_predictions)),
        "r2": float(r2_score(y_val, xgb_val_predictions)),
    }

    best_iteration = int(xgb_model.best_iteration)

    print("Best iteration:", best_iteration)
    print("Validation RMSE:", round(xgb_val_metrics["rmse"], 4))
    print("Validation MAE:", round(xgb_val_metrics["mae"], 4))
    print("Validation R2:", round(xgb_val_metrics["r2"], 4))

    results["XGBoost"] = {
        "best_iteration": best_iteration,
        "validation": xgb_val_metrics,
    }

    # --------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(
        OUTPUT_DIR / "partB_eta_advanced_results.json",
        "w",
    ) as file:
        json.dump(results, file, indent=4)

    print("\nADVANCED ETA RESULTS SAVED")
    print("--------------------------")
    print("reports/partB_eta_advanced_results.json")
    print("reports/partB_eta_rf_impurity_importance.csv")
    print("reports/partB_eta_rf_permutation_importance.csv")


if __name__ == "__main__":
    main()
