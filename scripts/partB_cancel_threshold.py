
import json

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

from src.features import build_features
from src.cancel_preprocessing import build_cancel_preprocessor


# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

X_train = train.drop(columns=["cancelled"])
y_train = train["cancelled"]

X_test = test.drop(columns=["cancelled"])
y_test = test["cancelled"]

freq_counts = train["restaurant_id"].value_counts()

print("TRAINING ROWS:", len(X_train))
print("TEST ROWS:", len(X_test))


# --------------------------------------------------
# 2. BUILD SELECTED MODEL
# --------------------------------------------------

model = Pipeline([
    (
        "features",
        FunctionTransformer(
            build_features,
            kw_args={"freq_counts": freq_counts},
            validate=False
        )
    ),
    ("preprocessor", build_cancel_preprocessor()),
    (
        "classifier",
        LogisticRegression(
            max_iter=2000,
            random_state=42
        )
    )
])


# --------------------------------------------------
# 3. OUT-OF-FOLD TRAINING PROBABILITIES
# --------------------------------------------------

print("\nGENERATING OUT-OF-FOLD PROBABILITIES")

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

folds = list(cv.split(X_train, y_train))

oof_probabilities = cross_val_predict(
    model,
    X_train,
    y_train,
    cv=folds,
    method="predict_proba",
    n_jobs=-1
)[:, 1]

print("OOF probabilities generated:", len(oof_probabilities))


# --------------------------------------------------
# 4. BUSINESS COST FUNCTION
# --------------------------------------------------

FN_COST = 120
FP_COST = 15


def calculate_cost(y_true, predictions):
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    total_cost = (FN_COST * fn) + (FP_COST * fp)

    cost_per_1000 = (
        total_cost / len(y_true)
    ) * 1000

    return cost_per_1000, tn, fp, fn, tp


# --------------------------------------------------
# 5. SWEEP THRESHOLDS ON OOF PROBABILITIES
# --------------------------------------------------

print("\nTHRESHOLD OPTIMIZATION")

thresholds = np.round(
    np.arange(0.05, 0.951, 0.01),
    2
)

threshold_results = []

for threshold in thresholds:

    predictions = (
        oof_probabilities >= threshold
    ).astype(int)

    cost, tn, fp, fn, tp = calculate_cost(
        y_train,
        predictions
    )

    threshold_results.append({
        "threshold": threshold,
        "cost_per_1000": cost,
        "precision": precision_score(
            y_train, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_train, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_train, predictions, zero_division=0
        ),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    })


threshold_df = pd.DataFrame(threshold_results)

best_row = threshold_df.loc[
    threshold_df["cost_per_1000"].idxmin()
]

best_threshold = float(best_row["threshold"])

print("\nBEST TRAINING OOF THRESHOLD")
print("Threshold:", best_threshold)
print("Cost per 1000 orders:", round(best_row["cost_per_1000"], 2))
print("Precision:", round(best_row["precision"], 4))
print("Recall:", round(best_row["recall"], 4))
print("F1:", round(best_row["f1"], 4))


threshold_df.to_csv(
    "reports/partB_cancel_threshold_sweep.csv",
    index=False
)


# --------------------------------------------------
# 6. FIT MODEL ON FULL TRAINING DATA
# --------------------------------------------------

print("\nFITTING FINAL LOGISTIC REGRESSION")

model.fit(X_train, y_train)

test_probabilities = model.predict_proba(X_test)[:, 1]


# --------------------------------------------------
# 7. TEST EVALUATION AT OPTIMIZED THRESHOLD
# --------------------------------------------------

print("\n" + "=" * 55)
print("TEST RESULTS: OPTIMIZED THRESHOLD")
print("=" * 55)

optimized_predictions = (
    test_probabilities >= best_threshold
).astype(int)

optimized_cost, tn, fp, fn, tp = calculate_cost(
    y_test,
    optimized_predictions
)

print("Threshold:", best_threshold)
print("Confusion Matrix:")
print(confusion_matrix(
    y_test,
    optimized_predictions,
    labels=[0, 1]
))

print("TN:", tn)
print("FP:", fp)
print("FN:", fn)
print("TP:", tp)

print("Precision:", round(
    precision_score(y_test, optimized_predictions, zero_division=0), 4
))
print("Recall:", round(
    recall_score(y_test, optimized_predictions, zero_division=0), 4
))
print("F1:", round(
    f1_score(y_test, optimized_predictions, zero_division=0), 4
))
print("Cost per 1000 orders:", round(optimized_cost, 2))


# --------------------------------------------------
# 8. COMPARE WITH DEFAULT 0.50 THRESHOLD
# --------------------------------------------------

print("\n" + "=" * 55)
print("TEST RESULTS: DEFAULT THRESHOLD 0.50")
print("=" * 55)

default_predictions = (
    test_probabilities >= 0.50
).astype(int)

default_cost, tn, fp, fn, tp = calculate_cost(
    y_test,
    default_predictions
)

print("Confusion Matrix:")
print(confusion_matrix(
    y_test,
    default_predictions,
    labels=[0, 1]
))

print("TN:", tn)
print("FP:", fp)
print("FN:", fn)
print("TP:", tp)

print("Precision:", round(
    precision_score(y_test, default_predictions, zero_division=0), 4
))
print("Recall:", round(
    recall_score(y_test, default_predictions, zero_division=0), 4
))
print("F1:", round(
    f1_score(y_test, default_predictions, zero_division=0), 4
))
print("Cost per 1000 orders:", round(default_cost, 2))


# --------------------------------------------------
# 9. SAVE OPTIMIZED THRESHOLD
# --------------------------------------------------

threshold_data = {
    "selected_model": "Logistic Regression",
    "threshold": best_threshold,
    "false_negative_cost_inr": FN_COST,
    "false_positive_cost_inr": FP_COST,
    "selection_method": "Minimum business cost using 5-fold out-of-fold training probabilities"
}

with open("models/cancel_threshold.json", "w") as file:
    json.dump(threshold_data, file, indent=4)


print("\nSAVED:")
print("models/cancel_threshold.json")
print("reports/partB_cancel_threshold_sweep.csv")
