
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.preprocessing import FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (
    make_scorer,
    precision_score,
    recall_score,
    f1_score,
)

from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

from xgboost import XGBClassifier

from src.features import build_features
from src.cancel_preprocessing import build_cancel_preprocessor


# --------------------------------------------------
# 1. LOAD TRAINING DATA ONLY
# --------------------------------------------------

train = pd.read_csv("data/train.csv")

X_train = train.drop(columns=["cancelled"])
y_train = train["cancelled"]

# Frequency encoding uses training data only.
freq_counts = train["restaurant_id"].value_counts()

print("TRAINING DATA")
print("-------------")
print("Rows:", len(X_train))
print("Cancelled:", int(y_train.sum()))
print("Not cancelled:", int((y_train == 0).sum()))
print("Cancellation rate:", round(y_train.mean(), 4))


# --------------------------------------------------
# 2. COMMON FEATURE AND PREPROCESSING STEPS
# --------------------------------------------------

feature_step = FunctionTransformer(
    build_features,
    kw_args={"freq_counts": freq_counts},
    validate=False,
)

preprocessor = build_cancel_preprocessor()


def make_pipeline(classifier):
    return Pipeline(
        steps=[
            ("features", clone(feature_step)),
            ("preprocessor", clone(preprocessor)),
            ("classifier", classifier),
        ]
    )


# --------------------------------------------------
# 3. CALCULATE CLASS WEIGHT
# --------------------------------------------------

negative_count = int((y_train == 0).sum())
positive_count = int((y_train == 1).sum())

scale_pos_weight = negative_count / positive_count

print("\nXGBOOST SCALE POSITIVE WEIGHT:", round(scale_pos_weight, 4))


# --------------------------------------------------
# 4. DEFINE FIVE APPROACHES
# --------------------------------------------------

models = {}

# Model 1: Default Logistic Regression
models["Logistic Regression"] = make_pipeline(
    LogisticRegression(max_iter=2000, random_state=42)
)

# Model 2: Balanced Logistic Regression
models["Balanced Logistic Regression"] = make_pipeline(
    LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        random_state=42,
    )
)

# Model 3: Logistic Regression with SMOTE
models["Logistic Regression + SMOTE"] = ImbPipeline(
    steps=[
        ("features", clone(feature_step)),
        ("preprocessor", clone(preprocessor)),
        ("smote", SMOTE(random_state=42)),
        (
            "classifier",
            LogisticRegression(max_iter=2000, random_state=42),
        ),
    ]
)

# Model 4: Random Forest with balanced class weights
models["Random Forest"] = make_pipeline(
    RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
)

# Model 5: XGBoost with scale_pos_weight
models["XGBoost"] = make_pipeline(
    XGBClassifier(
        n_estimators=400,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        tree_method="hist",
        random_state=42,
        n_jobs=-1,
    )
)


# --------------------------------------------------
# 5. STRATIFIED FIVE-FOLD CROSS-VALIDATION
# --------------------------------------------------

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)

# Precompute one shared set of folds for every approach.
folds = list(cv.split(X_train, y_train))

scoring = {
    "precision": make_scorer(
        precision_score,
        zero_division=0,
    ),
    "recall": make_scorer(
        recall_score,
        zero_division=0,
    ),
    "f1": make_scorer(
        f1_score,
        zero_division=0,
    ),
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc",
}


# --------------------------------------------------
# 6. EVALUATE ALL FIVE APPROACHES
# --------------------------------------------------

results = []

for name, model in models.items():

    print("\n" + "=" * 55)
    print("TRAINING:", name)
    print("=" * 55)

    scores = cross_validate(
        model,
        X_train,
        y_train,
        cv=folds,
        scoring=scoring,
        n_jobs=1,
        return_train_score=False,
        error_score="raise",
    )

    row = {
        "model": name,
        "mean_precision": scores["test_precision"].mean(),
        "mean_recall": scores["test_recall"].mean(),
        "mean_f1": scores["test_f1"].mean(),
        "mean_pr_auc": scores["test_pr_auc"].mean(),
        "std_pr_auc": scores["test_pr_auc"].std(ddof=1),
        "mean_roc_auc": scores["test_roc_auc"].mean(),
    }

    results.append(row)

    print("Fold PR-AUC:", np.round(scores["test_pr_auc"], 4))
    print("Mean precision:", round(row["mean_precision"], 4))
    print("Mean recall:", round(row["mean_recall"], 4))
    print("Mean F1:", round(row["mean_f1"], 4))
    print("Mean PR-AUC:", round(row["mean_pr_auc"], 4))
    print("PR-AUC standard deviation:", round(row["std_pr_auc"], 4))
    print("Mean ROC-AUC:", round(row["mean_roc_auc"], 4))


# --------------------------------------------------
# 7. SAVE AND DISPLAY COMPARISON
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="mean_pr_auc",
    ascending=False,
)

results_df.to_csv(
    "reports/partB_cancel_cv.csv",
    index=False,
)

print("\n\nFINAL FIVE-MODEL COMPARISON")
print("---------------------------")
print(results_df.round(4).to_string(index=False))

print("\nSelected approach by mean CV PR-AUC:")
print(results_df.iloc[0]["model"])

print("\nSaved: reports/partB_cancel_cv.csv")
