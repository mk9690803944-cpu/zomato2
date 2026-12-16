
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)

from src.features import build_features
from src.cancel_preprocessing import build_cancel_preprocessor


# --------------------------------------------------
# 1. LOAD TRAINING AND TEST DATA
# --------------------------------------------------

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

X_train = train.drop(columns=["cancelled"])
y_train = train["cancelled"]

X_test = test.drop(columns=["cancelled"])
y_test = test["cancelled"]

# Frequency counts are calculated using training data only.
freq_counts = train["restaurant_id"].value_counts()


# --------------------------------------------------
# 2. CREATE TWO LOGISTIC REGRESSION MODELS
# --------------------------------------------------

models = {
    "Default Logistic Regression": LogisticRegression(
        max_iter=2000,
        random_state=42
    ),

    "Balanced Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ),
}


# --------------------------------------------------
# 3. TRAIN AND EVALUATE BOTH MODELS
# --------------------------------------------------

results = []

for model_name, classifier in models.items():

    pipeline = Pipeline([
        (
            "features",
            FunctionTransformer(
                build_features,
                kw_args={"freq_counts": freq_counts},
                validate=False
            )
        ),
        ("preprocessor", build_cancel_preprocessor()),
        ("classifier", classifier),
    ])

    pipeline.fit(X_train, y_train)

    probabilities = pipeline.predict_proba(X_test)[:, 1]

    # Default classification threshold = 0.50
    predictions = (probabilities >= 0.50).astype(int)

    cm = confusion_matrix(y_test, predictions, labels=[0, 1])

    tn, fp, fn, tp = cm.ravel()

    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    # Manually calculate metrics from confusion matrix.
    manual_precision = tp / (tp + fp) if (tp + fp) else 0
    manual_recall = tp / (tp + fn) if (tp + fn) else 0

    manual_f1 = (
        2 * manual_precision * manual_recall
        / (manual_precision + manual_recall)
        if (manual_precision + manual_recall)
        else 0
    )

    print("\n" + "=" * 60)
    print(model_name)
    print("=" * 60)

    print("\nConfusion Matrix:")
    print(cm)

    print(f"\nTN: {tn}")
    print(f"FP: {fp}")
    print(f"FN: {fn}")
    print(f"TP: {tp}")

    print("\nLibrary Metrics:")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")

    print("\nManual Metrics:")
    print(f"Precision: {manual_precision:.4f}")
    print(f"Recall:    {manual_recall:.4f}")
    print(f"F1 Score:  {manual_f1:.4f}")

    # Verify manual calculations match sklearn.
    assert abs(precision - manual_precision) < 1e-10
    assert abs(recall - manual_recall) < 1e-10
    assert abs(f1 - manual_f1) < 1e-10

    print("\nManual verification: PASSED")

    results.append({
        "model": model_name,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    })

    # Display five test orders.
    sample = pd.DataFrame({
        "order_id": test["order_id"].head(5).values,
        "actual_cancelled": y_test.head(5).values,
        "predicted_class": predictions[:5],
        "cancellation_probability": probabilities[:5],
    })

    print("\nFive Test Orders:")
    print(sample.to_string(index=False))


# --------------------------------------------------
# 4. SAVE RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    "reports/partB_cancel_metrics.csv",
    index=False
)

print("\nResults saved to reports/partB_cancel_metrics.csv")
