
import numpy as np
import pandas as pd
import shap

from pathlib import Path
from sklearn.preprocessing import FunctionTransformer
from src.features import build_features
from src.cancel_preprocessing import build_cancel_preprocessor
from xgboost import XGBClassifier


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
# 2. FEATURE ENGINEERING AND PREPROCESSING
# --------------------------------------------------

feature_builder = FunctionTransformer(
    build_features,
    kw_args={"freq_counts": freq_counts},
    validate=False
)

X_train_features = feature_builder.fit_transform(X_train)
X_test_features = feature_builder.transform(X_test)

preprocessor = build_cancel_preprocessor()

X_train_processed = preprocessor.fit_transform(X_train_features)
X_test_processed = preprocessor.transform(X_test_features)

feature_names = preprocessor.get_feature_names_out()

# SHAP works with a dense feature matrix here.
if hasattr(X_train_processed, "toarray"):
    X_train_dense = X_train_processed.toarray()
    X_test_dense = X_test_processed.toarray()
else:
    X_train_dense = np.asarray(X_train_processed)
    X_test_dense = np.asarray(X_test_processed)

print("PROCESSED TRAIN SHAPE:", X_train_dense.shape)
print("PROCESSED TEST SHAPE:", X_test_dense.shape)


# --------------------------------------------------
# 3. TRAIN XGBOOST
# --------------------------------------------------

print("\nTRAINING XGBOOST")

scale_pos_weight = (
    (y_train == 0).sum() / (y_train == 1).sum()
)

xgb_model = XGBClassifier(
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
    n_jobs=-1
)

xgb_model.fit(X_train_dense, y_train)

print("XGBOOST TRAINING COMPLETED")
print("scale_pos_weight:", round(scale_pos_weight, 4))


# --------------------------------------------------
# 4. SHAP TREE EXPLAINER
# --------------------------------------------------

print("\nCALCULATING SHAP VALUES")

explainer = shap.TreeExplainer(
    xgb_model,
    model_output="raw"
)

shap_values = explainer.shap_values(X_test_dense)

shap_values = np.asarray(shap_values)

# Normalize possible output dimensions.
if shap_values.ndim == 3:
    shap_values = shap_values[:, :, 1]

base_value = float(
    np.asarray(explainer.expected_value).reshape(-1)[0]
)

print("SHAP MATRIX SHAPE:", shap_values.shape)
print("BASE VALUE:", base_value)


# --------------------------------------------------
# 5. VERIFY SHAP ADDITIVITY
# --------------------------------------------------

raw_predictions = xgb_model.predict(
    X_test_dense,
    output_margin=True
)

reconstructed_predictions = (
    base_value + shap_values.sum(axis=1)
)

max_additivity_error = np.max(
    np.abs(raw_predictions - reconstructed_predictions)
)

print("\nSHAP ADDITIVITY VERIFICATION")
print("Maximum absolute error:", max_additivity_error)

assert max_additivity_error < 1e-4

print("SHAP ADDITIVITY VERIFICATION: PASSED")


# --------------------------------------------------
# 6. TOP FIVE GLOBAL FEATURES
# --------------------------------------------------

mean_abs_shap = np.mean(
    np.abs(shap_values),
    axis=0
)

importance_df = pd.DataFrame({
    "feature": feature_names,
    "mean_absolute_shap": mean_abs_shap
})

importance_df = importance_df.sort_values(
    "mean_absolute_shap",
    ascending=False
).reset_index(drop=True)

top_five = importance_df.head(5)

print("\n" + "=" * 60)
print("TOP FIVE FEATURES BY MEAN ABSOLUTE SHAP")
print("=" * 60)

print(top_five.to_string(index=False))

importance_df.to_csv(
    "reports/partB_cancel_shap_importance.csv",
    index=False
)


# --------------------------------------------------
# 7. SELECT THREE TEST ORDERS
# --------------------------------------------------

test_probabilities = xgb_model.predict_proba(
    X_test_dense
)[:, 1]

highest_idx = int(np.argmax(test_probabilities))

median_probability = np.median(test_probabilities)

median_idx = int(
    np.argmin(np.abs(test_probabilities - median_probability))
)

lowest_idx = int(np.argmin(test_probabilities))

selected_orders = [
    ("Highest risk", highest_idx),
    ("Near median risk", median_idx),
    ("Lowest risk", lowest_idx)
]


# --------------------------------------------------
# 8. INDIVIDUAL SHAP EXPLANATIONS
# --------------------------------------------------

print("\n" + "=" * 60)
print("THREE INDIVIDUAL TEST ORDER EXPLANATIONS")
print("=" * 60)

top_three_indices = importance_df.head(3).index.to_list()

explanation_lines = []

for label, row_idx in selected_orders:

    order_id = X_test.iloc[row_idx]["order_id"]
    actual = int(y_test.iloc[row_idx])
    probability = float(test_probabilities[row_idx])

    contributions = shap_values[row_idx]

    reconstructed = (
        base_value + contributions.sum()
    )

    print("\n", "-" * 55)
    print(label)
    print("Order ID:", order_id)
    print("Actual cancellation:", actual)
    print("Predicted cancellation probability:", round(probability, 4))
    print("SHAP base value:", round(base_value, 6))
    print("Reconstructed raw output:", round(reconstructed, 6))
    print("Actual raw output:", round(float(raw_predictions[row_idx]), 6))

    explanation_lines.append(f"\n## {label}")
    explanation_lines.append(f"- Order ID: {order_id}")
    explanation_lines.append(f"- Actual cancellation: {actual}")
    explanation_lines.append(
        f"- Predicted cancellation probability: {probability:.4f}"
    )
    explanation_lines.append(
        f"- SHAP base value: {base_value:.6f}"
    )

    for feature_idx in top_three_indices:

        feature = feature_names[feature_idx]
        contribution = float(contributions[feature_idx])
        feature_value = float(X_test_dense[row_idx, feature_idx])

        direction = (
            "increases"
            if contribution > 0
            else "decreases"
        )

        print(
            f"{feature}: value={feature_value:.4f}, "
            f"SHAP={contribution:+.6f} "
            f"({direction} cancellation risk)"
        )

        explanation_lines.append(
            f"- {feature}: value={feature_value:.4f}, "
            f"SHAP={contribution:+.6f} "
            f"({direction} cancellation risk)"
        )

    assert abs(
        base_value + contributions.sum() - raw_predictions[row_idx]
    ) < 1e-4


# --------------------------------------------------
# 9. SAVE OUTPUTS
# --------------------------------------------------

Path("reports/partB_cancel_shap_explanations.md").write_text(
    "\n".join(explanation_lines),
    encoding="utf-8"
)

print("\nSAVED OUTPUTS:")
print("reports/partB_cancel_shap_importance.csv")
print("reports/partB_cancel_shap_explanations.md")
