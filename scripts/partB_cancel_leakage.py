
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Load data
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

# Deliberately leaky features required by Task 10
leaky_features = [
    "refund_issued",
    "delivery_time_min",
]

X_train = train[leaky_features]
y_train = train["cancelled"]

X_test = test[leaky_features]
y_test = test["cancelled"]

# Numeric preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]
            ),
            leaky_features,
        )
    ]
)

# Plain logistic regression
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000)),
    ]
)

# Fit and evaluate
model.fit(X_train, y_train)

test_probabilities = model.predict_proba(X_test)[:, 1]

leaky_auc = roc_auc_score(y_test, test_probabilities)

print("DELIBERATELY LEAKY LOGISTIC REGRESSION")
print("-------------------------------------")
print("Features:", leaky_features)
print(f"Test ROC-AUC: {leaky_auc:.4f}")

print("\nWARNING:")
print("This model uses information unavailable at order time.")
print("It is for leakage demonstration only.")
print("It must NOT be used for model selection or deployment.")
