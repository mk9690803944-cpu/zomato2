
import json
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.linear_model import LogisticRegression

from src.features import build_features
from src.cancel_preprocessing import build_cancel_preprocessor


# --------------------------------------------------
# 1. LOAD TRAINING DATA
# --------------------------------------------------

train = pd.read_csv("data/train.csv")

X_train = train.drop(columns=["cancelled"])
y_train = train["cancelled"]

freq_counts = train["restaurant_id"].value_counts()

print("TRAINING ROWS:", len(X_train))
print("CANCELLED ORDERS:", int(y_train.sum()))


# --------------------------------------------------
# 2. BUILD FINAL PIPELINE
# --------------------------------------------------

final_pipeline = Pipeline([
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
# 3. FIT ON FULL TRAINING DATA
# --------------------------------------------------

print("\nFITTING FINAL CANCELLATION PIPELINE")

final_pipeline.fit(X_train, y_train)

print("FINAL PIPELINE FITTED SUCCESSFULLY")


# --------------------------------------------------
# 4. SAVE PIPELINE
# --------------------------------------------------

model_path = Path("models/cancel_pipeline.joblib")
model_path.parent.mkdir(parents=True, exist_ok=True)

joblib.dump(final_pipeline, model_path)

size_mb = model_path.stat().st_size / (1024 * 1024)

print("\nPIPELINE SAVED")
print("Path:", model_path)
print("Size MB:", round(size_mb, 4))

assert size_mb < 25, "Pipeline exceeds 25 MB limit"

print("SIZE CHECK: PASSED")


# --------------------------------------------------
# 5. LOAD PIPELINE AGAIN
# --------------------------------------------------

print("\nRELOADING SAVED PIPELINE")

loaded_pipeline = joblib.load(model_path)

print("PIPELINE RELOADED SUCCESSFULLY")


# --------------------------------------------------
# 6. VERIFY PREDICTIONS
# --------------------------------------------------

original_probabilities = final_pipeline.predict_proba(
    X_train.head(10)
)[:, 1]

loaded_probabilities = loaded_pipeline.predict_proba(
    X_train.head(10)
)[:, 1]

max_difference = np.max(
    np.abs(original_probabilities - loaded_probabilities)
)

print("\nPREDICTION REPRODUCIBILITY CHECK")
print("Maximum probability difference:", max_difference)

assert np.allclose(
    original_probabilities,
    loaded_probabilities,
    atol=1e-12
)

print("PREDICTION REPRODUCIBILITY: PASSED")


# --------------------------------------------------
# 7. VERIFY THRESHOLD CONFIGURATION
# --------------------------------------------------

threshold_path = Path("models/cancel_threshold.json")

with threshold_path.open("r") as file:
    threshold_config = json.load(file)

print("\nSAVED THRESHOLD CONFIGURATION")
print(json.dumps(threshold_config, indent=4))

assert threshold_config["selected_model"] == "Logistic Regression"

print("MODEL AND THRESHOLD CONFIGURATION: PASSED")


# --------------------------------------------------
# 8. SHA256 CHECKSUM
# --------------------------------------------------

sha256 = hashlib.sha256(model_path.read_bytes()).hexdigest()

print("\nFINAL MODEL SHA256:")
print(sha256)

print("\nTASK 16 VERIFICATION COMPLETED")
