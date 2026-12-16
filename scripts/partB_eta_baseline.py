
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


ROOT = Path(__file__).resolve().parents[1]

TRAIN_FILE = ROOT / "data" / "train.csv"
TEST_FILE = ROOT / "data" / "test.csv"
OUTPUT_FILE = ROOT / "reports" / "partB_eta_baseline.json"


def main():
    # Load the existing Part A split
    train = pd.read_csv(TRAIN_FILE)
    test = pd.read_csv(TEST_FILE)

    target = "delivery_time_min"

    # Calculate baseline prediction using training data only
    baseline_prediction = train[target].mean()

    # Predict the same training mean for every test order
    y_test = test[target]
    predictions = np.full(len(test), baseline_prediction)

    # Final baseline evaluation on test data
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))

    results = {
        "model": "Training Mean Baseline",
        "training_rows": len(train),
        "testing_rows": len(test),
        "baseline_prediction_minutes": float(baseline_prediction),
        "test_mae_minutes": float(mae),
        "test_rmse_minutes": float(rmse),
    }

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w") as file:
        json.dump(results, file, indent=4)

    print("ETA BASELINE RESULTS")
    print("--------------------")
    print(f"Training rows: {len(train)}")
    print(f"Testing rows: {len(test)}")
    print(f"Baseline prediction: {baseline_prediction:.2f} minutes")
    print(f"Test MAE: {mae:.2f} minutes")
    print(f"Test RMSE: {rmse:.2f} minutes")
    print(f"Saved results: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
