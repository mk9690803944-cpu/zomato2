from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

test = pd.read_csv(ROOT / "data" / "test.csv")

model = joblib.load(ROOT / "models" / "cancel_pipeline.joblib")

with open(ROOT / "models" / "cancel_threshold.json") as f:
    threshold = json.load(f)["threshold"]

features = [
    "order_id", "customer_id", "restaurant_id", "order_ts",
    "city", "items", "order_value_inr", "distance_km",
    "prep_time_min", "rider_load", "weather",
    "payment_mode", "promo_used"
]

X = test[features]
y = test["cancelled"].astype(int)

probabilities = model.predict_proba(X)[:, 1]
predictions = (probabilities >= threshold).astype(int)

def safe_divide(a, b):
    return a / b if b else np.nan

results = []

for city in sorted(test["city"].dropna().unique()):
    mask = test["city"] == city
    actual = y[mask].to_numpy()
    predicted = predictions[mask]

    tp = int(((actual == 1) & (predicted == 1)).sum())
    fp = int(((actual == 0) & (predicted == 1)).sum())
    fn = int(((actual == 1) & (predicted == 0)).sum())
    tn = int(((actual == 0) & (predicted == 0)).sum())

    results.append({
        "city": city,
        "sample_count": len(actual),
        "actual_cancellations": int(actual.sum()),
        "selection_rate": predicted.mean(),
        "TPR": safe_divide(tp, tp + fn),
        "FPR": safe_divide(fp, fp + tn),
        "precision": safe_divide(tp, tp + fp)
    })

report = pd.DataFrame(results)

dpd = report["selection_rate"].max() - report["selection_rate"].min()
eod = report["TPR"].max() - report["TPR"].min()
selection_ratio = safe_divide(
    report["selection_rate"].min(),
    report["selection_rate"].max()
)

print("\nFAIRNESS RESULTS BY CITY")
print(report.to_string(index=False))

print("\nFAIRNESS SUMMARY")
print(f"Demographic parity difference: {dpd:.4f}")
print(f"Equal opportunity difference: {eod:.4f}")
print(f"Selection ratio: {selection_ratio:.4f}")
print(f"Cancellation threshold: {threshold}")

output = ROOT / "reports" / "fairness_by_city.csv"
output.parent.mkdir(exist_ok=True)
report.to_csv(output, index=False)

print(f"\nSaved: {output}")