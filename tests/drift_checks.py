from pathlib import Path
import numpy as np
import pandas as pd

from mlops.drift import detect_drift

ROOT = Path(__file__).resolve().parents[1]

reference = pd.read_csv(ROOT / "data/train.csv")
test = pd.read_csv(ROOT / "data/test.csv")

# Baseline comparison
baseline_results = detect_drift(reference, test)

# Create shifted dataset
shifted = test.copy()
shifted["distance_km"] = shifted["distance_km"] + 4

# Set heavy_rain to exactly 25% of rows
target_count = round(len(shifted) * 0.25)
existing_count = (shifted["weather"] == "heavy_rain").sum()
needed = target_count - existing_count

candidates = shifted.index[shifted["weather"] != "heavy_rain"]

rng = np.random.default_rng(42)
selected = rng.choice(candidates, size=needed, replace=False)

shifted.loc[selected, "weather"] = "heavy_rain"

# Shifted comparison
shifted_results = detect_drift(reference, shifted)

# Save reports
report_dir = ROOT / "reports"
report_dir.mkdir(exist_ok=True)

baseline_results.to_csv(report_dir / "drift_baseline.csv", index=False)
shifted_results.to_csv(report_dir / "drift_shifted.csv", index=False)

print("\nBASELINE DRIFT")
print(baseline_results.to_string(index=False))

print("\nSHIFTED DATA DRIFT")
print(shifted_results.to_string(index=False))

print("\nHeavy rain share:", (shifted["weather"] == "heavy_rain").mean())
print("Heavy rain rows:", (shifted["weather"] == "heavy_rain").sum())