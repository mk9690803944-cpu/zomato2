import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
]

WEATHER_CATEGORIES = ["clear", "rain", "heavy_rain", "missing"]


def calculate_psi(reference, current, bins=10):
    reference = pd.Series(reference).dropna().astype(float)
    current = pd.Series(current).dropna().astype(float)

    if reference.empty or current.empty:
        return np.nan, 0

    quantiles = np.quantile(
        reference, np.linspace(0, 1, bins + 1)
    )
    edges = np.unique(quantiles)

    if len(edges) < 2:
        return 0.0, 1

    edges[0] = -np.inf
    edges[-1] = np.inf

    reference_counts, _ = np.histogram(reference, bins=edges)
    current_counts, _ = np.histogram(current, bins=edges)

    reference_share = reference_counts / len(reference)
    current_share = current_counts / len(current)

    reference_share = np.where(reference_share == 0, 1e-4, reference_share)
    current_share = np.where(current_share == 0, 1e-4, current_share)

    psi = np.sum(
        (current_share - reference_share)
        * np.log(current_share / reference_share)
    )

    return float(psi), len(edges) - 1


def calculate_weather_psi(reference, current):
    reference = (
        reference.fillna("missing").astype(str).str.lower()
    )
    current = (
        current.fillna("missing").astype(str).str.lower()
    )

    ref_share = reference.value_counts(normalize=True)
    cur_share = current.value_counts(normalize=True)

    ref_share = ref_share.reindex(WEATHER_CATEGORIES, fill_value=0)
    cur_share = cur_share.reindex(WEATHER_CATEGORIES, fill_value=0)

    ref_share = ref_share.replace(0, 1e-4)
    cur_share = cur_share.replace(0, 1e-4)

    return float(
        ((cur_share - ref_share) * np.log(cur_share / ref_share)).sum()
    )


def detect_drift(reference, current):
    results = []

    for feature in NUMERIC_FEATURES:
        ref = reference[feature].dropna()
        cur = current[feature].dropna()

        ks_statistic, ks_pvalue = ks_2samp(ref, cur)
        psi, bin_count = calculate_psi(ref, cur)

        results.append({
            "feature": feature,
            "ks_statistic": float(ks_statistic),
            "ks_pvalue": float(ks_pvalue),
            "psi": psi,
            "bins": bin_count,
            "status": drift_status(psi),
        })

    weather_psi = calculate_weather_psi(
        reference["weather"], current["weather"]
    )

    results.append({
        "feature": "weather",
        "ks_statistic": np.nan,
        "ks_pvalue": np.nan,
        "psi": weather_psi,
        "bins": len(WEATHER_CATEGORIES),
        "status": drift_status(weather_psi),
    })

    return pd.DataFrame(results)


def drift_status(psi):
    if pd.isna(psi):
        return "insufficient_data"
    if psi < 0.1:
        return "no_drift"
    if psi <= 0.2:
        return "monitor"
    return "significant_drift"