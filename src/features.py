from pathlib import Path

import numpy as np
import pandas as pd


def build_features(df, freq_counts):
    """
    Create leakage-aware features for the Zomato ETA and
    cancellation prediction models.

    freq_counts must be calculated once from the training set.
    """

    data = df.copy()

    # 1. Join restaurant information
    restaurant_file = (
        Path(__file__).resolve().parents[1] / "data" / "restaurants.csv"
    )

    restaurants = pd.read_csv(restaurant_file)

    if "cuisine" not in data.columns:
        data = data.merge(
            restaurants,
            on="restaurant_id",
            how="left",
            validate="many_to_one"
        )

    # 2. Extract order hour
    order_datetime = pd.to_datetime(data["order_ts"], errors="coerce")

    data["hour"] = order_datetime.dt.hour

    # 3. Peak-hour flag: 19, 20 and 21
    data["is_peak_hour"] = data["hour"].between(19, 21).astype(int)

    # 4. Cyclical hour encoding
    data["hour_sin"] = np.sin(2 * np.pi * data["hour"] / 24)
    data["hour_cos"] = np.cos(2 * np.pi * data["hour"] / 24)

    # 5. Restaurant frequency encoding
    data["restaurant_freq"] = (
        data["restaurant_id"].map(freq_counts).fillna(0)
    )

    # 6. Rain indicator
    rain_indicator = (
        data["weather"]
        .astype(str)
        .str.contains("rain", case=False, na=False)
        .astype(int)
    )

    data["is_rain"] = rain_indicator

    # 7. Interaction feature: distance multiplied by rain
    data["distance_rain_interaction"] = (
        data["distance_km"] * data["is_rain"]
    )

    # 8. Distance bands
    data["distance_band"] = pd.cut(
        data["distance_km"],
        bins=[-np.inf, 2, 5, 8, np.inf],
        labels=["short", "medium", "long", "very_long"]
    )

    # 9. Remove identifiers, target and unavailable outcome information
    columns_to_drop = [
        "order_id",
        "customer_id",
        "restaurant_id",
        "order_ts",
        "delivery_time_min",
        "cancelled",
        "refund_issued",
        "is_value_outlier",
        "prep_time_min"
    ]

    data = data.drop(
        columns=columns_to_drop,
        errors="ignore"
    )

    return data
