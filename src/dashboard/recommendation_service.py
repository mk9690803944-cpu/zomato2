from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def build_recommendation_model():
    ratings = pd.read_csv(PROJECT_ROOT / "data" / "interactions.csv")

    full_matrix = ratings.pivot(
        index="user_id",
        columns="restaurant_id",
        values="rating",
    )

    full_user_means = full_matrix.mean(axis=1)

    full_centered = full_matrix.sub(
        full_user_means,
        axis=0,
    ).fillna(0)

    full_similarity = cosine_similarity(full_centered.T)

    full_similarity_df = pd.DataFrame(
        full_similarity,
        index=full_centered.columns,
        columns=full_centered.columns,
    )

    return {
        "matrix": full_matrix,
        "user_means": full_user_means,
        "similarity": full_similarity_df,
    }


def recommend_restaurants(user_id, model, top_n=5):
    full_matrix = model["matrix"]
    full_user_means = model["user_means"]
    full_similarity_df = model["similarity"]

    if user_id not in full_matrix.index:
        return []

    user_ratings = full_matrix.loc[user_id].dropna()
    user_mean = full_user_means.loc[user_id]

    candidates = [
        restaurant_id
        for restaurant_id in full_matrix.columns
        if restaurant_id not in user_ratings.index
    ]

    recommendations = []

    for restaurant_id in candidates:
        similarities = full_similarity_df.loc[
            restaurant_id,
            user_ratings.index,
        ]

        similarities = similarities[similarities > 0]

        if similarities.empty:
            prediction = user_mean
        else:
            centered_ratings = (
                user_ratings[similarities.index] - user_mean
            )

            prediction = user_mean + (
                (similarities * centered_ratings).sum()
                / similarities.abs().sum()
            )

        recommendations.append({
            "restaurant_id": int(restaurant_id),
            "predicted_rating": round(
                float(np.clip(prediction, 1, 5)), 6
            ),
        })

    recommendations.sort(
        key=lambda x: (
            -x["predicted_rating"],
            x["restaurant_id"],
        )
    )

    return recommendations[:top_n]
