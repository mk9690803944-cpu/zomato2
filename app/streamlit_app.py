
import sys
import json
from pathlib import Path
from datetime import datetime, date, time

import pandas as pd
import streamlit as st


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

st.set_page_config(
    page_title="Zomato2 AI Dashboard",
    page_icon="🍔",
    layout="wide",
)

from src.dashboard.prediction_service import (
    load_prediction_models,
    predict_eta,
    predict_cancellation,
)

from src.dashboard.segmentation_service import (
    build_segmentation_model,
    predict_customer_segment,
    BUSINESS_ACTIONS,
    FEATURES,
)

from src.dashboard.anomaly_service import (
    build_anomaly_model,
    detect_anomalies,
)

from src.dashboard.recommendation_service import (
    build_recommendation_model,
    recommend_restaurants,
)


# ============================================================
# CACHED DATA AND MODELS
# ============================================================

@st.cache_data
def load_csv(filename):
    return pd.read_csv(PROJECT_ROOT / "data" / filename)


@st.cache_resource
def get_prediction_models():
    return load_prediction_models()


@st.cache_resource
def get_segmentation_model():
    return build_segmentation_model()


@st.cache_resource
def get_anomaly_model():
    return build_anomaly_model()


@st.cache_resource
def get_recommendation_model():
    return build_recommendation_model()


@st.cache_data
def load_eta_metrics():
    path = PROJECT_ROOT / "reports" / "partB_eta_final_results.json"
    with open(path, "r") as file:
        return json.load(file)


@st.cache_data
def load_cancel_threshold():
    path = PROJECT_ROOT / "models" / "cancel_threshold.json"
    with open(path, "r") as file:
        return json.load(file)


# ============================================================
# SHARED DATA
# ============================================================

@st.cache_data
def get_dashboard_data():
    customers = load_csv("customers.csv")
    restaurants = load_csv("restaurants.csv")
    interactions = load_csv("interactions.csv")
    orders = load_csv("orders.csv")
    return customers, restaurants, interactions, orders


# ============================================================
# HEADER
# ============================================================

st.title("🍔 Zomato2 AI Intelligence Dashboard")

st.caption(
    "AI-powered food delivery analytics, predictions, "
    "recommendations and customer support."
)

st.info(
    "Demo dashboard using project datasets and trained models. "
    "Predictions are estimates, not live Zomato operational data."
)


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:
    st.title("🍔 Zomato2")
    st.caption("AI Food Delivery Platform")

    page = st.radio(
        "Navigation",
        [
            "Overview",
            "ETA Prediction",
            "Cancellation Risk",
            "Customer Segmentation",
            "Anomaly Detection",
            "Restaurant Recommendations",
            "AI Customer Support",
        ],
    )

    st.divider()
    st.caption("Project Capstone — Parts A to D")


# ============================================================
# LOAD DATA
# ============================================================

try:
    customers, restaurants, interactions, orders = (
        get_dashboard_data()
    )
except Exception as error:
    st.error(f"Unable to load project datasets: {error}")
    st.stop()


# ============================================================
# OVERVIEW
# ============================================================

if page == "Overview":

    st.header("Project Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Customers", f"{len(customers):,}")
    col2.metric("Restaurants", f"{len(restaurants):,}")
    col3.metric("Ratings", f"{len(interactions):,}")
    col4.metric("Historical Orders", f"{len(orders):,}")

    st.divider()

    st.subheader("Part B — Model Performance")

    try:
        eta_metrics = load_eta_metrics()

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "ETA MAE",
            f"{eta_metrics['test_mae']:.2f} min",
        )

        col2.metric(
            "ETA RMSE",
            f"{eta_metrics['test_rmse']:.2f} min",
        )

        col3.metric(
            "ETA R²",
            f"{eta_metrics['test_r2']:.4f}",
        )

        st.caption(
            f"ETA model: {eta_metrics['selected_model']} | "
            f"Test rows: {eta_metrics['test_rows']:,}"
        )

    except Exception as error:
        st.warning(f"ETA evaluation report unavailable: {error}")

    st.divider()

    st.subheader("Part C — Customer Intelligence")

    col1, col2, col3 = st.columns(3)

    col1.metric("Customer Segments", "3")
    col2.metric("Restaurant Recommendations", "80")
    col3.metric("Ratings Dataset Sparsity", "91.78%")

    st.divider()

    st.subheader("Part C — Anomaly Detection")

    st.write(
        "Historical Isolation Forest evaluation: "
        "120 anomalies detected from 11,960 orders."
    )

    st.divider()

    st.subheader("Part D — AI Customer Support")

    st.write(
        "Groq-powered support chatbot connected to "
        "SQLite order records and ChromaDB FAQ retrieval."
    )

    st.success("Dashboard datasets loaded successfully.")


# ============================================================
# ETA PREDICTION
# ============================================================

elif page == "ETA Prediction":

    st.header("🚚 Delivery Time Prediction")

    st.write(
        "Enter hypothetical order information to estimate "
        "delivery time using the trained ETA pipeline."
    )

    try:
        eta_model, cancel_model = get_prediction_models()

        with st.form("eta_form"):

            col1, col2, col3 = st.columns(3)

            with col1:
                city = st.selectbox(
                    "City",
                    ["Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune"],
                )

                restaurant_id = st.selectbox(
                    "Restaurant",
                    restaurants["restaurant_id"].tolist(),
                    format_func=lambda x: (
                        f"{x} - "
                        f"{restaurants.loc[
                            restaurants['restaurant_id'] == x,
                            'cuisine'
                        ].iloc[0]}"
                    ),
                )

                items = st.number_input(
                    "Number of Items",
                    min_value=1,
                    max_value=39,
                    value=2,
                )

            with col2:
                order_value = st.number_input(
                    "Order Value (₹)",
                    min_value=60.0,
                    max_value=39937.0,
                    value=450.0,
                )

                distance = st.number_input(
                    "Distance (km)",
                    min_value=0.4,
                    max_value=18.0,
                    value=4.0,
                )

                prep_time = st.number_input(
                    "Preparation Time (minutes)",
                    min_value=1.0,
                    max_value=120.0,
                    value=25.0,
                )

            with col3:
                rider_load = st.number_input(
                    "Rider Load",
                    min_value=0,
                    max_value=9,
                    value=2,
                )

                weather = st.selectbox(
                    "Weather",
                    ["clear", "rain", "heavy_rain"],
                )

                payment_mode = st.selectbox(
                    "Payment Mode",
                    ["card", "cod", "upi", "wallet"],
                )

            col1, col2 = st.columns(2)

            with col1:
                promo_used = st.selectbox(
                    "Promotion Used?",
                    [0, 1],
                    format_func=lambda x: "Yes" if x else "No",
                )

            with col2:
                order_date = st.date_input(
                    "Order Date",
                    value=date.today(),
                )

            order_time = st.time_input(
                "Order Time",
                value=time(19, 0),
            )

            submitted = st.form_submit_button(
                "Predict Delivery Time",
                type="primary",
            )

        if submitted:

            restaurant_row = restaurants.loc[
                restaurants["restaurant_id"] == restaurant_id
            ].iloc[0]

            order_timestamp = datetime.combine(
                order_date,
                order_time,
            )

            raw_order = pd.DataFrame([{
                "order_id": "DASHBOARD_ORDER",
                "customer_id": 1,
                "restaurant_id": restaurant_id,
                "order_ts": order_timestamp,
                "city": city,
                "items": items,
                "order_value_inr": order_value,
                "distance_km": distance,
                "prep_time_min": prep_time,
                "rider_load": rider_load,
                "weather": weather,
                "payment_mode": payment_mode,
                "promo_used": promo_used,
                "cancelled": 0,
                "refund_issued": 0,
                "is_value_outlier": 0,
            }])

            expected_columns = list(
                eta_model.feature_names_in_
            )

            raw_order = raw_order[expected_columns]

            eta = predict_eta(raw_order, eta_model)

            st.divider()
            st.subheader("ETA Prediction Result")

            st.metric(
                "Estimated Delivery Time",
                f"{eta:.1f} minutes",
            )

            st.write(
                f"Selected restaurant cuisine: "
                f"{restaurant_row['cuisine']}"
            )

            st.caption(
                "This is a model estimate for hypothetical input. "
                "It is not a live delivery tracking result."
            )

    except Exception as error:
        st.error(f"ETA prediction error: {error}")


# ============================================================
# CANCELLATION RISK
# ============================================================

elif page == "Cancellation Risk":

    st.header("⚠️ Order Cancellation Risk")

    st.write(
        "Estimate cancellation probability using the "
        "trained Logistic Regression pipeline."
    )

    try:
        eta_model, cancel_model = get_prediction_models()
        threshold_data = load_cancel_threshold()

        threshold = threshold_data["threshold"]

        with st.form("cancel_form"):

            col1, col2, col3 = st.columns(3)

            with col1:
                city = st.selectbox(
                    "City",
                    ["Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune"],
                )

                restaurant_id = st.selectbox(
                    "Restaurant ID",
                    restaurants["restaurant_id"].tolist(),
                )

                items = st.number_input(
                    "Number of Items",
                    min_value=1,
                    max_value=39,
                    value=2,
                )

            with col2:
                order_value = st.number_input(
                    "Order Value (₹)",
                    min_value=60.0,
                    max_value=39937.0,
                    value=450.0,
                )

                distance = st.number_input(
                    "Distance (km)",
                    min_value=0.4,
                    max_value=18.0,
                    value=4.0,
                )

                prep_time = st.number_input(
                    "Preparation Time",
                    min_value=1.0,
                    max_value=120.0,
                    value=25.0,
                )

            with col3:
                rider_load = st.number_input(
                    "Rider Load",
                    min_value=0,
                    max_value=9,
                    value=2,
                )

                weather = st.selectbox(
                    "Weather",
                    ["clear", "rain", "heavy_rain"],
                )

                payment_mode = st.selectbox(
                    "Payment Mode",
                    ["card", "cod", "upi", "wallet"],
                )

            promo_used = st.selectbox(
                "Promotion Used?",
                [0, 1],
            )

            order_date = st.date_input(
                "Order Date",
                value=date.today(),
            )

            order_time = st.time_input(
                "Order Time",
                value=time(19, 0),
            )

            delivery_time = st.number_input(
                "Delivery Time Estimate (minutes)",
                min_value=1.0,
                max_value=180.0,
                value=40.0,
            )

            submitted = st.form_submit_button(
                "Calculate Cancellation Risk",
                type="primary",
            )

        if submitted:

            raw_order = pd.DataFrame([{
                "order_id": "DASHBOARD_ORDER",
                "customer_id": 1,
                "restaurant_id": restaurant_id,
                "order_ts": datetime.combine(
                    order_date,
                    order_time,
                ),
                "city": city,
                "items": items,
                "order_value_inr": order_value,
                "distance_km": distance,
                "prep_time_min": prep_time,
                "rider_load": rider_load,
                "weather": weather,
                "payment_mode": payment_mode,
                "promo_used": promo_used,
                "delivery_time_min": delivery_time,
                "refund_issued": 0,
                "is_value_outlier": 0,
            }])

            expected_columns = list(
                cancel_model.feature_names_in_
            )

            raw_order = raw_order[expected_columns]

            result = predict_cancellation(
                raw_order,
                cancel_model,
            )

            probability = result["probability"]
            high_risk = result["high_risk"]

            st.divider()

            col1, col2 = st.columns(2)

            col1.metric(
                "Cancellation Probability",
                f"{probability * 100:.2f}%",
            )

            col2.metric(
                "Selected Threshold",
                f"{threshold * 100:.0f}%",
            )

            if high_risk:
                st.error(
                    "High cancellation risk: probability "
                    "is at or above the selected threshold."
                )
            else:
                st.success(
                    "Lower cancellation risk: probability "
                    "is below the selected threshold."
                )

            st.progress(
                min(max(probability, 0.0), 1.0)
            )

            st.caption(
                "This is a model-based risk estimate, "
                "not a confirmed cancellation."
            )

    except Exception as error:
        st.error(f"Cancellation prediction error: {error}")


# ============================================================
# CUSTOMER SEGMENTATION
# ============================================================

elif page == "Customer Segmentation":

    st.header("👥 Customer Segmentation")

    st.write(
        "Explore the three customer segments discovered "
        "by the Part C KMeans model."
    )

    try:
        segmented_customers, scaler, model = (
            get_segmentation_model()
        )

        segment_counts = (
            segmented_customers["segment_name"]
            .value_counts()
        )

        st.subheader("Segment Distribution")

        st.bar_chart(segment_counts)

        st.subheader("Segment Profiles")

        profile = (
            segmented_customers.groupby("segment_name")[
                FEATURES
            ]
            .mean()
            .round(2)
        )

        st.dataframe(
            profile,
            use_container_width=True,
        )

        st.subheader("Customer Records")

        st.dataframe(
            segmented_customers[
                [
                    "customer_id",
                    "segment_name",
                    "monthly_orders",
                    "avg_order_value_inr",
                    "promo_share",
                    "late_night_share",
                    "business_action",
                ]
            ],
            use_container_width=True,
        )

        st.divider()

        st.subheader("Predict a New Customer Segment")

        with st.form("segment_form"):

            monthly_orders = st.number_input(
                "Monthly Orders",
                min_value=0.0,
                max_value=100.0,
                value=5.0,
            )

            avg_order_value = st.number_input(
                "Average Order Value (₹)",
                min_value=0.0,
                max_value=10000.0,
                value=400.0,
            )

            promo_share = st.slider(
                "Promotion Share",
                0.0,
                1.0,
                0.2,
            )

            late_night_share = st.slider(
                "Late-Night Order Share",
                0.0,
                1.0,
                0.1,
            )

            submitted = st.form_submit_button(
                "Predict Customer Segment",
                type="primary",
            )

        if submitted:

            new_customer = pd.DataFrame([{
                "monthly_orders": monthly_orders,
                "avg_order_value_inr": avg_order_value,
                "promo_share": promo_share,
                "late_night_share": late_night_share,
            }])

            segment = int(
                predict_customer_segment(
                    new_customer,
                    scaler,
                    model,
                )[0]
            )

            segment_info = BUSINESS_ACTIONS[segment]

            st.success(
                f"Predicted Segment: "
                f"{segment_info['segment_name']}"
            )

            st.write(
                "**Suggested Business Action:** "
                f"{segment_info['business_action']}"
            )

    except Exception as error:
        st.error(f"Segmentation error: {error}")


# ============================================================
# ANOMALY DETECTION
# ============================================================

elif page == "Anomaly Detection":

    st.header("🔍 Order Anomaly Detection")

    st.write(
        "Detect unusual historical orders using "
        "the Isolation Forest model from Part C."
    )

    try:
        imputer, anomaly_model = get_anomaly_model()

        raw_orders = pd.read_csv(
            PROJECT_ROOT / "data" / "orders.csv",
            keep_default_na=False,
            na_values=[""],
        )

        from src.cleaning import clean_orders

        clean_data = clean_orders(raw_orders)

        results = detect_anomalies(
            clean_data,
            imputer,
            anomaly_model,
        )

        anomaly_count = int(
            results["anomaly_flag"].sum()
        )

        normal_count = len(results) - anomaly_count

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Orders",
            f"{len(results):,}",
        )

        col2.metric(
            "Normal Orders",
            f"{normal_count:,}",
        )

        col3.metric(
            "Detected Anomalies",
            f"{anomaly_count:,}",
        )

        st.subheader("Order Status Distribution")

        st.bar_chart(
            results["anomaly_status"].value_counts()
        )

        st.subheader("Detected Unusual Orders")

        anomalies = results[
            results["anomaly_flag"] == 1
        ].sort_values("anomaly_score")

        st.dataframe(
            anomalies,
            use_container_width=True,
        )

        st.caption(
            "These are historical dataset findings, "
            "not live fraud or operational alerts."
        )

    except Exception as error:
        st.error(f"Anomaly detection error: {error}")


# ============================================================
# RESTAURANT RECOMMENDATIONS
# ============================================================

elif page == "Restaurant Recommendations":

    st.header("🍽️ Restaurant Recommendations")

    st.write(
        "Recommend restaurants using the Part C "
        "item-based collaborative filtering model."
    )

    try:
        recommendation_model = get_recommendation_model()

        user_ids = sorted(
            interactions["user_id"].unique().tolist()
        )

        selected_user = st.selectbox(
            "Select Customer ID",
            user_ids,
        )

        top_n = st.slider(
            "Number of Recommendations",
            min_value=1,
            max_value=10,
            value=5,
        )

        if st.button(
            "Get Restaurant Recommendations",
            type="primary",
        ):

            recommendations = recommend_restaurants(
                selected_user,
                recommendation_model,
                top_n=top_n,
            )

            if not recommendations:
                st.warning(
                    "No recommendations available for this customer."
                )

            else:

                recommendation_df = pd.DataFrame(
                    recommendations
                )

                recommendation_df = recommendation_df.merge(
                    restaurants[
                        [
                            "restaurant_id",
                            "cuisine",
                            "rating",
                            "price_tier",
                        ]
                    ],
                    on="restaurant_id",
                    how="left",
                )

                recommendation_df = (
                    recommendation_df.rename(columns={
                        "restaurant_id": "Restaurant ID",
                        "predicted_rating": "Predicted Rating",
                        "cuisine": "Cuisine",
                        "rating": "Actual Restaurant Rating",
                        "price_tier": "Price Tier",
                    })
                )

                st.success(
                    f"Top recommendations for Customer "
                    f"{selected_user}"
                )

                st.dataframe(
                    recommendation_df,
                    use_container_width=True,
                )

                st.caption(
                    "Predicted ratings are model estimates, "
                    "not actual customer reviews."
                )

    except Exception as error:
        st.error(f"Recommendation error: {error}")


# ============================================================
# AI CUSTOMER SUPPORT CHATBOT
# ============================================================

elif page == "AI Customer Support":

    st.header("🤖 Zomato2 AI Customer Support")

    st.caption(
        "Groq AI + ChromaDB FAQ retrieval + SQLite order lookup"
    )

    from src.chatbot import chatbot_response

    if "messages" not in st.session_state:
        st.session_state.messages = []

    order_id = st.text_input(
        "Order ID (optional)",
        placeholder="Example: ZOM1001",
    )

    col1, col2 = st.columns([1, 5])

    with col1:
        if st.button("Clear Chat"):
            st.session_state.messages = []
            st.rerun()

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    user_input = st.chat_input(
        "How can I help you today?"
    )

    if user_input:

        st.session_state.messages.append({
            "role": "user",
            "content": user_input,
        })

        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):

            with st.spinner("AI is thinking..."):

                response = chatbot_response(
                    user_input,
                    order_id=order_id.strip() or None,
                )

                st.markdown(response)

        st.session_state.messages.append({
            "role": "assistant",
            "content": response,
        })


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Zomato2 AI Capstone | Parts A–D | "
    "Local demonstration dashboard"
)
