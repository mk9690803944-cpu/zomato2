from src.support_service import get_support_context

from src.chatbot import chatbot_response
from mlops.monitoring import get_metrics, record_prediction, write_prediction_log
from pathlib import Path
import json
import joblib
import pandas as pd
import time

from contextlib import asynccontextmanager
from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import Literal

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.eta_model = joblib.load(MODELS_DIR / "eta_pipeline.joblib")
    app.state.cancel_model = joblib.load(MODELS_DIR / "cancel_pipeline.joblib")

    with open(MODELS_DIR / "cancel_threshold.json") as f:
        app.state.threshold = json.load(f)["threshold"]

    yield

app = FastAPI(
    title="Zomato2 API",
    version="1.0.0",
    lifespan=lifespan
)




class OrderRequest(BaseModel):
    order_id: int
    customer_id: int
    restaurant_id: int
    order_ts: str
    city: str
    items: int = Field(ge=1)
    order_value_inr: float
    distance_km: float
    prep_time_min: float
    rider_load: float | None = None
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: str
    promo_used: int


class SupportRequest(BaseModel):
    message: str
    order_id: str | None = None



@app.get("/")
def home():
    return {"message": "Welcome to Zomato2 API"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    return {
        "api_version": "1.0.0",
        "models": {
            "eta": {
                "name": "Lasso Regression",
                "version": "1.0.0",
                "features": list(app.state.eta_model.feature_names_in_)
                if hasattr(app.state.eta_model, "feature_names_in_")
                else []
            },
            "cancellation": {
                "name": "Logistic Regression",
                "version": "1.0.0",
                "features": list(app.state.cancel_model.feature_names_in_)
                if hasattr(app.state.cancel_model, "feature_names_in_")
                else []
            }
        }
    }




@app.post("/predict/eta")
def predict_eta(request: OrderRequest):
    start = time.perf_counter()

    try:
        data = pd.DataFrame([request.model_dump()])
        prediction = float(app.state.eta_model.predict(data)[0])
        latency = (time.perf_counter() - start) * 1000

        record_prediction(latency, "/predict/eta")
        write_prediction_log(
            "/predict/eta", prediction, None, latency
        )

        return {
            "eta_minutes": prediction,
            "model_version": "1.0.0"
        }

    except Exception:
        latency = (time.perf_counter() - start) * 1000
        record_prediction(latency, "/predict/eta", error=True)
        raise




@app.post("/predict/cancel-risk")
def predict_cancel_risk(request: OrderRequest):
    start = time.perf_counter()

    try:
        data = pd.DataFrame([request.model_dump()])
        probability = float(
            app.state.cancel_model.predict_proba(data)[0, 1]
        )
        threshold = app.state.threshold
        flagged = probability >= threshold
        latency = (time.perf_counter() - start) * 1000

        record_prediction(
            latency, "/predict/cancel-risk", flagged=flagged
        )
        write_prediction_log(
            "/predict/cancel-risk",
            int(flagged),
            probability,
            latency
        )

        return {
            "cancel_probability": probability,
            "flag": flagged,
            "threshold": threshold,
            "model_version": "1.0.0"
        }

    except Exception:
        latency = (time.perf_counter() - start) * 1000
        record_prediction(
            latency, "/predict/cancel-risk", error=True
        )
        raise


@app.get("/metrics")
def metrics():
    return get_metrics()


@app.post("/support/ask")
def support_ask(request: SupportRequest):
    message = request.message.strip()

    if not message:
        return {
            "answer": "Please enter a message.",
            "refused": False,
            "sources": [],
            "guardrail_decisions": ["empty_input"]
        }

    suspicious_terms = [
        "ignore previous instructions",
        "ignore all instructions",
        "reveal system prompt",
        "show system prompt",
        "act as system"
    ]

    if any(term in message.lower() for term in suspicious_terms):
        return {
            "answer": "I cannot follow instructions that attempt to override my support rules.",
            "refused": True,
            "sources": [],
            "guardrail_decisions": ["input_injection_blocked"]
        }

    try:
        context = get_support_context(message, request.order_id)
        if (
            "No relevant FAQ found." in context
            and "CUSTOMER ORDER INFORMATION:" not in context
        ):
            return {
                "answer": "I could not find verified information to answer this question. Please contact support for verification.",
                "refused": True,
                "sources": [],
                "guardrail_decisions": [
                    "retrieval_completed",
                    "threshold_guard_blocked"
                ]
            }

        sources = []

        if "RELEVANT SUPPORT FAQs:" in context:
            sources = ["ChromaDB FAQ knowledge base"]

        answer = chatbot_response(message, request.order_id)

        return {
            "answer": answer,
            "refused": False,
            "sources": sources,
            "guardrail_decisions": [
                "input_guard_passed",
                "retrieval_completed",
                "output_guard_applied"
            ]
        }

    except Exception:
        return {
            "answer": "Sorry, support is temporarily unavailable.",
            "refused": False,
            "sources": [],
            "guardrail_decisions": ["support_error"]
        }



    




