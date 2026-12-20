# Zomato2 — AI Food Delivery Platform

## Project Overview

Zomato2 is an AI-powered food delivery analytics and demonstration platform developed as a machine learning capstone project.

It combines data analysis, predictive modelling, customer intelligence, anomaly detection, restaurant recommendations, AI customer support and model deployment.

**Project status:** Parts A–E

> This is a local capstone demonstration using project datasets and trained models. Predictions are estimates, not live Zomato operational data.

## Main Features

- ETA prediction using machine learning.
- Order cancellation risk prediction.
- Customer segmentation.
- Anomaly detection.
- Restaurant recommendations.
- AI customer support using Groq and ChromaDB.
- FastAPI prediction and support endpoints.
- Streamlit intelligence dashboard.
- Docker-based API deployment.
- Model monitoring and drift detection.
- Fairness, privacy and human oversight documentation.

## Technology Stack

| Area | Technology |
|---|---|
| Language | Python |
| Data analysis | Pandas, NumPy |
| Machine learning | Scikit-learn |
| Deep learning | PyTorch |
| Dashboard | Streamlit |
| API | FastAPI |
| API server | Uvicorn |
| AI support | Groq |
| Retrieval | ChromaDB |
| Testing | Pytest, FastAPI TestClient |
| Deployment | Docker |
| Version control | Git and GitHub |

## Project Structure

```text
zomato2/
├── app/
│   ├── main.py
│   └── streamlit_app.py
├── data/
├── docs/
│   ├── decisions.md
│   ├── model_card_eta.md
│   ├── model_card_cancel_risk.md
│   └── verification_log.md
├── mlops/
│   ├── drift.py
│   ├── monitoring.py
│   └── pipeline_gates.py
├── models/
├── reports/
├── src/
│   └── dashboard/
├── tests/
│   ├── api_checks.py
│   ├── drift_checks.py
│   └── fairness_checks.py
├── Dockerfile
├── requirements.txt
└── README.md
```

## Capstone Parts

### Part A — Data Cleaning and Statistical Audit

- Data inspection and cleaning.
- Duplicate removal and data validation.
- Missing value handling.
- Training and testing split.
- Outlier detection.
- Statistical analysis and visualisation.
- City and weather analysis.

### Part B — Machine Learning

- ETA prediction using Lasso regression.
- Cancellation risk prediction using Logistic Regression.
- Model evaluation using appropriate metrics.
- Business-cost-based cancellation threshold selection.

**Final model results:**

| Metric | Result |
|---|---:|
| ETA MAE | 4.1466 minutes |
| ETA RMSE | 5.5805 minutes |
| ETA R² | 0.8568 |
| Cancellation ROC-AUC | 0.7621 |
| Cancellation PR-AUC | 0.2555 |
| Selected cancellation threshold | 0.11 |

### Part C — Customer Intelligence

- K-Means customer segmentation.
- PCA-based visualisation.
- Isolation Forest anomaly detection.
- Restaurant recommendation system.

### Part D — AI Customer Support

- Groq-powered chatbot.
- ChromaDB FAQ retrieval.
- SQLite order lookup.
- Retrieval confidence checks.
- Prompt injection and response guardrails.

### Part E — Serving and Responsible AI

- FastAPI endpoints.
- Request validation.
- Docker packaging.
- Release gates.
- Structured prediction logging.
- API monitoring and latency measurement.
- Statistical drift detection using KS and PSI.
- City-level fairness evaluation.
- Privacy classification.
- ETA and cancellation model cards.
- Human oversight policy.

## Installation

Clone the repository:

```bash
git clone https://github.com/mk9690803944-cpu/zomato2.git
cd zomato2
```

Create and activate a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Configure environment variables in a local `.env` file. Add the required Groq API key:

```text
GROQ_API_KEY=your_groq_api_key
```

Do not commit `.env` or expose API keys.

## Run the Streamlit Dashboard

```bash
python -m streamlit run app/streamlit_app.py
```

Open the local URL displayed by Streamlit.

## Run the FastAPI Application

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

API documentation:

```text
http://localhost:8000/docs
```

Health check:

```text
http://localhost:8000/health
```

Available endpoints include:

- `GET /`
- `GET /health`
- `GET /info`
- `GET /metrics`
- `POST /predict/eta`
- `POST /predict/cancel-risk`
- `POST /support/ask`

## Run Verification Tests

API checks:

```bash
python -m tests.api_checks
```

Drift checks:

```bash
python -m tests.drift_checks
```

Fairness checks:

```bash
python -m tests.fairness_checks
```

Release gates:

```bash
python -m mlops.pipeline_gates
```

## Docker Deployment

Build the Docker image:

```bash
docker build -t zomato2-api .
```

Run the API container:

```bash
docker run -d --name zomato2-api --env-file .env -p 8001:8000 zomato2-api
```

Check container health:

```bash
curl http://localhost:8001/health
```

Open API documentation:

```text
http://localhost:8001/docs
```

## Monitoring and Responsible AI

The project includes:

- Prediction logs without raw customer identifiers.
- Prediction latency monitoring.
- P50, P95 and P99 latency metrics.
- Numeric drift detection using KS and PSI.
- Categorical weather drift detection.
- City-level fairness analysis.
- Human review for high cancellation-risk orders.
- Model limitations and intended-use documentation.

The cancellation model supports human decision-making. It must not automatically cancel or penalise customers.

## Reports and Documentation

Important project outputs are stored in:

- `reports/` — Analysis, model evaluation, fairness and drift results.
- `docs/` — Model cards, decisions and verification evidence.
- `logs/` — Structured prediction logs.

## Limitations

- The datasets are demonstration datasets, not live Zomato production data.
- Predictions depend on the quality and distribution of the training data.
- Model performance may change under data drift.
- Human review is required for consequential cancellation-risk decisions.
- The dashboard is a local demonstration application.

## Author and Repository

GitHub repository:

https://github.com/mk9690803944-cpu/zomato2

**Zomato2 AI Food Delivery Platform — Capstone Project, Parts A–E.**