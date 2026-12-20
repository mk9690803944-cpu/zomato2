import json
from collections import deque
from threading import Lock
import time

_lock = Lock()
_total_predictions = 0
_total_errors = 0
_cancel_flags = deque(maxlen=100)
_latencies = deque(maxlen=1000)


def record_prediction(latency_ms, endpoint, flagged=None, error=False):
    global _total_predictions, _total_errors

    with _lock:
        _total_predictions += 1

        if error:
            _total_errors += 1

        if endpoint == "/predict/cancel-risk" and flagged is not None:
            _cancel_flags.append(bool(flagged))

        _latencies.append(float(latency_ms))


def get_metrics():
    with _lock:
        latencies = sorted(_latencies)

        def percentile(value):
            if not latencies:
                return 0.0
            index = round((len(latencies) - 1) * value)
            return round(latencies[index], 3)

        return {
            "total_predictions": _total_predictions,
            "total_errors": _total_errors,
            "cancel_flag_share_last_100": (
                sum(_cancel_flags) / len(_cancel_flags)
                if _cancel_flags else 0.0
            ),
            "latency_ms": {
                "count": len(latencies),
                "p50": percentile(0.50),
                "p95": percentile(0.95),
                "p99": percentile(0.99),
            },
        }




    import json
from datetime import datetime, timezone
from pathlib import Path

LOG_FILE = Path(__file__).resolve().parents[1] / "logs" / "predictions.jsonl"


def write_prediction_log(endpoint, prediction, confidence, latency_ms):
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_version": "1.0.0",
        "endpoint": endpoint,
        "prediction": prediction,
        "confidence": confidence,
        "latency_ms": round(float(latency_ms), 3),
    }

    with LOG_FILE.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record) + "\n")