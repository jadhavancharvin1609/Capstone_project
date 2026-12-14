"""In-process request counters, cancel-risk gauge, and latency distribution."""
from __future__ import annotations
from collections import deque
from threading import Lock

_lock = Lock()
_total_predictions = 0
_total_errors = 0
_cancel_flags: deque[int] = deque(maxlen=100)
_latencies: deque[float] = deque(maxlen=10000)

def record_request(latency_ms: float, *, error: bool = False, cancel_flag: int | None = None) -> None:
    global _total_predictions, _total_errors
    with _lock:
        _total_predictions += 1
        if error:
            _total_errors += 1
        if cancel_flag is not None:
            _cancel_flags.append(int(cancel_flag))
        _latencies.append(float(latency_ms))

def record_error() -> None:
    global _total_errors
    with _lock:
        _total_errors += 1

def snapshot() -> dict:
    with _lock:
        return {
            "total_predictions": _total_predictions,
            "total_errors": _total_errors,
            "cancel_flagged_share_last_100": (sum(_cancel_flags) / len(_cancel_flags)) if _cancel_flags else 0.0,
            "cancel_risk_observations": len(_cancel_flags),
            "latency_ms": list(_latencies),
        }

def reset() -> None:
    """Reset metrics for reproducible local verification only."""
    global _total_predictions, _total_errors
    with _lock:
        _total_predictions = _total_errors = 0
        _cancel_flags.clear()
        _latencies.clear()
