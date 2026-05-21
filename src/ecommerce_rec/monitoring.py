from __future__ import annotations

import time
from contextlib import contextmanager

from prometheus_client import Counter, Gauge, Histogram

REQUEST_COUNT = Counter(
    "recommendation_requests_total",
    "Total number of recommendation requests",
    ["endpoint", "status"],
)
REQUEST_LATENCY = Histogram(
    "recommendation_request_latency_seconds",
    "Recommendation request latency in seconds",
    ["endpoint"],
)
RECOMMENDATIONS_RETURNED = Counter(
    "recommendations_returned_total",
    "Total number of recommended items returned by the service",
)
COLD_START_REQUESTS = Counter(
    "cold_start_requests_total",
    "Requests without known user history or explicit history",
)
MODEL_INFO = Gauge(
    "model_info",
    "Static model info exposed as labels",
    ["model_version", "model_type"],
)


@contextmanager
def observe_request(endpoint: str):
    start = time.perf_counter()
    try:
        yield
        REQUEST_COUNT.labels(endpoint=endpoint, status="success").inc()
    except Exception:
        REQUEST_COUNT.labels(endpoint=endpoint, status="error").inc()
        raise
    finally:
        REQUEST_LATENCY.labels(endpoint=endpoint).observe(time.perf_counter() - start)
