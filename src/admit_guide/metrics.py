"""Prometheus metrics shared by the API and the UI."""

from prometheus_client import Counter, Histogram

REQUESTS = Counter("admitguide_requests_total", "Requests handled", ["endpoint", "status"])
LATENCY = Histogram("admitguide_request_seconds", "Request latency in seconds", ["endpoint"])
ERRORS = Counter("admitguide_errors_total", "Requests rejected as invalid", ["endpoint"])
PREDICTED_PROB = Histogram(
    "admitguide_predicted_probability",
    "Distribution of predicted admit probabilities (watch for drift)",
    buckets=[0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0],
)
FEEDBACK = Counter("admitguide_feedback_total", "Feedback submitted", ["rating"])
UI_ACTIONS = Counter("admitguide_ui_actions_total", "UI actions", ["action"])
