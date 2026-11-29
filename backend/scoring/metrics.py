"""Prometheus HTTP and business metrics registry for TalentGraph AI."""

import time
from typing import Callable

from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    REGISTRY,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

# Custom business metrics
CACHE_HITS_TOTAL = Counter(
    "talentgraph_cache_hits_total",
    "Total number of in-memory candidate cache hits",
    ["endpoint"],
)

CACHE_MISSES_TOTAL = Counter(
    "talentgraph_cache_misses_total",
    "Total number of in-memory candidate cache misses requiring DB reload",
    ["endpoint"],
)

HONEYPOT_FLAGS_TOTAL = Counter(
    "talentgraph_honeypot_flags_total",
    "Total number of honeypot candidate flags triggered",
    ["source"],
)

CANDIDATES_SCORED_TOTAL = Counter(
    "talentgraph_candidates_scored_total",
    "Total number of candidates dynamically scored",
)

CACHE_SIZE_GAUGE = Gauge(
    "talentgraph_cache_candidates_loaded",
    "Number of candidate records currently held in the in-memory cache",
)

# Standard HTTP telemetry metrics (compatible with prometheus-fastapi-instrumentator)
HTTP_REQUESTS_TOTAL = Counter(
    "http_requests_total",
    "Total number of HTTP requests by method, handler, and status",
    ["method", "handler", "status"],
)

HTTP_REQUEST_DURATION_SECONDS = Histogram(
    "http_request_duration_seconds",
    "HTTP request duration in seconds",
    ["method", "handler"],
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)

INTERNAL_HOSTS = {"127.0.0.1", "::1", "localhost", "testclient"}


def is_internal_request(request: Request, expected_token: str | None = None) -> bool:
    """Verify that a /metrics scrape originates from internal monitoring or carries a valid token."""
    if expected_token:
        auth_header = request.headers.get("Authorization", "")
        token_header = request.headers.get("X-Metrics-Token", "")
        if auth_header == f"Bearer {expected_token}" or token_header == expected_token:
            return True
        return False

    forwarded_for = request.headers.get("X-Forwarded-For")
    if forwarded_for:
        client_ip = forwarded_for.split(",")[0].strip()
    else:
        client_ip = request.client.host if request.client else ""

    if client_ip in INTERNAL_HOSTS:
        return True
    if client_ip.startswith(("10.", "192.168.", "172.16.", "172.17.", "172.18.", "172.19.", "172.2", "172.30.", "172.31.")):
        return True
    return False


def setup_observability(app: FastAPI, metrics_token_env: str = "METRICS_API_KEY") -> None:
    """Instrument FastAPI app with HTTP and custom Prometheus metrics and expose secured /metrics."""
    import os

    # Use prometheus-fastapi-instrumentator if installed, alongside our standard HTTP metrics
    try:
        from prometheus_fastapi_instrumentator import Instrumentator  # type: ignore[import-not-found]

        Instrumentator().instrument(app)
    except ImportError:
        pass

    @app.middleware("http")
    async def prometheus_http_middleware(request: Request, call_next: Callable):
        path = request.url.path
        method = request.method
        t0 = time.perf_counter()
        response = await call_next(request)
        elapsed = time.perf_counter() - t0
        status_code = str(response.status_code)
        HTTP_REQUESTS_TOTAL.labels(method=method, handler=path, status=status_code).inc()
        HTTP_REQUEST_DURATION_SECONDS.labels(method=method, handler=path).observe(elapsed)
        return response

    @app.get("/metrics", include_in_schema=False)
    def metrics_endpoint(request: Request):
        expected_token = os.getenv(metrics_token_env)
        if not is_internal_request(request, expected_token=expected_token):
            raise HTTPException(
                status_code=403,
                detail="Forbidden: /metrics endpoint is restricted to internal monitoring.",
            )
        payload = generate_latest(REGISTRY)
        return Response(content=payload, media_type=CONTENT_TYPE_LATEST)
