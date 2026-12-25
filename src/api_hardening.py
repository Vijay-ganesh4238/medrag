import json
import logging
import os
import secrets
import time
import uuid
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

logger = logging.getLogger("medrag.api")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

PUBLIC_PATHS = {"/health", "/docs", "/openapi.json", "/redoc"}


def attach_api_hardening(app: FastAPI) -> None:
    """Attach latency headers, request IDs, structured JSON logs, and optional X-API-Key auth."""

    @app.middleware("http")
    async def medrag_hardening_middleware(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        start = time.perf_counter()

        expected_key = os.getenv("MEDRAG_API_KEY", "").strip()
        if expected_key and request.url.path not in PUBLIC_PATHS:
            provided_key = request.headers.get("X-API-Key", "")
            if not secrets.compare_digest(provided_key, expected_key):
                elapsed = time.perf_counter() - start
                logger.warning(
                    json.dumps(
                        {
                            "event": "auth_rejected",
                            "request_id": request_id,
                            "method": request.method,
                            "path": request.url.path,
                            "status_code": 401,
                            "process_time_ms": round(elapsed * 1000, 2),
                        }
                    )
                )
                return JSONResponse(
                    status_code=401,
                    content={"detail": "Invalid or missing X-API-Key header"},
                    headers={
                        "X-Request-ID": request_id,
                        "X-Process-Time": f"{elapsed:.4f}",
                    },
                )

        response = await call_next(request)
        elapsed = time.perf_counter() - start
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time"] = f"{elapsed:.4f}"

        logger.info(
            json.dumps(
                {
                    "event": "http_request",
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": response.status_code,
                    "process_time_ms": round(elapsed * 1000, 2),
                }
            )
        )
        return response
