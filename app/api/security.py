"""Network access policy for the local API.

The terminal runs on the trader's machine, so the threats are browser-borne:
any website open in the same browser can send requests to ``127.0.0.1:8000``.

* CORS is limited to an explicit origin allowlist, so other sites cannot read
  API responses.
* ``Host`` is checked against an allowlist, which defeats DNS rebinding.
* State-changing requests (POST/PUT/PATCH/DELETE) coming from a browser must be
  same-origin or from an allowlisted origin. Non-browser clients (curl,
  scripts, tests) send no ``Origin`` header and are unaffected.
"""

from __future__ import annotations

import os
from typing import Awaitable, Callable
from urllib.parse import urlsplit

from fastapi import Request, Response
from fastapi.responses import JSONResponse

DEFAULT_ALLOWED_ORIGINS = (
    "http://127.0.0.1:8000",
    "http://localhost:8000",
    "http://127.0.0.1:5173",
    "http://localhost:5173",
)
DEFAULT_ALLOWED_HOSTS = ("127.0.0.1", "localhost", "backend")
UNSAFE_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})


def _env_list(name: str, default: tuple[str, ...]) -> list[str]:
    raw_value = os.getenv(name, "")
    values = [item.strip() for item in raw_value.split(",") if item.strip()]
    return values or list(default)


def allowed_origins() -> list[str]:
    return [origin.rstrip("/").lower() for origin in _env_list(
        "CORS_ALLOWED_ORIGINS", DEFAULT_ALLOWED_ORIGINS
    )]


def allowed_hosts() -> list[str]:
    return _env_list("ALLOWED_HOSTS", DEFAULT_ALLOWED_HOSTS)


def is_trusted_origin(origin: str, request_host: str, origins: list[str]) -> bool:
    normalized = origin.strip().rstrip("/").lower()
    if not normalized or normalized == "null":
        return False
    if normalized in origins:
        return True
    parsed = urlsplit(normalized)
    # Same-origin requests are safe once the Host header itself is trusted.
    return parsed.scheme in {"http", "https"} and parsed.netloc == request_host.lower()


def build_origin_guard(
    origins: list[str],
) -> Callable[[Request, Callable[[Request], Awaitable[Response]]], Awaitable[Response]]:
    async def origin_guard(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        if request.method in UNSAFE_METHODS:
            origin = request.headers.get("origin")
            host = request.headers.get("host", "")
            if origin is not None:
                trusted = is_trusted_origin(origin, host, origins)
            else:
                trusted = request.headers.get("sec-fetch-site") != "cross-site"
            if not trusted:
                return JSONResponse(
                    status_code=403,
                    content={"detail": "Origen no permitido para esta operación."},
                )
        return await call_next(request)

    return origin_guard
