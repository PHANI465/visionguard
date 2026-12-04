"""Error envelope: every non-2xx JSON body is ``{"detail": ..., "code": ...}`` (02-CONTRACTS)."""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

_DEFAULT_CODES = {
    400: "bad_request",
    401: "unauthorized",
    403: "forbidden",
    404: "not_found",
    405: "method_not_allowed",
    409: "conflict",
    413: "payload_too_large",
    415: "unsupported_media_type",
    416: "range_not_satisfiable",
    422: "validation_error",
    429: "rate_limited",
    503: "unavailable",
}


class APIError(Exception):
    def __init__(
        self, status_code: int, code: str, detail: str, headers: dict[str, str] | None = None
    ) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.code = code
        self.detail = detail
        self.headers = headers


def not_found(what: str) -> APIError:
    return APIError(404, "not_found", f"{what} not found")


def forbidden(detail: str = "Insufficient role") -> APIError:
    return APIError(403, "forbidden", detail)


def unauthorized(detail: str = "Not authenticated") -> APIError:
    return APIError(401, "unauthorized", detail, {"WWW-Authenticate": "Bearer"})


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(APIError)
    async def _api_error(_: Request, exc: APIError) -> JSONResponse:
        return JSONResponse(
            {"detail": exc.detail, "code": exc.code}, status_code=exc.status_code, headers=exc.headers
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = _DEFAULT_CODES.get(exc.status_code, "error")
        return JSONResponse(
            {"detail": exc.detail, "code": code}, status_code=exc.status_code, headers=exc.headers
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        errors = [{k: v for k, v in e.items() if k != "ctx"} | _ctx(e) for e in exc.errors()]
        return JSONResponse({"detail": errors, "code": "validation_error"}, status_code=422)


def _ctx(error: dict[str, object]) -> dict[str, object]:
    """Keep ctx JSON-safe (it may hold exception objects)."""
    ctx = error.get("ctx")
    return {"ctx": {k: str(v) for k, v in ctx.items()}} if isinstance(ctx, dict) else {}
