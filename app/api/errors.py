from __future__ import annotations

from collections.abc import Mapping

from fastapi.responses import JSONResponse

from app.api.schemas.transcriptions import ApiErrorDetail, ApiErrorResponse


class ApiContractError(Exception):
    """Public API failure whose message is safe to return to a client."""

    def __init__(
        self,
        *,
        status_code: int,
        code: str,
        message: str,
        error_type: str,
        param: str | None = None,
        job_id: str | None = None,
        status_url: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = int(status_code)
        self.code = str(code)
        self.message = str(message)
        self.error_type = str(error_type)
        self.param = str(param) if param is not None else None
        self.job_id = str(job_id) if job_id is not None else None
        self.status_url = str(status_url) if status_url is not None else None

    @classmethod
    def invalid_request(
        cls,
        *,
        code: str,
        message: str,
        param: str | None = None,
        status_code: int = 400,
    ) -> ApiContractError:
        return cls(
            status_code=status_code,
            code=code,
            message=message,
            error_type="invalid_request_error",
            param=param,
        )

    @classmethod
    def service_unavailable(
        cls,
        *,
        code: str,
        message: str,
    ) -> ApiContractError:
        return cls(
            status_code=503,
            code=code,
            message=message,
            error_type="service_unavailable_error",
        )

    @classmethod
    def internal(cls) -> ApiContractError:
        return cls(
            status_code=500,
            code="submission_failed",
            message="The transcription request could not be accepted.",
            error_type="server_error",
        )


def api_error_response(
    error: ApiContractError,
    *,
    headers: Mapping[str, str] | None = None,
) -> JSONResponse:
    """Serialize a contract error without exposing its Python cause."""

    payload = ApiErrorResponse(
        error=ApiErrorDetail(
            code=error.code,
            message=error.message,
            type=error.error_type,
            param=error.param,
        ),
        job_id=error.job_id,
        status_url=error.status_url,
    )
    return JSONResponse(
        payload.model_dump(exclude_none=True),
        status_code=error.status_code,
        headers=dict(headers or {}),
    )
