"""Typed errors for the evaluation platform.

Every error carries an HTTP status code so the API layer can translate
it directly. Domain code raises these; it never returns HTTP responses.
"""

from __future__ import annotations


class EvalPlatformError(Exception):
    """Base error for the platform."""

    status_code = 400

    def __init__(self, message: str, detail: dict | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.detail = detail or {}


class NotFound(EvalPlatformError):
    """A requested record does not exist in this tenant."""

    status_code = 404


class PermissionDenied(EvalPlatformError):
    """The caller lacks the role or membership for this action."""

    status_code = 403


class ValidationError(EvalPlatformError):
    """Input failed validation."""

    status_code = 400


class Conflict(EvalPlatformError):
    """The request conflicts with current state (for example, a duplicate)."""

    status_code = 409


class ProviderError(EvalPlatformError):
    """The model provider call failed."""

    status_code = 502

    def __init__(
        self,
        message: str,
        kind: str = "server",
        detail: dict | None = None,
    ) -> None:
        super().__init__(message, detail)
        self.kind = kind


class RateLimitError(ProviderError):
    """The provider or the local limiter refused the call."""

    status_code = 429

    def __init__(self, message: str, detail: dict | None = None) -> None:
        super().__init__(message, kind="rate_limit", detail=detail)


class BudgetExceeded(EvalPlatformError):
    """A run hit its per run model call budget."""

    status_code = 422


class ConfigurationError(EvalPlatformError):
    """Required configuration (for example, provider credentials) is missing."""

    status_code = 500
