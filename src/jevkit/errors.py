"""Exception types raised by jevkit.

Every error a caller is expected to handle derives from :class:`JevkitError`, so
integrations can catch one type. Messages are written for end users: they say
what happened and what to do, and never contain the API key.
"""

from __future__ import annotations

from typing import Any


class JevkitError(Exception):
    """Base class for all jevkit errors."""

    #: Stable machine-readable code (used by the web API).
    code: str = "jevkit_error"
    #: HTTP status the web API answers with.
    http_status: int = 500

    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.message = message
        #: Upstream HTTP status, when the error came from the Jev API.
        self.status = status
        #: Usage (a :class:`jevkit.client.Usage`) already spent when a multi-request
        #: operation failed part-way, so callers can still account for the cost.
        self.usage: Any = None


class JevAuthError(JevkitError):
    """No API key was found, or OpenRouter rejected it."""

    code = "auth"
    http_status = 401


class JevQuotaError(JevkitError):
    """The OpenRouter key has run out of credit."""

    code = "quota"
    http_status = 402


class JevRateLimitError(JevkitError):
    """Too many requests, even after retrying."""

    code = "rate_limited"
    http_status = 429


class JevRequestError(JevkitError):
    """Jev rejected the request (bad question, bad state)."""

    code = "bad_request"
    http_status = 400


class JevServiceError(JevkitError):
    """Network trouble or a server-side failure, even after retrying."""

    code = "service"
    http_status = 502


class DocumentError(JevkitError):
    """A file could not be read, or a limit was exceeded."""

    code = "document"
    http_status = 422


class ConfigError(JevkitError, ValueError):
    """A setting (e.g. a ``JEVKIT_*`` environment variable) has an invalid value."""

    code = "config"
    http_status = 500


class NotFoundError(JevkitError):
    """A collection or page id does not exist."""

    code = "not_found"
    http_status = 404
