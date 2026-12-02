"""Optional integrations: Jev as a scorer in Inspect AI, and eval logging to MLflow.

Each integration lives in its own module and imports its framework only when
that module is imported, so ``import jevkit`` never needs Inspect or MLflow:

* :mod:`jevkit.integrations.inspect_ai` - :func:`jev_scorer` for ``inspect_ai``
  tasks (install with ``pip install 'jevkit[inspect]'``).
* :mod:`jevkit.integrations.mlflow` - :func:`log_eval_report` and
  :func:`jev_mlflow_scorer` (install with ``pip install 'jevkit[mlflow]'``).

The names are also available here, loaded on first use::

    from jevkit.integrations import jev_scorer, log_eval_report

When the framework is missing, :class:`MissingExtraError` (both a
:class:`~jevkit.errors.JevkitError` and an ``ImportError``) says what to install.
"""

from __future__ import annotations

import importlib
from typing import Any

from ..errors import JevkitError


class MissingExtraError(JevkitError, ImportError):
    """An optional dependency is not installed."""

    code = "missing_extra"
    http_status = 501


def missing_extra(exc: ImportError, package: str, extra: str) -> MissingExtraError:
    """A readable error for a failed import of an optional ``package``."""
    top = (exc.name or "").split(".")[0] if isinstance(exc, ModuleNotFoundError) else ""
    if top == package:
        message = (f"This needs the '{package}' package, which is not installed. "
                   f"Install it with: pip install 'jevkit[{extra}]'")
    else:
        message = (f"The '{package}' package could not be loaded ({exc}). "
                   f"Reinstall it with: pip install -U 'jevkit[{extra}]'")
    return MissingExtraError(message)


_LAZY = {
    "jev_scorer": "inspect_ai",
    "log_eval_report": "mlflow",
    "jev_mlflow_scorer": "mlflow",
}


def __getattr__(name: str) -> Any:
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(f".{module}", __name__), name)


def __dir__() -> list[str]:
    return sorted([*globals(), *_LAZY])


__all__ = [
    "MissingExtraError",
    "jev_mlflow_scorer",
    "jev_scorer",
    "log_eval_report",
    "missing_extra",
]
