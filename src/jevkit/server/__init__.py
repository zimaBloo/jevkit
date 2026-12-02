"""The jevkit web app (needs the ``web`` extra: ``pip install 'jevkit[web]'``).

``run()`` starts it on 127.0.0.1:8765 and opens a browser. It turns on loading
folders by path only when it listens on a loopback host (127.0.0.1, localhost, ::1);
on any other host only uploads work.

``create_app()`` returns the FastAPI app, to mount in a bigger app or serve with any
ASGI server. Loading by path is off there by default: pass
``allow_local_paths=True`` only when the server listens on a loopback address. That
also limits the ``Host`` header to loopback names, which blocks DNS-rebinding pages.
Every app refuses cross-site POST/DELETE requests (by ``Origin`` and
``Sec-Fetch-Site``) and oversized uploads before reading them.
"""

from __future__ import annotations

from typing import Any


def create_app(*args: Any, **kwargs: Any):
    from .app import create_app as _create_app

    return _create_app(*args, **kwargs)


def run(*args: Any, **kwargs: Any) -> None:
    from .app import run as _run

    _run(*args, **kwargs)


__all__ = ["create_app", "run"]
