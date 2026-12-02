"""Settings and API-key resolution.

The key is looked up on every request (it is a cheap file read), so replacing
``k.txt`` takes effect without restarting anything. Lookup order:

1. ``Settings.api_key`` (explicit, e.g. passed in code)
2. ``OPENROUTER_API_KEY`` or ``JEVKIT_API_KEY`` environment variables
3. ``Settings.key_file`` or the ``JEVKIT_KEY_FILE`` environment variable
4. a ``k.txt`` / ``.openrouter_key`` file in the working directory or one of its
   parents, or next to the jevkit project

The first ``sk-or-...`` token found in a key file is used, so the file may
contain other text.

The key is only sent to ``https://openrouter.ai``. To point ``decisions_url``
(``JEVKIT_DECISIONS_URL``) somewhere else, also set ``JEVKIT_ALLOW_CUSTOM_URL=1``
(or ``Settings.allow_custom_url``); otherwise requests fail with :class:`ConfigError`.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from urllib.parse import urlsplit

from .errors import ConfigError, JevAuthError

KEY_PATTERN = re.compile(r"sk-or-[A-Za-z0-9_-]{20,}")
KEY_FILE_NAMES = ("k.txt", ".openrouter_key")

#: Pinned for reproducible results; set JEVKIT_MODEL=~typesafe/jev-latest to follow updates.
DEFAULT_MODEL = "typesafe/jev-1.14-20261014"
DEFAULT_DECISIONS_URL = "https://openrouter.ai/api/alpha/decisions"
DEFAULT_KEY_INFO_URL = "https://openrouter.ai/api/v1/key"

#: Jev rejects images whose longer side exceeds this many pixels.
JEV_MAX_IMAGE_SIDE = 1568

TEXT_ENGINES = ("auto", "poppler", "pdfium")
#: Set to 1 to let jevkit send the API key to a decisions URL that is not on openrouter.ai.
ALLOW_CUSTOM_URL_ENV = "JEVKIT_ALLOW_CUSTOM_URL"
_TRUE = {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """Runtime configuration. Build with :meth:`from_env` to honour environment variables."""

    model: str = DEFAULT_MODEL
    decisions_url: str = DEFAULT_DECISIONS_URL
    key_info_url: str = DEFAULT_KEY_INFO_URL
    api_key: str | None = field(default=None, repr=False)
    key_file: Path | None = None
    #: Seconds before one HTTP request times out.
    timeout_s: float = 60.0
    #: Retries for rate limits, 5xx and network errors (in addition to the first try).
    max_retries: int = 3
    #: Requests in flight at once, per client.
    concurrency: int = 8
    #: Answers at or above this certainty count as sure; below it they need review.
    sure_threshold: float = 0.9
    #: Resolution used when a page is sent to Jev as an image.
    image_dpi: int = 100
    #: Text extraction for PDFs: "auto" (pdftotext if installed, else pdfium), "poppler", "pdfium".
    text_engine: str = "auto"
    #: Pages checked for relevance before answering (after keyword ranking).
    max_candidates: int = 24
    #: Pages without a text layer (scans, photos) checked for relevance on top of
    #: ``max_candidates``; keywords cannot rank them, so all of them up to this many are checked.
    max_image_candidates: int = 60
    #: Pages tried when the best page gives an unsure or "not stated" answer.
    max_attempts: int = 3
    #: Largest collection (characters of text) that may be sent whole for cross-page questions.
    max_whole_chars: int = 150_000
    #: Questions per API request when several are batched.
    batch_size: int = 20
    #: Allow sending the API key to a ``decisions_url``/``key_info_url`` that is not
    #: ``https://openrouter.ai/...`` (also allowed by ``JEVKIT_ALLOW_CUSTOM_URL=1``).
    allow_custom_url: bool = False

    def __post_init__(self) -> None:
        if self.text_engine not in TEXT_ENGINES:
            raise ConfigError(f"text_engine must be one of {', '.join(TEXT_ENGINES)}, "
                              f"not {self.text_engine!r}.")

    @classmethod
    def from_env(cls, **overrides: object) -> Settings:
        """Settings from ``JEVKIT_*`` environment variables, then ``overrides``."""
        env = os.environ
        values: dict[str, object] = {}
        mapping: dict[str, tuple[str, type]] = {
            "JEVKIT_MODEL": ("model", str),
            "JEVKIT_DECISIONS_URL": ("decisions_url", str),
            "JEVKIT_TIMEOUT": ("timeout_s", float),
            "JEVKIT_MAX_RETRIES": ("max_retries", int),
            "JEVKIT_CONCURRENCY": ("concurrency", int),
            "JEVKIT_SURE_THRESHOLD": ("sure_threshold", float),
            "JEVKIT_IMAGE_DPI": ("image_dpi", int),
            "JEVKIT_TEXT_ENGINE": ("text_engine", str),
            "JEVKIT_MAX_CANDIDATES": ("max_candidates", int),
            "JEVKIT_MAX_IMAGE_CANDIDATES": ("max_image_candidates", int),
        }
        for var, (name, typ) in mapping.items():
            raw = env.get(var)
            if raw:
                try:
                    values[name] = typ(raw)
                except ValueError as exc:
                    raise ConfigError(
                        f"{var}={raw!r} is not a valid {typ.__name__}.") from exc
        if "text_engine" in values:
            engine = str(values["text_engine"]).strip()
            if engine not in TEXT_ENGINES:
                raise ConfigError(f"JEVKIT_TEXT_ENGINE={env['JEVKIT_TEXT_ENGINE']!r} is not "
                                  f"valid; use one of: {', '.join(TEXT_ENGINES)}.")
            values["text_engine"] = engine
        if _env_flag(ALLOW_CUSTOM_URL_ENV):
            values["allow_custom_url"] = True
        if env.get("JEVKIT_KEY_FILE"):
            values["key_file"] = Path(env["JEVKIT_KEY_FILE"]).expanduser()
        values.update(overrides)
        return cls(**values)  # type: ignore[arg-type]

    def with_(self, **changes: object) -> Settings:
        """A copy with some fields changed."""
        return replace(self, **changes)  # type: ignore[arg-type]


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in _TRUE


def is_openrouter_url(url: str) -> bool:
    """True for ``https://openrouter.ai/...`` (the only place the key goes by default)."""
    try:
        parts = urlsplit(url.strip())
        port = parts.port
    except ValueError:
        return False
    return (parts.scheme.lower() == "https" and (parts.hostname or "").lower() == "openrouter.ai"
            and port in (None, 443) and not parts.username and not parts.password)


def check_key_destination(settings: Settings, url: str) -> None:
    """Refuse to send the API key anywhere but OpenRouter unless the user opted in.

    Raises :class:`ConfigError` for another URL, unless ``settings.allow_custom_url`` is set
    or ``JEVKIT_ALLOW_CUSTOM_URL=1``.
    """
    if is_openrouter_url(url) or settings.allow_custom_url or _env_flag(ALLOW_CUSTOM_URL_ENV):
        return
    raise ConfigError(
        f"Not sending the API key to {_safe_url(url)}: it is not https://openrouter.ai. "
        f"Set {ALLOW_CUSTOM_URL_ENV}=1 to use this URL anyway.")


def _safe_url(url: str) -> str:
    """``url`` without user info, query or fragment, for messages."""
    try:
        parts = urlsplit(url.strip())
        host = parts.hostname or ""
        port = f":{parts.port}" if parts.port else ""
    except ValueError:
        return "an invalid URL"
    if not parts.scheme or not host:
        return repr(KEY_PATTERN.sub("sk-or-…", url.strip())[:80])
    return f"{parts.scheme}://{host}{port}{parts.path}"[:200]


def _key_from_file(path: Path) -> str | None:
    """The key in a key file. With several keys in it, the last one wins: a new key added
    below an old one takes over without editing the file."""
    try:
        keys = KEY_PATTERN.findall(path.read_text(encoding="utf-8", errors="ignore"))
    except OSError:
        return None
    return keys[-1] if keys else None


def _candidate_key_files(settings: Settings) -> list[Path]:
    files: list[Path] = []
    if settings.key_file:
        files.append(settings.key_file)
    if os.environ.get("JEVKIT_KEY_FILE"):
        files.append(Path(os.environ["JEVKIT_KEY_FILE"]).expanduser())
    roots: list[Path] = []
    cwd = Path.cwd()
    roots.extend([cwd, *list(cwd.parents)[:4]])
    pkg = Path(__file__).resolve()
    roots.extend(list(pkg.parents)[:5])  # src/jevkit -> project -> its parent
    seen: set[Path] = set()
    for root in roots:
        for name in KEY_FILE_NAMES:
            candidate = root / name
            if candidate not in seen:
                seen.add(candidate)
                files.append(candidate)
    return files


@dataclass(frozen=True)
class KeySource:
    """Where the key came from, safe to show in a UI (never contains the key)."""

    found: bool
    source: str
    hint: str = ""


def find_api_key(settings: Settings) -> tuple[str | None, KeySource]:
    """Return ``(key, source)``; ``key`` is None when nothing was found."""
    if settings.api_key:
        return settings.api_key, KeySource(True, "settings", _mask(settings.api_key))
    for var in ("OPENROUTER_API_KEY", "JEVKIT_API_KEY"):
        value = os.environ.get(var, "").strip()
        if value:
            return value, KeySource(True, f"environment variable {var}", _mask(value))
    for path in _candidate_key_files(settings):
        if path.is_file():
            key = _key_from_file(path)
            if key:
                return key, KeySource(True, f"file {path}", _mask(key))
    return None, KeySource(False, "not found")


def resolve_api_key(settings: Settings) -> str:
    """The API key, or :class:`JevAuthError` with instructions when there is none."""
    key, _ = find_api_key(settings)
    if not key:
        raise JevAuthError(
            "No OpenRouter API key found. Put it in a k.txt file next to the project, "
            "or set OPENROUTER_API_KEY."
        )
    return key


def _mask(key: str) -> str:
    return f"…{key[-4:]}" if len(key) > 8 else "…"
