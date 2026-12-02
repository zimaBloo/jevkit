"""FastAPI app: a JSON API over the engine, plus the single-page UI.

Endpoints (all JSON unless noted):

=======  ==============================================  =====================================
GET      /api/status                                     version, model, threshold, key status
POST     /api/collections/path    {"path": "..."}        load a folder or file from this machine
POST     /api/collections/upload  multipart "files"      load uploaded files (relative paths kept)
GET      /api/collections                                loaded collections (brief)
GET      /api/collections/{cid}                          one collection with documents and pages
DELETE   /api/collections/{cid}                          forget a collection
GET      /api/collections/{cid}/pages/{pid}/image        page image (?size=thumb|large), image/*
GET      /api/collections/{cid}/pages/{pid}/text         page text layer
POST     /api/ask                                        ask a question (body: AskBody)
POST     /api/judge                                      grade an agent's answer (body: JudgeBody)
=======  ==============================================  =====================================

Errors come back as ``{"error": {"code": ..., "message": ...}}`` with a fitting status,
including unknown routes (``not_found``), wrong methods (``method_not_allowed``) and
other HTTP errors (``http_error``).

Safety: a POST or DELETE whose ``Origin`` is not this server's own origin, or that a
browser marks ``Sec-Fetch-Site: cross-site``, is refused with 403 (``forbidden``), so
other websites cannot drive the API. Uploads larger than the configured total (plus
1 MB for form overhead) are refused with 413 before the body is read. Loading by path
(``allow_local_paths``) is off unless asked for; when it is on, only loopback ``Host``
names are accepted, which blocks DNS-rebinding pages.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import shutil
import time
from contextlib import asynccontextmanager
from http import HTTPStatus
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.datastructures import URL, Headers
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.types import ASGIApp, Receive, Send
from starlette.types import Scope as ASGIScope

from .. import __version__
from ..client import JevClient
from ..collection import Collection, CollectionRegistry
from ..config import Settings
from ..documents import Limits
from ..engine import AskOptions, Engine, Mode, Scope
from ..errors import DocumentError, JevkitError, NotFoundError
from ..questions import Question

log = logging.getLogger("jevkit.server")
STATIC = Path(__file__).parent / "static"

#: Host names that mean "this machine" (``run()`` turns path loading on only for these).
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")
#: Host header values accepted when path loading is on (Starlette keeps IPv6 brackets).
TRUSTED_HOSTS = ["127.0.0.1", "localhost", "::1", "[::1]"]
#: Room for multipart boundaries and part headers on top of ``Limits.max_total_bytes``.
UPLOAD_OVERHEAD_BYTES = 1024 * 1024
UPLOAD_PATH = "/api/collections/upload"
_UNSAFE_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})
_HTTP_ERROR_CODES = {400: "bad_request", 404: "not_found", 405: "method_not_allowed",
                     413: "document"}
#: Recent FastAPI takes per-route ``max_body_size`` and ``form_limits``; older ones do not.
_ROUTE_LIMITS = {"max_body_size", "form_limits"} <= set(
    inspect.signature(FastAPI.post).parameters)


class PathBody(BaseModel):
    path: str = Field(min_length=1, max_length=4096)


class AskBody(BaseModel):
    collection_id: str
    question: Question
    mode: Mode = Mode.AUTO
    scope: Scope = Scope.AUTO
    page_ids: list[str] | None = None


class JudgeBody(BaseModel):
    question: str = Field(min_length=1, max_length=20_000)
    answer: str = Field(min_length=1, max_length=50_000)
    reference: str | None = Field(default=None, max_length=50_000)
    context: str | None = Field(default=None, max_length=200_000)


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


def _validation_message(exc: RequestValidationError) -> str:
    for issue in exc.errors():
        message = str(issue.get("msg", "Invalid request."))
        return message.removeprefix("Value error, ")
    return "Invalid request."


def _too_large_message(limits: Limits) -> str:
    return f"The upload is too large; the files may add up to {limits.max_total_bytes // 2**20} MB."


def _public_key_info(info: dict[str, Any]) -> dict[str, Any]:
    """``key_info()`` without the key file's folder (only its name is shown)."""
    source = info.get("source")
    if isinstance(source, str) and source.startswith("file "):
        info = {**info, "source": f"file {Path(source[len('file '):]).name}"}
    return info


def _strip_default_port(origin: str) -> str:
    for scheme, port in (("http://", ":80"), ("https://", ":443")):
        if origin.startswith(scheme) and origin.endswith(port):
            return origin[:-len(port)]
    return origin


def _cross_site_problem(scope: ASGIScope, headers: Headers) -> str | None:
    """Why a state-changing request looks like it came from another website, or None."""
    if headers.get("sec-fetch-site", "").strip().lower() == "cross-site":
        return "Requests from other websites are not allowed."
    origin = headers.get("origin")
    if origin is None:
        return None  # not a browser: curl and scripts send no Origin
    url = URL(scope=scope)
    own = _strip_default_port(f"{url.scheme}://{url.netloc}".lower())
    if _strip_default_port(origin.strip().lower().rstrip("/")) != own:
        return "Requests from other websites are not allowed."
    return None


class _RequestGuard:
    """Refuses cross-site writes and oversized uploads before any body is read."""

    def __init__(self, app: ASGIApp, *, max_upload_bytes: int, too_large_message: str) -> None:
        self.app = app
        self.max_upload_bytes = max_upload_bytes
        self.too_large_message = too_large_message

    async def __call__(self, scope: ASGIScope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] not in _UNSAFE_METHODS:
            await self.app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        problem = _cross_site_problem(scope, headers)
        if problem is not None:
            await _error(403, "forbidden", problem)(scope, receive, send)
            return
        if scope["path"].endswith(UPLOAD_PATH):
            length = headers.get("content-length", "").strip()
            if length.isdigit() and int(length) > self.max_upload_bytes:
                await _error(413, "document", self.too_large_message)(scope, receive, send)
                return
        await self.app(scope, receive, send)


def create_app(settings: Settings | None = None, *, allow_local_paths: bool = False,
               limits: Limits | None = None,
               trusted_hosts: list[str] | None = None) -> FastAPI:
    """Build the app.

    ``allow_local_paths=True`` turns on ``POST /api/collections/path`` (load any folder
    or file this process can read). Pass it only when the server listens on a loopback
    address, as :func:`run` does.

    ``trusted_hosts`` limits the ``Host`` header, which blocks DNS-rebinding pages (they
    could otherwise upload files and spend credit). It defaults to the loopback names
    (``127.0.0.1``, ``localhost``, ``[::1]``) when path loading is on, and to no check
    otherwise; pass the loopback names yourself when you serve this app on 127.0.0.1.
    """
    settings = settings or Settings.from_env()
    limits = limits or Limits()
    max_upload_bytes = limits.max_total_bytes + UPLOAD_OVERHEAD_BYTES
    too_large = _too_large_message(limits)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.client = JevClient(settings)
        app.state.engine = Engine(app.state.client)
        yield
        await app.state.client.aclose()

    app = FastAPI(title="jevkit", version=__version__, lifespan=lifespan,
                  docs_url="/api/docs", redoc_url=None, openapi_url="/api/openapi.json")
    app.state.settings = settings
    app.state.registry = CollectionRegistry()
    app.state.key_cache = (0.0, None)
    # Starlette runs the last added middleware first: host check, then the guard.
    app.add_middleware(_RequestGuard, max_upload_bytes=max_upload_bytes,
                       too_large_message=too_large)
    hosts = trusted_hosts if trusted_hosts is not None else (
        TRUSTED_HOSTS if allow_local_paths else None)
    if hosts:
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(hosts))

    @app.exception_handler(JevkitError)
    async def _jevkit_error(_: Request, exc: JevkitError) -> JSONResponse:
        # JudgeInputError is a bad request like any other: keep to the documented codes.
        code = "bad_request" if exc.code == "judge_input" else exc.code
        return _error(exc.http_status, code, exc.message)

    @app.exception_handler(RequestValidationError)
    async def _invalid(_: Request, exc: RequestValidationError) -> JSONResponse:
        return _error(422, "invalid", _validation_message(exc))

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        status = exc.status_code
        if status == 413:
            message = too_large
        elif isinstance(exc.detail, str) and exc.detail:
            message = exc.detail
        else:
            try:
                message = HTTPStatus(status).phrase
            except ValueError:
                message = "HTTP error."
        response = _error(status, _HTTP_ERROR_CODES.get(status, "http_error"), message)
        if exc.headers:
            response.headers.update(exc.headers)
        return response

    @app.exception_handler(Exception)
    async def _unexpected(_: Request, exc: Exception) -> JSONResponse:
        log.exception("Unhandled error")
        return _error(500, "internal", "Something went wrong on the server. Check its log.")

    # -- status ----------------------------------------------------------------
    @app.get("/api/status")
    async def status() -> dict[str, Any]:
        cached_at, info = app.state.key_cache
        if info is None or time.monotonic() - cached_at > 30:
            info = await app.state.client.key_info()
            app.state.key_cache = (time.monotonic(), info)
        return {
            "version": __version__,
            "model": settings.model,
            "sure_threshold": settings.sure_threshold,
            "allow_local_paths": allow_local_paths,
            "pdftotext": shutil.which("pdftotext") is not None,
            "key": _public_key_info(info),
            "spent_this_session": round(app.state.client.total_usage.cost, 6),
        }

    # -- collections -------------------------------------------------------------
    @app.post("/api/collections/path")
    async def load_from_path(body: PathBody) -> dict[str, Any]:
        if not allow_local_paths:
            raise DocumentError("Loading folders by path is turned off on this server.")
        path = Path(body.path.strip()).expanduser()
        collection = await asyncio.to_thread(Collection.from_path, path, settings, limits)
        app.state.registry.add(collection)
        return collection.summary()

    # The guard above refuses a too-large Content-Length; on FastAPI versions that have
    # them, max_body_size also stops chunked bodies and max_files stops parsing early.
    upload_limits: dict[str, Any] = {}
    if _ROUTE_LIMITS:
        upload_limits = {"max_body_size": max_upload_bytes,
                         "form_limits": {"max_files": limits.max_files}}

    @app.post(UPLOAD_PATH, **upload_limits)
    async def load_upload(files: list[UploadFile] = File(...),
                          name: str = Form("Uploaded files")) -> dict[str, Any]:
        if len(files) > limits.max_files:
            raise DocumentError(f"Too many files ({len(files)}); the limit is {limits.max_files}.")
        items: list[tuple[str, bytes]] = []
        total = 0
        for upload in files:
            data = await upload.read(limits.max_file_bytes + 1)
            total += len(data)
            if total > limits.max_total_bytes:
                raise DocumentError(
                    f"The files add up to more than {limits.max_total_bytes // 2**20} MB.")
            filename = (upload.filename or "file").replace("\\", "/").lstrip("/")
            if any(part.startswith(".") for part in filename.split("/")):
                continue  # hidden files and folders (.DS_Store, .git)
            items.append((filename, data))
        if not items:
            raise DocumentError("No files to load.")
        collection = await asyncio.to_thread(
            Collection.from_files, items, name=name[:200] or "Uploaded files",
            settings=settings, limits=limits)
        app.state.registry.add(collection)
        return collection.summary()

    @app.get("/api/collections")
    async def list_collections() -> list[dict[str, Any]]:
        return [{"id": c.id, "name": c.name, "source": c.source, "page_count": len(c.pages),
                 "document_count": len(c.documents)} for c in app.state.registry.list()]

    @app.get("/api/collections/{cid}")
    async def get_collection(cid: str) -> dict[str, Any]:
        return app.state.registry.get(cid).summary()

    @app.delete("/api/collections/{cid}")
    async def delete_collection(cid: str) -> dict[str, bool]:
        app.state.registry.remove(cid)
        return {"ok": True}

    @app.get("/api/collections/{cid}/pages/{pid}/image")
    async def page_image(cid: str, pid: str, size: str = "large") -> Response:
        collection = app.state.registry.get(cid)
        page = collection.page(pid)
        if not page.can_render:
            raise DocumentError("This page has no image.")
        if size == "thumb":
            data = await collection.image_async(page, dpi=48, max_side=420, fmt="JPEG")
        else:
            data = await collection.image_async(page, dpi=110, max_side=1568, fmt="JPEG")
        return Response(data, media_type="image/jpeg",
                        headers={"Cache-Control": "private, max-age=3600"})

    @app.get("/api/collections/{cid}/pages/{pid}/text")
    async def page_text(cid: str, pid: str) -> dict[str, Any]:
        page = app.state.registry.get(cid).page(pid)
        return {"id": page.id, "doc_name": page.doc_name, "number": page.number,
                "text": page.text}

    # -- questions ---------------------------------------------------------------
    @app.post("/api/ask")
    async def ask(body: AskBody) -> dict[str, Any]:
        collection = app.state.registry.get(body.collection_id)
        result = await app.state.engine.ask(
            collection, body.question,
            AskOptions(mode=body.mode, scope=body.scope, page_ids=body.page_ids))
        return {"collection_id": collection.id, **result.model_dump(mode="json")}

    @app.post("/api/judge", response_model=None)
    async def judge(body: JudgeBody) -> dict[str, Any] | JSONResponse:
        try:
            from ..judge import Judge
        except ImportError:
            return _error(501, "unavailable", "The judge module is not installed.")
        verdict = await Judge(app.state.client, app.state.engine).grade_answer(
            body.question, body.answer, reference=body.reference, context=body.context)
        return verdict.model_dump(mode="json")

    # -- grading generated answers against golden answers --------------------------------
    import hashlib
    from collections import OrderedDict, deque
    from uuid import uuid4

    from ..grade import (
        GradeResult,
        GradeTable,
        attach_judge_verdicts,
        grade_table,
        merge_tables,
        read_judge_verdicts,
        read_table,
        write_csv,
        write_xlsx,
    )

    grades: OrderedDict[str, GradeTable] = OrderedDict()
    # A short summary of every finished grading run, kept longer than the full tables, so
    # repeated runs of the same files can be compared (how much the numbers move between runs).
    run_log: deque[dict[str, Any]] = deque(maxlen=50)
    max_grade_bytes = 20 * 2**20

    def _fingerprint(*parts: bytes) -> str:
        """Same files in, same fingerprint out: groups the runs that graded the same answers."""
        digest = hashlib.sha256()
        for part in parts:
            digest.update(len(part).to_bytes(8, "big"))
            digest.update(part)
        return digest.hexdigest()[:16]

    def _row_view(table: GradeTable, index: int) -> dict[str, Any]:
        m = table.mapping
        row = table.rows[index]
        return {"row": index + 1, "question": str(row.get(m["question"] or "", "") or ""),
                "golden": str(row.get(m["golden"] or "", "") or ""),
                "generated": str(row.get(m["generated"] or "", "") or ""),
                "sources": str(row.get("sources", "") or ""),
                "system": str(row.get("system", "") or ""),
                "outcome": str(row.get("outcome", "") or ""),
                "pipeline_cost": row.get("pipeline_cost"),
                "judge_verdict": str(row.get("judge_verdict", "") or ""),
                "judge_reasons": str(row.get("judge_reasons", "") or ""),
                "judge_note": str(row.get("judge_note", "") or ""),
                "judge_model": str(row.get("judge_model", "") or "")}

    async def _read_upload(upload: UploadFile) -> bytes:
        data = await upload.read(max_grade_bytes + 1)
        if len(data) > max_grade_bytes:
            raise DocumentError(f"{upload.filename or 'The spreadsheet'} is larger than 20 MB.")
        return data

    @app.post("/api/evaluate", response_model=None)
    async def evaluate(file: UploadFile | None = File(None),
                       golden: UploadFile | None = File(None),
                       outputs: UploadFile | None = File(None),
                       judge: UploadFile | None = File(None),
                       question_col: str | None = Form(None),
                       golden_col: str | None = Form(None),
                       generated_col: str | None = Form(None),
                       stream: bool = Form(False)) -> dict[str, Any] | StreamingResponse:
        """Grade generated answers against golden ones: one file with both, or a golden
        dataset plus a pipeline's outputs (matched by question). With ``stream``, the
        response is NDJSON: a "start" line, one "row" line per graded row as soon as Jev
        answers, and a "done" line with the summary."""
        if golden is not None and outputs is not None:
            g_data, o_data = await _read_upload(golden), await _read_upload(outputs)
            table = await asyncio.to_thread(merge_tables, g_data, golden.filename or "golden.csv",
                                            o_data, outputs.filename or "outputs.csv")
            name = outputs.filename or "outputs"
            fingerprint = _fingerprint(g_data, o_data)
        elif file is not None:
            overrides = {"question": question_col or None, "golden": golden_col or None,
                         "generated": generated_col or None}
            data = await _read_upload(file)
            table = await asyncio.to_thread(read_table, data, file.filename or "upload.csv",
                                            overrides)
            name = file.filename or "answers"
            fingerprint = _fingerprint(data, json.dumps(overrides, sort_keys=True).encode())
        else:
            raise DocumentError("Send one spreadsheet with golden and generated answers, or a "
                                "golden dataset and the pipeline's outputs.")
        if judge is not None:  # another judge's verdicts (e.g. an LLM judge) on the same answers
            data = await _read_upload(judge)
            verdicts = read_judge_verdicts(data, judge.filename or "judge.jsonl")
            attach_judge_verdicts(table, verdicts)
        gid = uuid4().hex[:12]

        def remember() -> dict[str, Any]:
            grades[gid] = table
            while len(grades) > 8:
                grades.popitem(last=False)
            summary = table.summary()
            run_log.append({"id": gid, "fingerprint": fingerprint, "filename": name,
                            "finished": time.time(),
                            "summary": {k: v for k, v in summary.items() if k != "match"}})
            return summary

        if not stream:
            await grade_table(table, app.state.client)
            summary = remember()
            by_row = {r.row: r for r in table.results}
            return {"id": gid, "filename": name, "fingerprint": fingerprint,
                    "mapping": table.mapping, "summary": summary,
                    "rows": [{**_row_view(table, i), **by_row[i].model_dump(exclude={"row"})}
                             for i in range(len(table.rows))]}

        queue: asyncio.Queue[GradeResult | None] = asyncio.Queue()
        finished: dict[str, Any] = {}

        async def work() -> None:
            try:
                await grade_table(table, app.state.client, on_result=queue.put_nowait)
                finished["summary"] = remember()
            finally:
                queue.put_nowait(None)

        async def lines() -> Any:
            yield json.dumps({"type": "start", "id": gid, "filename": name,
                              "fingerprint": fingerprint,
                              "total": len(table.rows), "mapping": table.mapping,
                              "match": table.match,
                              "rows": [_row_view(table, i) for i in range(len(table.rows))]},
                             ensure_ascii=False) + "\n"
            task = asyncio.create_task(work())
            while (result := await queue.get()) is not None:
                yield json.dumps({"type": "row", **_row_view(table, result.row),
                                  **result.model_dump(exclude={"row"})},
                                 ensure_ascii=False) + "\n"
            try:
                await task
            except JevkitError as exc:
                yield json.dumps({"type": "error", "message": exc.message}) + "\n"
                return
            yield json.dumps({"type": "done", "id": gid, "fingerprint": fingerprint,
                              "summary": finished.get("summary") or table.summary()},
                             ensure_ascii=False) + "\n"

        return StreamingResponse(lines(), media_type="application/x-ndjson",
                                 headers={"Cache-Control": "no-store"})

    @app.get("/api/evaluate/runs")
    async def evaluate_runs(fingerprint: str | None = None) -> dict[str, Any]:
        """Finished grading runs since the server started, oldest first (the last 50).
        With ``fingerprint``, only the runs that graded the same files."""
        runs = [r for r in run_log if fingerprint is None or r["fingerprint"] == fingerprint]
        return {"runs": runs}

    @app.get("/api/evaluate/{gid}/download")
    async def evaluate_download(gid: str, format: str = "xlsx") -> Response:
        table = grades.get(gid)
        if table is None:
            raise NotFoundError("That grading run is no longer in memory; grade the file again.")
        if format == "csv":
            return Response(write_csv(table), media_type="text/csv",
                            headers={"Content-Disposition": 'attachment; filename="graded.csv"'})
        data = await asyncio.to_thread(write_xlsx, table)
        return Response(data, media_type="application/vnd.openxmlformats-officedocument."
                        "spreadsheetml.sheet",
                        headers={"Content-Disposition": 'attachment; filename="graded.xlsx"'})

    # -- UI ------------------------------------------------------------------------
    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


def _browser_url(host: str, port: int) -> str:
    """The URL to print and open for a server bound to ``host``."""
    if host in ("127.0.0.1", "0.0.0.0", "::", ""):
        shown = "localhost"
    elif ":" in host and not host.startswith("["):
        shown = f"[{host.replace('%', '%25')}]"  # IPv6 literal (zone id escaped)
    else:
        shown = host
    return f"http://{shown}:{port}/"


def _probe_host(host: str) -> str:
    """Where to check that the server accepts connections."""
    if host in ("0.0.0.0", "localhost", ""):
        return "127.0.0.1"
    if host == "::":
        return "::1"
    return host.strip("[]")


def run(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True,
        settings: Settings | None = None) -> None:
    """Start the server (blocking). Opens the browser once it is listening.

    Loading folders by path is turned on only for loopback hosts (``127.0.0.1``,
    ``localhost``, ``::1``); on any other host only uploads work.
    """
    import threading
    import webbrowser

    import uvicorn

    url = _browser_url(host, port)
    if open_browser:
        def open_when_listening() -> None:
            # Open the browser only once this server accepts connections (max ~15 s).
            import socket
            import time

            probe_host = _probe_host(host)
            for _ in range(150):
                try:
                    with socket.create_connection((probe_host, port), timeout=0.2):
                        break
                except OSError:
                    time.sleep(0.1)
            else:
                return
            webbrowser.open(url)

        threading.Thread(target=open_when_listening, daemon=True).start()
    allow_paths = host in LOOPBACK_HOSTS
    if not allow_paths:
        log.warning("Listening on %s: loading folders by path is disabled; uploads still work.",
                    host)
    print(f"jevkit is running at {url}  (Ctrl+C to stop)", flush=True)
    uvicorn.run(create_app(settings, allow_local_paths=allow_paths,
                           trusted_hosts=TRUSTED_HOSTS if allow_paths else None),
                host=host, port=port,
                log_level="warning")
