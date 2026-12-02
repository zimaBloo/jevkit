"""The FastAPI server: security guards, error envelope, uploads and asking (no network)."""

from __future__ import annotations

import asyncio
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("multipart")

from conftest import FAKE_KEY, FakeJev, yes
from fastapi import FastAPI

with warnings.catch_warnings():  # starlette's own notice about httpx; not ours to fix
    warnings.filterwarnings("ignore", message=".*httpx.*")
    from fastapi.testclient import TestClient

import jevkit.client as client_module
from jevkit.client import JevClient
from jevkit.config import KeySource, Settings
from jevkit.documents import Limits
from jevkit.engine import Engine
from jevkit.server import app as app_module
from jevkit.server.app import _public_key_info, create_app

LOCAL = "http://127.0.0.1:8765"
EVIL = "https://evil.example"


def _settings() -> Settings:
    return Settings(api_key=FAKE_KEY)


@pytest.fixture
def remote_app() -> FastAPI:
    """The app as ``create_app()`` builds it by default (path loading off)."""
    return create_app(_settings())


@pytest.fixture
def client(remote_app: FastAPI) -> Iterator[TestClient]:
    with TestClient(remote_app) as test_client:
        yield test_client


@pytest.fixture
def local_client() -> Iterator[TestClient]:
    """The app as ``run()`` builds it for a loopback host (path loading on)."""
    with TestClient(create_app(_settings(), allow_local_paths=True), base_url=LOCAL) as c:
        yield c


def _upload(client: TestClient, files: list[tuple[str, bytes]], name: str = "Mine",
            **kwargs: Any) -> httpx.Response:
    parts = [("files", (filename, data, "text/plain")) for filename, data in files]
    return client.post("/api/collections/upload", files=parts, data={"name": name}, **kwargs)


def _assert_envelope(response: httpx.Response, status: int, code: str) -> dict[str, Any]:
    assert response.status_code == status, response.text
    body = response.json()
    assert set(body) == {"error"}
    assert body["error"]["code"] == code
    assert isinstance(body["error"]["message"], str) and body["error"]["message"]
    return body["error"]


# -- status -----------------------------------------------------------------------

def _key_info_client(settings: Settings) -> JevClient:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "openrouter.ai"
        return httpx.Response(200, json={"data": {"limit": 10, "limit_remaining": 9,
                                                  "usage": 1}})

    return JevClient(settings, http=httpx.AsyncClient(transport=httpx.MockTransport(handler)))


def test_status_shows_key_file_name_not_its_folder(
        remote_app: FastAPI, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    key_file = tmp_path / "private folder" / "k.txt"
    monkeypatch.setattr(client_module, "find_api_key", lambda settings: (
        FAKE_KEY, KeySource(True, f"file {key_file}", "…0000")))
    with TestClient(remote_app) as c:
        remote_app.state.client = _key_info_client(_settings())
        response = c.get("/api/status")
    assert response.status_code == 200
    key = response.json()["key"]
    assert key["source"] == "file k.txt"
    assert key["hint"] == "…0000"
    assert key["valid"] is True and key["remaining"] == 9
    assert str(tmp_path) not in response.text
    assert "private folder" not in response.text


def test_status_keeps_environment_source(remote_app: FastAPI) -> None:
    with TestClient(remote_app) as c:
        remote_app.state.client = _key_info_client(Settings())
        body = c.get("/api/status").json()
    assert body["key"]["source"] == "environment variable OPENROUTER_API_KEY"
    assert body["key"]["hint"] == f"…{FAKE_KEY[-4:]}"
    assert body["allow_local_paths"] is False


def test_public_key_info_only_rewrites_file_sources() -> None:
    assert _public_key_info({"source": "file /a/b/k.txt", "hint": "…1234"}) == {
        "source": "file k.txt", "hint": "…1234"}
    assert _public_key_info({"source": "file k.txt"}) == {"source": "file k.txt"}
    assert _public_key_info({"source": "settings"}) == {"source": "settings"}
    assert _public_key_info({"found": False}) == {"found": False}


# -- path loading -------------------------------------------------------------------

def test_create_app_turns_path_loading_off_by_default(client: TestClient,
                                                       tmp_path: Path) -> None:
    secret = tmp_path / "notes.txt"
    secret.write_text("private notes " * 10)
    response = client.post("/api/collections/path", json={"path": str(secret)})
    error = _assert_envelope(response, 422, "document")
    assert "turned off" in error["message"]
    assert client.get("/api/collections").json() == []


def test_path_loading_works_when_turned_on(local_client: TestClient, tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("The pump is in room 12. " * 5)
    response = local_client.post("/api/collections/path", json={"path": str(tmp_path)})
    assert response.status_code == 200, response.text
    summary = response.json()
    page_id = summary["documents"][0]["pages"][0]["id"]
    text = local_client.get(f"/api/collections/{summary['id']}/pages/{page_id}/text").json()
    assert "room 12" in text["text"]


@pytest.mark.parametrize("host, allowed", [
    ("127.0.0.1", True), ("localhost", True), ("::1", True),
    ("0.0.0.0", False), ("::", False), ("192.168.1.20", False), ("example.org", False),
])
def test_run_turns_path_loading_on_for_loopback_hosts_only(
        host: str, allowed: bool, monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str]) -> None:
    import uvicorn

    built: list[bool] = []
    served: list[dict[str, Any]] = []
    real_create_app = app_module.create_app

    def recording_create_app(settings: Any = None, **kwargs: Any) -> FastAPI:
        built.append(kwargs["allow_local_paths"])
        return real_create_app(settings, **kwargs)

    monkeypatch.setattr(app_module, "create_app", recording_create_app)
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: served.append(kwargs))
    app_module.run(host=host, port=8765, open_browser=False, settings=_settings())
    assert built == [allowed]
    assert served == [{"host": host, "port": 8765, "log_level": "warning"}]
    url = capsys.readouterr().out.split("running at ", 1)[1].split()[0]
    parts = urlsplit(url)
    assert parts.scheme == "http" and parts.port == 8765


@pytest.mark.parametrize("host, url", [
    ("127.0.0.1", "http://localhost:8765/"),
    ("0.0.0.0", "http://localhost:8765/"),
    ("::", "http://localhost:8765/"),
    ("::1", "http://[::1]:8765/"),
    ("fe80::1%en0", "http://[fe80::1%25en0]:8765/"),
    ("192.168.1.20", "http://192.168.1.20:8765/"),
])
def test_browser_url_brackets_ipv6_literals(host: str, url: str) -> None:
    assert app_module._browser_url(host, 8765) == url
    assert urlsplit(url).port == 8765


def test_probe_host_for_wildcard_binds() -> None:
    assert app_module._probe_host("0.0.0.0") == "127.0.0.1"
    assert app_module._probe_host("::") == "::1"
    assert app_module._probe_host("::1") == "::1"


# -- Host header (DNS rebinding) -------------------------------------------------------

@pytest.mark.parametrize("host", ["127.0.0.1:8765", "localhost:8765", "[::1]:8765",
                                  "localhost", "LOCALHOST:8765"])
def test_loopback_host_headers_are_accepted(local_client: TestClient, host: str) -> None:
    assert local_client.get("/api/collections", headers={"host": host}).status_code == 200


@pytest.mark.parametrize("host", ["rebind.attacker.example:8765", "rebind.attacker.example",
                                  "127.0.0.1.attacker.example:8765", "[::2]:8765"])
def test_rebound_host_header_is_rejected(local_client: TestClient, tmp_path: Path,
                                         host: str) -> None:
    (tmp_path / "secret.txt").write_text("not for websites " * 10)
    headers = {"host": host}
    assert local_client.get("/api/status", headers=headers).status_code == 400
    assert local_client.get("/api/collections", headers=headers).status_code == 400
    response = local_client.post("/api/collections/path", json={"path": str(tmp_path)},
                                 headers=headers)
    assert response.status_code == 400
    assert local_client.get("/api/collections").json() == []


def test_host_header_is_not_restricted_without_path_loading(client: TestClient) -> None:
    # Served on a LAN address: any name may reach it, and nothing local can be read.
    response = client.get("/api/collections", headers={"host": "jevkit.lan:8765"})
    assert response.status_code == 200


# -- cross-site requests (CSRF) ---------------------------------------------------------

@pytest.mark.parametrize("headers", [
    {"origin": EVIL},
    {"origin": "null"},
    {"origin": "http://localhost:3000"},  # same site, other port: still another origin
    {"origin": "https://127.0.0.1:8765"},  # other scheme
    {"sec-fetch-site": "cross-site"},
    {"origin": LOCAL, "sec-fetch-site": "cross-site"},
])
def test_cross_site_upload_is_rejected_before_reading(
        local_client: TestClient, headers: dict[str, str],
        monkeypatch: pytest.MonkeyPatch) -> None:
    import starlette.formparsers

    parsed: list[bool] = []
    real_parse = starlette.formparsers.MultiPartParser.parse

    async def recording_parse(self: Any) -> Any:
        parsed.append(True)
        return await real_parse(self)

    monkeypatch.setattr(starlette.formparsers.MultiPartParser, "parse", recording_parse)
    response = _upload(local_client, [("csrf.txt", b"injected " * 20)], name="evil",
                       headers=headers)
    _assert_envelope(response, 403, "forbidden")
    assert parsed == []
    assert local_client.get("/api/collections").json() == []


def test_cross_site_json_and_delete_are_rejected(local_client: TestClient,
                                                 tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("hello " * 20)
    origin = {"origin": EVIL}
    response = local_client.post("/api/collections/path", json={"path": str(tmp_path)},
                                 headers=origin)
    _assert_envelope(response, 403, "forbidden")
    cid = local_client.post("/api/collections/path", json={"path": str(tmp_path)}).json()["id"]
    _assert_envelope(local_client.delete(f"/api/collections/{cid}", headers=origin),
                     403, "forbidden")
    _assert_envelope(local_client.delete(f"/api/collections/{cid}",
                                         headers={"sec-fetch-site": "cross-site"}),
                     403, "forbidden")
    assert [c["id"] for c in local_client.get("/api/collections").json()] == [cid]
    _assert_envelope(local_client.post("/api/ask", json={}, headers=origin), 403, "forbidden")
    _assert_envelope(local_client.post("/api/judge", json={}, headers=origin), 403, "forbidden")


@pytest.mark.parametrize("headers", [
    {"origin": LOCAL, "sec-fetch-site": "same-origin"},
    {"origin": LOCAL + "/"},
    {"origin": "HTTP://127.0.0.1:8765"},
    {"sec-fetch-site": "none"},
    {},  # curl, scripts
])
def test_same_origin_upload_is_allowed(local_client: TestClient,
                                       headers: dict[str, str]) -> None:
    response = _upload(local_client, [("a.txt", b"hello world " * 10)], headers=headers)
    assert response.status_code == 200, response.text


def test_same_origin_on_default_port_is_allowed(remote_app: FastAPI) -> None:
    with TestClient(remote_app, base_url="http://jevkit.lan") as c:
        for origin in ("http://jevkit.lan", "http://jevkit.lan:80"):
            response = _upload(c, [("a.txt", b"hello world " * 10)], headers={"origin": origin})
            assert response.status_code == 200, response.text


def test_cross_site_reads_and_navigation_still_work(local_client: TestClient) -> None:
    # A link from another site to the app is a cross-site GET: it must still open.
    headers = {"sec-fetch-site": "cross-site", "origin": EVIL}
    assert local_client.get("/", headers=headers).status_code == 200
    assert local_client.get("/api/collections", headers=headers).status_code == 200


# -- upload limits ----------------------------------------------------------------------

def test_oversized_content_length_is_rejected_before_the_body_is_read() -> None:
    limits = Limits(max_total_bytes=1024)
    app = create_app(_settings(), limits=limits)
    sent: list[dict[str, Any]] = []

    async def receive() -> dict[str, Any]:
        raise AssertionError("the body must not be read")

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    too_big = limits.max_total_bytes + app_module.UPLOAD_OVERHEAD_BYTES + 1
    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST",
        "scheme": "http", "path": "/api/collections/upload", "raw_path": b"",
        "root_path": "", "query_string": b"", "server": ("127.0.0.1", 8765),
        "client": ("127.0.0.1", 50000),
        "headers": [(b"host", b"127.0.0.1:8765"),
                    (b"content-type", b"multipart/form-data; boundary=x"),
                    (b"content-length", str(too_big).encode())],
    }
    asyncio.run(app(scope, receive, send))
    assert sent[0]["type"] == "http.response.start"
    assert sent[0]["status"] == 413
    assert b'"code":"document"' in sent[1]["body"]


def test_oversized_upload_gets_413_envelope(monkeypatch: pytest.MonkeyPatch) -> None:
    import starlette.formparsers

    parsed: list[bool] = []
    real_parse = starlette.formparsers.MultiPartParser.parse

    async def recording_parse(self: Any) -> Any:
        parsed.append(True)
        return await real_parse(self)

    monkeypatch.setattr(starlette.formparsers.MultiPartParser, "parse", recording_parse)
    limits = Limits(max_total_bytes=1024)
    with TestClient(create_app(_settings(), limits=limits)) as c:
        big = b"a" * (limits.max_total_bytes + app_module.UPLOAD_OVERHEAD_BYTES + 10)
        error = _assert_envelope(_upload(c, [("big.txt", big)]), 413, "document")
        assert "too large" in error["message"]
        assert parsed == []
        assert c.get("/api/collections").json() == []


def test_chunked_upload_without_content_length_is_cut_off() -> None:
    limits = Limits(max_total_bytes=1024)
    boundary = "jevkitboundary"
    head = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"files\"; "
            f"filename=\"big.txt\"\r\nContent-Type: text/plain\r\n\r\n").encode()

    def body() -> Iterator[bytes]:
        yield head
        for _ in range(40):
            yield b"a" * 65536  # 2.5 MB in all, never announced up front
        yield f"\r\n--{boundary}--\r\n".encode()

    with TestClient(create_app(_settings(), limits=limits)) as c:
        response = c.post("/api/collections/upload", content=body(),
                          headers={"content-type": f"multipart/form-data; boundary={boundary}"})
        _assert_envelope(response, 413, "document")
        assert c.get("/api/collections").json() == []


def test_too_many_files_are_refused_while_parsing() -> None:
    with TestClient(create_app(_settings(), limits=Limits(max_files=2))) as c:
        files = [(f"f{i}.txt", b"hello world " * 10) for i in range(3)]
        error = _assert_envelope(_upload(c, files), 400, "bad_request")
        assert "files" in error["message"].lower()


def test_upload_within_limits_still_checks_per_file_size() -> None:
    limits = Limits(max_file_bytes=100, max_total_bytes=150)
    with TestClient(create_app(_settings(), limits=limits)) as c:
        response = _upload(c, [("a.txt", b"a" * 120), ("b.txt", b"b" * 120)])
        _assert_envelope(response, 422, "document")


# -- upload, browse, ask ------------------------------------------------------------------

def test_upload_small_text_file(client: TestClient) -> None:
    text = b"The fire pump is in room 12 on the ground floor. " * 3
    response = _upload(client, [("notes/pump.txt", text), ("notes/.DS_Store", b"junk")],
                       name="Pump notes", headers={"origin": "http://testserver"})
    assert response.status_code == 200, response.text
    summary = response.json()
    assert summary["name"] == "Pump notes"
    assert [d["name"] for d in summary["documents"]] == ["notes/pump.txt"]
    listed = client.get("/api/collections").json()
    assert [(c["id"], c["page_count"]) for c in listed] == [(summary["id"], 1)]
    page_id = summary["documents"][0]["pages"][0]["id"]
    page = client.get(f"/api/collections/{summary['id']}/pages/{page_id}/text").json()
    assert "room 12" in page["text"]
    assert client.delete(f"/api/collections/{summary['id']}").json() == {"ok": True}
    assert client.get("/api/collections").json() == []


def test_ask_with_fake_engine(remote_app: FastAPI) -> None:
    fake = FakeJev(_settings(), whole=0.0, relevance=lambda text: 0.9,
                   answer=lambda text, question: yes(0.97 if "room 12" in text else 0.1))
    with TestClient(remote_app) as c:
        remote_app.state.engine = Engine(fake)  # type: ignore[arg-type]
        cid = _upload(c, [("pump.txt", b"The fire pump is in room 12. " * 4)]).json()["id"]
        response = c.post("/api/ask", json={
            "collection_id": cid,
            "question": {"kind": "yesno", "text": "Is the fire pump in room 12?"},
        })
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["collection_id"] == cid
    assert body["question"]["text"] == "Is the fire pump in room 12?"
    assert body["answer"]
    assert fake.calls_of("answer")


def test_ask_unknown_collection_is_not_found(client: TestClient) -> None:
    response = client.post("/api/ask", json={
        "collection_id": "nope", "question": {"kind": "yesno", "text": "Is it?"}})
    _assert_envelope(response, 404, "not_found")


def test_judge_input_error_uses_bad_request_code(remote_app: FastAPI) -> None:
    from jevkit.judge import JudgeInputError

    class RaisingEngine:
        async def ask(self, *args: Any, **kwargs: Any) -> Any:
            raise JudgeInputError("Give the judge a reference or a context.")

    with TestClient(remote_app) as c:
        remote_app.state.engine = RaisingEngine()
        cid = _upload(c, [("a.txt", b"hello world " * 10)]).json()["id"]
        response = c.post("/api/ask", json={
            "collection_id": cid, "question": {"kind": "yesno", "text": "Is it?"}})
    error = _assert_envelope(response, 400, "bad_request")
    assert error["message"] == "Give the judge a reference or a context."


# -- error envelope -----------------------------------------------------------------------

def test_unknown_route_uses_envelope(client: TestClient) -> None:
    _assert_envelope(client.get("/api/nope"), 404, "not_found")
    _assert_envelope(client.get("/static/does-not-exist.js"), 404, "not_found")


def test_wrong_method_uses_envelope(client: TestClient) -> None:
    response = client.get("/api/ask")
    _assert_envelope(response, 405, "method_not_allowed")
    assert "POST" in response.headers["allow"]
    _assert_envelope(client.put("/api/collections/x"), 405, "method_not_allowed")


def test_invalid_body_uses_envelope(client: TestClient) -> None:
    _assert_envelope(client.post("/api/ask", json={"question": "x"}), 422, "invalid")
    _assert_envelope(client.post("/api/collections/path", json={"path": ""}), 422, "invalid")
    response = client.post("/api/ask", content=b"{not json",
                           headers={"content-type": "application/json"})
    _assert_envelope(response, 422, "invalid")


def test_index_and_static_are_served(client: TestClient) -> None:
    assert client.get("/").status_code == 200
    assert client.get("/api/openapi.json").status_code == 200


def test_trusted_hosts_without_path_loading_blocks_rebinding() -> None:
    """A plain create_app() served on loopback can still refuse foreign Host headers."""
    from fastapi.testclient import TestClient

    from jevkit.server.app import TRUSTED_HOSTS, create_app

    app = create_app(trusted_hosts=TRUSTED_HOSTS)
    with TestClient(app, base_url="http://rebind.attacker.example") as client:
        assert client.get("/api/collections").status_code == 400
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        assert client.get("/api/collections").status_code == 200
