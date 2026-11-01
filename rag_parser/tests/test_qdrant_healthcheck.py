"""Офлайн-тесты health-check'а Qdrant (REQ-18, RISK-7, I3-T3).

Ни сети, ни Docker, ни ``qdrant_client``: сервер-стаб поднимается на loopback
(``ThreadingHTTPServer``, порт 0) и отвечает как Qdrant v1.20. Тесты проверяют
коды возврата, состав JSON-отчёта, передачу ``api-key`` и отсутствие
traceback'ов (REQ-17) — то, что реально можно проверить без демона.
"""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional

import pytest

from rag_parser.core.config import Settings
from rag_parser.scripts import qdrant_healthcheck as hc

REPO_ROOT = Path(__file__).resolve().parents[2]
HEAVY_MODULES = ("qdrant_client", "torch", "transformers")

COLLECTION = "rag_dev"
API_KEY_VALUE = "s3cr3t-api-key-value"

DENSE_VECTORS = {"dense": {"size": 4, "distance": "Cosine"}}
SPARSE_VECTORS = {"sparse": {}}


# --------------------------------------------------------------------------- #
# Стаб-сервер Qdrant
# --------------------------------------------------------------------------- #
@dataclass
class StubState:
    """Состояние стаба: тесты меняют его, сервер читает на каждом запросе."""

    healthz_status: int = 200
    collection_status: int = 200
    collection_body: Optional[bytes] = None
    vectors: Any = field(default_factory=lambda: dict(DENSE_VECTORS))
    sparse_vectors: Any = field(default_factory=lambda: dict(SPARSE_VECTORS))
    points_count: Any = 42
    version: Optional[str] = "1.20.0"
    root_body: Optional[bytes] = None
    delay_s: float = 0.0
    requests: list = field(default_factory=list)


class _StubHandler(BaseHTTPRequestHandler):
    """Минимальный Qdrant: ``/``, ``/healthz``, ``/collections/{name}``."""

    server_version = "QdrantStub/1.20.0"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Молча: иначе каждый запрос печатается в stderr pytest.
        return

    def do_GET(self) -> None:  # noqa: N802 - имя задано BaseHTTPRequestHandler
        state: StubState = self.server.state  # type: ignore[attr-defined]
        state.requests.append(
            (self.path, {key.lower(): value for key, value in self.headers.items()})
        )
        if state.delay_s:
            time.sleep(state.delay_s)

        if self.path == "/healthz":
            self._send(state.healthz_status, {"title": "qdrant"})
            return
        if self.path == "/":
            if state.root_body is not None:
                self._send(200, state.root_body)
            elif state.version is None:
                self._send(404, {"title": "not found"})
            else:
                self._send(
                    200,
                    {"title": "qdrant - vector search engine", "version": state.version},
                )
            return
        if self.path == f"/collections/{COLLECTION}":
            if state.collection_status != 200:
                self._send(state.collection_status, {"status": {"error": "stub"}})
                return
            if state.collection_body is not None:
                self._send(200, state.collection_body)
                return
            self._send(200, self._collection_payload(state))
            return
        self._send(404, {"status": {"error": "not found"}})

    @staticmethod
    def _collection_payload(state: StubState) -> dict:
        return {
            "result": {
                "status": "green",
                "points_count": state.points_count,
                "config": {
                    "params": {
                        "vectors": state.vectors,
                        "sparse_vectors": state.sparse_vectors,
                    }
                },
            },
            "status": "ok",
            "time": 0.0,
        }

    def _send(self, status: int, payload: Any) -> None:
        body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except OSError:
            # Клиент уже закрыл соединение (тест таймаута) — это норма.
            return


@dataclass(frozen=True)
class _Stub:
    url: str
    state: StubState


@pytest.fixture
def stub():
    state = StubState()
    server = ThreadingHTTPServer(("127.0.0.1", 0), _StubHandler)
    server.daemon_threads = True
    server.state = state  # type: ignore[attr-defined]
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        yield _Stub(url=url, state=state)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _unused_port() -> int:
    """Свободный порт, который сразу закрывается: соединение будет отклонено."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _settings(
    url: str,
    *,
    timeout: float = 2.0,
    api_key: str = "",
    collection: str = COLLECTION,
) -> Settings:
    """Settings с явными значениями: ENV/``.env`` не влияют на тесты."""
    return Settings(
        QDRANT_URL=url,
        QDRANT_COLLECTION=collection,
        QDRANT_TIMEOUT_S=timeout,
        QDRANT_API_KEY=api_key,
    )


# --------------------------------------------------------------------------- #
# 1. Успешная проверка
# --------------------------------------------------------------------------- #
def test_ok_json_report(stub: _Stub, capsys) -> None:
    """``/healthz`` + ``dense``/``sparse`` → exit 0 и полный JSON-отчёт."""
    code = hc.main(["--json"], settings=_settings(stub.url))
    captured = capsys.readouterr()

    assert code == hc.EXIT_OK == 0
    assert captured.err == ""
    assert json.loads(captured.out.strip()) == {
        "status": "ok",
        "url": stub.url,
        "collection": COLLECTION,
        "dense": True,
        "sparse": True,
        "points_count": 42,
        "version": "1.20.0",
    }


def test_human_output_lists_facts(stub: _Stub, capsys) -> None:
    """Без ``--json`` — человекочитаемые строки (ops-friendly)."""
    code = hc.main([], settings=_settings(stub.url))
    out = capsys.readouterr().out

    assert code == 0
    assert "status: ok" in out
    assert f"url: {stub.url}" in out
    assert "dense: yes" in out
    assert "sparse: yes" in out
    assert "points_count: 42" in out


def test_version_is_optional(stub: _Stub, capsys) -> None:
    """Нет ``GET /`` → ключа ``version`` в JSON нет, статус всё равно ok."""
    stub.state.version = None
    code = hc.main(["--json"], settings=_settings(stub.url))
    payload = json.loads(capsys.readouterr().out)

    assert code == 0
    assert payload["status"] == "ok"
    assert "version" not in payload


def test_version_probe_ignores_broken_root_body(stub: _Stub, capsys) -> None:
    """Невалидный JSON на ``/`` не влияет на статус: версия просто не выводится."""
    stub.state.root_body = b"{not json"
    code = hc.main(["--json"], settings=_settings(stub.url))
    payload = json.loads(capsys.readouterr().out)

    assert code == 0
    assert payload["status"] == "ok"
    assert "version" not in payload


def test_missing_points_count_is_null(stub: _Stub, capsys) -> None:
    """``points_count`` не пришёл → ``null``, но проверка не падает."""
    stub.state.points_count = None
    code = hc.main(["--json"], settings=_settings(stub.url))

    assert code == 0
    assert json.loads(capsys.readouterr().out)["points_count"] is None


def test_quiet_prints_nothing(stub: _Stub, capsys) -> None:
    """``--quiet`` — только код возврата."""
    code = hc.main(["--quiet"], settings=_settings(stub.url))
    captured = capsys.readouterr()

    assert code == 0
    assert captured.out == ""
    assert captured.err == ""


# --------------------------------------------------------------------------- #
# 2. Схема коллекции (RISK-7)
# --------------------------------------------------------------------------- #
def test_missing_sparse_is_schema_mismatch(stub: _Stub, capsys) -> None:
    """Нет ``sparse`` → exit 4, в ``missing`` только ``sparse``."""
    stub.state.sparse_vectors = {"other": {}}
    code = hc.main(["--json"], settings=_settings(stub.url))
    payload = json.loads(capsys.readouterr().out)

    assert code == hc.EXIT_SCHEMA_MISMATCH == 4
    assert payload["status"] == "collection_schema_mismatch"
    assert payload["missing"] == ["sparse"]
    assert payload["dense"] is True
    assert payload["sparse"] is False


def test_missing_both_vectors_listed_in_order(stub: _Stub, capsys) -> None:
    """Оба named-вектора отсутствуют → перечислены dense и sparse."""
    stub.state.vectors = {"size": 4, "distance": "Cosine"}
    stub.state.sparse_vectors = {}
    code = hc.main(["--json"], settings=_settings(stub.url))
    payload = json.loads(capsys.readouterr().out)

    assert code == 4
    assert payload["missing"] == ["dense", "sparse"]


def test_human_output_names_missing_vector(stub: _Stub, capsys) -> None:
    """Текстовая диагностика называет отсутствующий вектор и error-токен."""
    stub.state.sparse_vectors = {}
    code = hc.main([], settings=_settings(stub.url))
    out = capsys.readouterr().out

    assert code == 4
    assert "missing: sparse" in out
    assert "error: collection_schema_mismatch" in out


# --------------------------------------------------------------------------- #
# 3. Коллекция отсутствует
# --------------------------------------------------------------------------- #
def test_collection_not_found(stub: _Stub, capsys) -> None:
    """404 на коллекции → exit 3 (ждём после ``up`` до создания коллекции)."""
    stub.state.collection_status = 404
    code = hc.main(["--json"], settings=_settings(stub.url))
    payload = json.loads(capsys.readouterr().out)

    assert code == hc.EXIT_COLLECTION_NOT_FOUND == 3
    assert payload["status"] == "collection_not_found"
    assert payload["dense"] is False
    assert payload["sparse"] is False


def test_human_output_shows_detail_for_missing_collection(stub: _Stub, capsys) -> None:
    """Текстовая диагностика несёт ``detail`` и error-токен."""
    stub.state.collection_status = 404
    code = hc.main([], settings=_settings(stub.url))
    out = capsys.readouterr().out

    assert code == 3
    assert "detail: collection_http_404" in out
    assert "error: collection_not_found" in out


# --------------------------------------------------------------------------- #
# 4. Qdrant недоступен
# --------------------------------------------------------------------------- #
def test_healthz_500_is_unavailable(stub: _Stub, capsys) -> None:
    """5xx на ``/healthz`` → exit 2, коллекция даже не запрашивается."""
    stub.state.healthz_status = 500
    code = hc.main(["--json"], settings=_settings(stub.url))
    payload = json.loads(capsys.readouterr().out)

    assert code == hc.EXIT_QDRANT_UNAVAILABLE == 2
    assert payload["status"] == "qdrant_unavailable"
    assert [path for path, _ in stub.state.requests] == ["/healthz"]


def test_collection_500_is_unavailable(stub: _Stub, capsys) -> None:
    """Сервер жив, но отвечает 5xx на коллекцию → тоже qdrant_unavailable."""
    stub.state.collection_status = 503
    code = hc.main(["--json"], settings=_settings(stub.url))
    payload = json.loads(capsys.readouterr().out)

    assert code == 2
    assert payload["detail"] == "collection_http_503"


# --------------------------------------------------------------------------- #
# 5. Соединение отклонено (без traceback)
# --------------------------------------------------------------------------- #
def test_connection_refused_is_unavailable_without_traceback(capsys) -> None:
    """Закрытый порт → exit 2, в stdout/stderr нет traceback (REQ-17)."""
    url = f"http://127.0.0.1:{_unused_port()}"
    code = hc.main(["--json"], settings=_settings(url, timeout=1.0))
    captured = capsys.readouterr()

    assert code == 2
    assert "Traceback" not in captured.out + captured.err
    assert json.loads(captured.out)["status"] == "qdrant_unavailable"
    assert captured.err == ""


# --------------------------------------------------------------------------- #
# 6. Таймаут
# --------------------------------------------------------------------------- #
def test_timeout_is_unavailable(stub: _Stub, capsys) -> None:
    """Сервер спит дольше ``QDRANT_TIMEOUT_S`` → exit 2, тест не висит."""
    stub.state.delay_s = 1.0
    started = time.monotonic()
    code = hc.main(["--json"], settings=_settings(stub.url, timeout=0.3))
    elapsed = time.monotonic() - started
    captured = capsys.readouterr()

    assert code == 2
    assert elapsed < 1.0, elapsed
    assert json.loads(captured.out)["status"] == "qdrant_unavailable"
    assert "Traceback" not in captured.out + captured.err


# --------------------------------------------------------------------------- #
# 7. API key: заголовок передан, значение не утекло
# --------------------------------------------------------------------------- #
def test_api_key_header_is_sent_and_not_leaked(stub: _Stub, capsys) -> None:
    """Непустой ключ → заголовок ``api-key``, но ключа нет в выводе."""
    code = hc.main(["--json"], settings=_settings(stub.url, api_key=API_KEY_VALUE))
    captured = capsys.readouterr()

    assert code == 0
    headers = [headers for path, headers in stub.state.requests if path == "/healthz"]
    assert headers and headers[0].get("api-key") == API_KEY_VALUE
    assert API_KEY_VALUE not in captured.out
    assert API_KEY_VALUE not in captured.err


def test_empty_api_key_sends_no_header(stub: _Stub) -> None:
    """Пустой ключ (локальный режим) → заголовка ``api-key`` нет."""
    hc.main(["--quiet"], settings=_settings(stub.url))

    headers = [headers for path, headers in stub.state.requests if path == "/healthz"]
    assert headers and "api-key" not in headers[0]


# --------------------------------------------------------------------------- #
# 8. Некорректные ответы (exit 5)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("body", "detail"),
    [
        (b"{not json", "invalid_json"),
        (b'"just a string"', "unexpected_json_root"),
        (json.dumps({"result": "nope"}).encode(), "missing_result"),
        (json.dumps({"result": {"points_count": 1}}).encode(), "missing_config_params"),
    ],
)
def test_bad_collection_payload_is_bad_response(
    stub: _Stub, capsys, body: bytes, detail: str
) -> None:
    """Невалидный JSON / неожиданная структура → exit 5 с причиной."""
    stub.state.collection_body = body
    code = hc.main(["--json"], settings=_settings(stub.url))
    captured = capsys.readouterr()

    assert code == hc.EXIT_BAD_RESPONSE == 5
    payload = json.loads(captured.out)
    assert payload["status"] == "bad_response"
    assert payload["detail"] == detail
    assert "Traceback" not in captured.out + captured.err


def test_rejected_api_key_is_bad_response(stub: _Stub, capsys) -> None:
    """401/403 — не «сервер упал», а неверный ключ: диагностика в detail."""
    stub.state.collection_status = 401
    code = hc.main(["--json"], settings=_settings(stub.url))
    payload = json.loads(capsys.readouterr().out)

    assert code == 5
    assert payload["detail"] == "collection_http_401"


def test_unexpected_error_is_reported_without_traceback(
    monkeypatch, capsys
) -> None:
    """Баг внутри проверки не должен превращаться в traceback (REQ-17)."""

    def boom(_settings: Settings) -> hc.HealthReport:
        raise RuntimeError("boom")

    monkeypatch.setattr(hc, "check", boom)
    code = hc.main(["--json"], settings=_settings("http://127.0.0.1:1"))
    captured = capsys.readouterr()

    assert code == 5
    payload = json.loads(captured.out)
    assert payload["status"] == "bad_response"
    assert payload["detail"] == "RuntimeError"
    assert "Traceback" not in captured.out + captured.err


# --------------------------------------------------------------------------- #
# 9. healthz_reachable — ожидание старта контейнера в `qdrant.sh up`
# --------------------------------------------------------------------------- #
def test_healthz_reachable_true(stub: _Stub) -> None:
    assert hc.healthz_reachable(_settings(stub.url)) is True


def test_healthz_reachable_false_on_bad_status(stub: _Stub) -> None:
    stub.state.healthz_status = 503
    assert hc.healthz_reachable(_settings(stub.url)) is False


def test_healthz_reachable_false_on_closed_port() -> None:
    url = f"http://127.0.0.1:{_unused_port()}"
    assert hc.healthz_reachable(_settings(url, timeout=0.5)) is False


# --------------------------------------------------------------------------- #
# TECH-9: импорт без qdrant_client/torch/transformers
# --------------------------------------------------------------------------- #
def test_module_imports_without_heavy_dependencies() -> None:
    """Health-check обязан работать там, где нет ML-стека и клиента Qdrant."""
    checker = (
        "import sys\n"
        "from rag_parser.scripts import qdrant_healthcheck as hc\n"
        f"heavy = [m for m in {list(HEAVY_MODULES)!r} if m in sys.modules]\n"
        "assert not heavy, heavy\n"
        "assert hc.EXIT_SCHEMA_MISMATCH == 4\n"
        "assert hc.HealthReport(status='ok', url='u', collection='c').exit_code == 0\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", checker],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
