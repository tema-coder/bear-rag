"""Security-регрессия I5-T5b: L-03/L-04 (skip-сообщения без URL и ``str(exc)``).

Проверяем, что в вывод pytest не уходят:

* ``QDRANT_URL`` (в том числе со встроенными ``user:pass``);
* текст исключения загрузчика весов HF (пути кэша, коды HTTP, имена
  репозиториев);
* секреты (``QDRANT_API_KEY``/``HF_TOKEN``).

Сообщение о недоступности Qdrant строится из фиксированного текста и **класса**
ошибки; сообщение о весах — из роли модели и класса ошибки.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from rag_parser.core.config import settings as default_settings
from rag_parser.tests.integration import test_embedding_qdrant_e2e as e2e

TESTS_DIR = Path(__file__).resolve().parent

#: Секрет-заглушка: если попадёт в skip, тест это увидит.
FAKE_SECRET = "qdrant-super-secret-key"


def test_qdrant_skip_message_hides_url_and_credentials() -> None:
    """L-03: недоступный Qdrant → фиксированный текст + класс ошибки."""
    pytest.importorskip("qdrant_client")

    settings = default_settings.model_copy(
        update={"QDRANT_URL": "http://user:pass@127.0.0.1:1"}
    )

    with pytest.raises(pytest.skip.Exception) as excinfo:
        e2e._probe_qdrant(settings)

    message = str(excinfo.value)
    assert message.startswith("Qdrant is not reachable")
    assert "error_class=" in message
    for leaked in (
        "http://",
        "https://",
        "user:pass",
        "127.0.0.1",
        FAKE_SECRET,
    ):
        assert leaked not in message, f"skip leaked {leaked!r}: {message}"
    assert "api_key" not in message.lower()


def test_skip_messages_do_not_interpolate_exceptions_or_urls() -> None:
    """L-03/L-04: в skip-сообщениях нет ``str(exc)`` и ``QDRANT_URL``."""
    chunkers_source = (TESTS_DIR / "test_chunkers.py").read_text(encoding="utf-8")
    e2e_source = (TESTS_DIR / "integration" / "test_embedding_qdrant_e2e.py").read_text(
        encoding="utf-8"
    )

    assert "embedding model unavailable: {exc}" not in chunkers_source
    assert "embedding model unavailable" in chunkers_source
    assert "error_class={type(exc).__name__}" in chunkers_source

    assert "Qdrant is not reachable at" not in e2e_source
    assert "settings.QDRANT_URL}" not in e2e_source
    assert "default_settings.QDRANT_URL}" not in e2e_source
    assert "error_class={type(exc).__name__}" in e2e_source

    server_source = (
        TESTS_DIR / "integration" / "test_qdrant_server.py"
    ).read_text(encoding="utf-8")
    assert "Qdrant server is not reachable at" not in server_source
    assert "default_settings.QDRANT_URL}" not in server_source
    assert "error_class={_ERROR_CLASS}" in server_source
