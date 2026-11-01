"""Офлайн-гарантии ``tiktoken``: вендоренный BPE и fail-fast без сети (M-01).

Проверяем ровно условия security-I5-T5:

1. по умолчанию ``ensure_encoding`` работает без сети (вендоренный файл,
   ``tiktoken.load.read_file`` подменён на ``AssertionError``);
2. нет файла ни в одном кандидате и нет opt-in → ``ModelUnavailableError``
   с фиксированным текстом, сеть не вызывается;
3. ``TIKTOKEN_ALLOW_DOWNLOAD=1`` — явный opt-in: скачивание разрешено и файл
   пишется в указанный кэш;
4. ``count_tokens("a b") == 2`` при холодном/пустом ``TIKTOKEN_CACHE_DIR``
   (берётся вендоренный файл);
5. ``ChonkieEmbeddingAdapter.get_tokenizer().count_tokens_batch(["a b"])``
   работает при пустом ``TIKTOKEN_CACHE_DIR``: построение адаптера сеть не
   трогает;
6. диагностические helpers (``encoding_cache_path``/``find_cached_encoding``)
   и отказ для неизвестной кодировки — тоже без сети.

Ни один тест не ходит в сеть: вместо загрузки подменяется
``tiktoken.load.read_file``, а реестр кодировок очищается, чтобы кэш
предыдущих тестов не маскировал путь загрузки.
"""

from __future__ import annotations

import hashlib
from typing import List, Sequence

import pytest
import tiktoken.load
import tiktoken.registry

from rag_parser.chunkers import base as base_module
from rag_parser.chunkers import tokenization
from rag_parser.chunkers.tokenization import (
    ENCODING_URLS,
    VENDORED_CACHE_DIR,
    ensure_encoding,
)
from rag_parser.core.errors import ConfigurationError, ModelUnavailableError
from rag_parser.core.ports import EmbeddingProvider, ModelInfo

ENCODING = "cl100k_base"
VENDORED_FILE = VENDORED_CACHE_DIR / hashlib.sha1(
    ENCODING_URLS[ENCODING].encode("utf-8")
).hexdigest()


def _forbid_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Любая попытка чтения BPE через ``read_file`` роняет тест."""

    def _boom(blobpath: str) -> bytes:
        raise AssertionError(
            "tiktoken attempted to read a file outside the local cache"
        )

    monkeypatch.setattr(tiktoken.load, "read_file", _boom)


def _cold_caches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Сбрасывает кэши экземпляров, чтобы загрузка шла с диска/из опт-ина."""
    monkeypatch.setattr(base_module, "_ENCODINGS", {})
    monkeypatch.setattr(tiktoken.registry, "ENCODINGS", {})


@pytest.fixture
def offline_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """По умолчанию: нет env-переопределений и нет opt-in на скачивание."""
    monkeypatch.delenv("TIKTOKEN_CACHE_DIR", raising=False)
    monkeypatch.delenv("DATA_GYM_CACHE_DIR", raising=False)
    monkeypatch.delenv("TIKTOKEN_ALLOW_DOWNLOAD", raising=False)


@pytest.fixture
def empty_cache_dir(monkeypatch: pytest.MonkeyPatch, tmp_path):
    """Пустой ``TIKTOKEN_CACHE_DIR`` (как «холодный» кэш на стенде)."""
    cache_dir = tmp_path / "cold-cache"
    cache_dir.mkdir()
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(cache_dir))
    monkeypatch.delenv("DATA_GYM_CACHE_DIR", raising=False)
    monkeypatch.delenv("TIKTOKEN_ALLOW_DOWNLOAD", raising=False)
    return cache_dir


class _Provider(EmbeddingProvider):
    """Минимальный провайдер: адаптеру нужны только ``info()``/``dimension``."""

    @property
    def dimension(self) -> int:
        return 4

    def embed(self, text: str) -> List[float]:  # pragma: no cover - не вызывается
        raise AssertionError("embed must not be called by the tokenizer test")

    def embed_batch(  # pragma: no cover - не вызывается
        self, texts: Sequence[str]
    ) -> List[List[float]]:
        raise AssertionError("embed_batch must not be called by the tokenizer test")

    def info(self) -> ModelInfo:
        return ModelInfo(
            role="dense",
            provider="stub",
            model_name="stub-model",
            revision=None,
            dimension=4,
            device="cpu",
            dtype="float32",
            max_tokens=None,
            loaded=True,
        )


# --------------------------------------------------------------------------- #
# 1. Вендоренный файл работает без сети (по умолчанию)
# --------------------------------------------------------------------------- #
def test_ensure_encoding_uses_vendored_file_without_network(
    monkeypatch, offline_environment
) -> None:
    assert VENDORED_FILE.is_file(), "BPE-файл должен быть закоммичен"
    _cold_caches(monkeypatch)
    _forbid_network(monkeypatch)

    encoding = ensure_encoding(ENCODING)

    assert encoding.name == ENCODING
    assert len(encoding.encode("a b")) == 2
    # Видимый результат: tiktoken направлен на вендоренный каталог.
    assert tokenization.encoding_cache_dir() == VENDORED_CACHE_DIR


# --------------------------------------------------------------------------- #
# 2. Нет файла и нет opt-in → доменная ошибка, сеть не вызвана
# --------------------------------------------------------------------------- #
def test_missing_cache_without_opt_in_raises_without_network(
    monkeypatch, empty_cache_dir, tmp_path
) -> None:
    empty_vendored = tmp_path / "empty-vendored"
    empty_vendored.mkdir()
    monkeypatch.setattr(tokenization, "VENDORED_CACHE_DIR", empty_vendored)
    _cold_caches(monkeypatch)
    _forbid_network(monkeypatch)

    with pytest.raises(ModelUnavailableError) as excinfo:
        ensure_encoding(ENCODING)

    message = str(excinfo.value)
    assert message == (
        "tiktoken encoding cl100k_base is not cached; "
        "set TIKTOKEN_CACHE_DIR or TIKTOKEN_ALLOW_DOWNLOAD=1"
    )
    # Ни URL, ни сетевых деталей в тексте ошибки.
    assert "http" not in message
    assert "://" not in message
    assert excinfo.value.role is None
    assert list(empty_cache_dir.iterdir()) == []


# --------------------------------------------------------------------------- #
# 3. Явный opt-in — единственный путь к скачиванию
# --------------------------------------------------------------------------- #
def test_opt_in_download_writes_into_cache(monkeypatch, tmp_path) -> None:
    vendored_bytes = VENDORED_FILE.read_bytes()
    cache_dir = tmp_path / "download-cache"
    cache_dir.mkdir()
    empty_vendored = tmp_path / "empty-vendored"
    empty_vendored.mkdir()
    monkeypatch.setattr(tokenization, "VENDORED_CACHE_DIR", empty_vendored)
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(cache_dir))
    monkeypatch.delenv("DATA_GYM_CACHE_DIR", raising=False)
    monkeypatch.setenv("TIKTOKEN_ALLOW_DOWNLOAD", "1")
    _cold_caches(monkeypatch)

    calls: List[str] = []

    def _fake_read_file(blobpath: str) -> bytes:
        calls.append(blobpath)
        return vendored_bytes

    monkeypatch.setattr(tiktoken.load, "read_file", _fake_read_file)

    encoding = ensure_encoding(ENCODING)

    assert encoding.name == ENCODING
    assert calls == [ENCODING_URLS[ENCODING]]
    assert (cache_dir / VENDORED_FILE.name).read_bytes() == vendored_bytes


# --------------------------------------------------------------------------- #
# 4. count_tokens при холодном/пустом TIKTOKEN_CACHE_DIR — из вендора
# --------------------------------------------------------------------------- #
def test_count_tokens_uses_vendored_file_with_empty_cache_dir(
    monkeypatch, empty_cache_dir
) -> None:
    _cold_caches(monkeypatch)
    _forbid_network(monkeypatch)

    assert base_module.count_tokens("a b") == 2
    assert base_module.get_encoding().name == ENCODING
    # Пустой пользовательский каталог не стал источником: файл взят из вендора.
    assert tokenization.encoding_cache_dir() == VENDORED_CACHE_DIR


# --------------------------------------------------------------------------- #
# 5. Адаптер: построение/токенайзер не делают сетевых вызовов
# --------------------------------------------------------------------------- #
def test_adapter_tokenizer_counts_offline(monkeypatch, empty_cache_dir) -> None:
    from rag_parser.chunkers import chonkie_embeddings

    _cold_caches(monkeypatch)
    monkeypatch.setattr(chonkie_embeddings, "_TOKENIZER_CACHE", None)
    _forbid_network(monkeypatch)

    adapter = chonkie_embeddings.ChonkieEmbeddingAdapter(_Provider())

    assert adapter.get_tokenizer().count_tokens_batch(["a b"]) == [2]
    assert adapter.get_tokenizer() is adapter.get_tokenizer()


# --------------------------------------------------------------------------- #
# 6. Диагностика кэша и неподдерживаемые кодировки (без сети)
# --------------------------------------------------------------------------- #
def test_cache_path_helpers_and_unknown_encoding(offline_environment) -> None:
    assert tokenization.encoding_cache_path(ENCODING) == VENDORED_FILE
    assert tokenization.find_cached_encoding(ENCODING) == VENDORED_FILE

    with pytest.raises(ConfigurationError):
        tokenization.encoding_cache_path("o200k_base")
    with pytest.raises(ConfigurationError):
        ensure_encoding("o200k_base")
