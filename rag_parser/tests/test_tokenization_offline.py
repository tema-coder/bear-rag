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
   и отказ для неизвестной кодировки — тоже без сети;
7. ``SPARSE_PROVIDER=lexical`` (``LexicalSparseEncoder.encode``) использует
   тот же ``ensure_encoding``: пустой кэш + ``read_file`` → ``AssertionError``
   → работает из вендора, сеть не вызвана (M-02);
8. повреждённый вендоренный BPE (sha256 не совпал) → ``ModelUnavailableError``,
   файл не удалён и ``read_file`` не вызван (L-06);
9. корневой ``.gitattributes`` запрещает CRLF-конверсию для каталога BPE
   (``-text``), иначе checkout ломает sha256;
10. ошибки загрузки в lexical (нет кэша/``ImportError``/``OSError``) всегда
    превращаются в доменную ``ModelUnavailableError`` без ``str(exc)``.

Ни один тест не ходит в сеть: вместо загрузки подменяется
``tiktoken.load.read_file``, а реестр кодировок очищается, чтобы кэш
предыдущих тестов не маскировал путь загрузки.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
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
from rag_parser.core import tokenization as core_tokenization
from rag_parser.core.errors import ConfigurationError, ModelUnavailableError
from rag_parser.core.ports import EmbeddingProvider, ModelInfo

ENCODING = "cl100k_base"
VENDORED_FILE = VENDORED_CACHE_DIR / hashlib.sha1(
    ENCODING_URLS[ENCODING].encode("utf-8"), usedforsecurity=False
).hexdigest()
REPO_ROOT = Path(__file__).resolve().parents[2]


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
    monkeypatch.setattr(core_tokenization, "VENDORED_CACHE_DIR", empty_vendored)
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
    monkeypatch.setattr(core_tokenization, "VENDORED_CACHE_DIR", empty_vendored)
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


# --------------------------------------------------------------------------- #
# 7. M-02: SPARSE_PROVIDER=lexical идёт через ensure_encoding (без сети)
# --------------------------------------------------------------------------- #
def test_lexical_sparse_encoder_encodes_offline(monkeypatch, empty_cache_dir) -> None:
    from rag_parser.infrastructure.sparse import lexical

    _cold_caches(monkeypatch)
    lexical._get_encoding.cache_clear()
    _forbid_network(monkeypatch)

    vector = lexical.LexicalSparseEncoder().encode("a b")

    encoding = ensure_encoding(ENCODING)
    expected_ids = encoding.encode("a b", disallowed_special=())
    assert vector.indices == tuple(sorted(set(expected_ids)))
    assert all(value > 0 for value in vector.values)
    assert lexical._get_encoding() is encoding
    # Пустой пользовательский каталог не стал источником: взят вендор.
    assert core_tokenization.encoding_cache_dir() == VENDORED_CACHE_DIR


# --------------------------------------------------------------------------- #
# 8. L-06: повреждённый вендоренный BPE → доменная ошибка, без сети и удаления
# --------------------------------------------------------------------------- #
def test_corrupted_vendored_bpe_raises_without_network(
    monkeypatch, empty_cache_dir, tmp_path
) -> None:
    corrupted_dir = tmp_path / "corrupted-vendored"
    corrupted_dir.mkdir()
    corrupted = corrupted_dir / VENDORED_FILE.name
    payload = bytearray(VENDORED_FILE.read_bytes())
    payload[0] = ord("A") if payload[0] != ord("A") else ord("B")
    corrupted.write_bytes(bytes(payload))
    snapshot = corrupted.read_bytes()

    monkeypatch.setattr(core_tokenization, "VENDORED_CACHE_DIR", corrupted_dir)
    _cold_caches(monkeypatch)
    _forbid_network(monkeypatch)

    with pytest.raises(ModelUnavailableError) as excinfo:
        ensure_encoding(ENCODING)

    message = str(excinfo.value)
    assert message == "vendored tiktoken BPE is corrupted"
    assert "http" not in message
    assert "9b5ad71b" not in message
    # Файл не удалён и не перезаписан, сеть не вызывалась (read_file → AssertionError).
    assert corrupted.is_file()
    assert corrupted.read_bytes() == snapshot


# --------------------------------------------------------------------------- #
# 9. L-06: .gitattributes запрещает CRLF-конверсию для BPE
# --------------------------------------------------------------------------- #
def test_gitattributes_disables_crlf_for_bpe() -> None:
    attributes = (REPO_ROOT / ".gitattributes").read_text(encoding="utf-8")
    rules = {
        line.strip()
        for line in attributes.splitlines()
        if line.strip() and not line.strip().startswith("#")
    }

    assert "rag_parser/chunkers/data/tiktoken/* -text" in rules
    assert "*.tiktoken -text" in rules
    # Байты вендора — без CR (иначе tiktoken перезагрузил бы файл из сети).
    assert b"\r" not in VENDORED_FILE.read_bytes()


def test_unreadable_vendored_bpe_raises_domain_error(
    monkeypatch, empty_cache_dir
) -> None:
    """L-06: ошибка чтения при сверке sha256 → та же доменная ошибка."""

    def _broken(path: Path) -> str:
        raise OSError("read failure")

    monkeypatch.setattr(core_tokenization, "_sha256", _broken)
    _cold_caches(monkeypatch)
    _forbid_network(monkeypatch)

    with pytest.raises(ModelUnavailableError) as excinfo:
        ensure_encoding(ENCODING)

    assert str(excinfo.value) == "vendored tiktoken BPE is corrupted"


# --------------------------------------------------------------------------- #
# 10. M-02: ошибки загрузки в lexical мапятся в доменную
# --------------------------------------------------------------------------- #
def test_lexical_propagates_domain_error_when_encoding_unavailable(
    monkeypatch, empty_cache_dir, tmp_path
) -> None:
    from rag_parser.infrastructure.sparse import lexical

    empty_vendored = tmp_path / "no-vendor"
    empty_vendored.mkdir()
    monkeypatch.setattr(core_tokenization, "VENDORED_CACHE_DIR", empty_vendored)
    lexical._get_encoding.cache_clear()
    _forbid_network(monkeypatch)

    with pytest.raises(ModelUnavailableError) as excinfo:
        lexical.LexicalSparseEncoder().encode("a b")

    message = str(excinfo.value)
    assert "not cached" in message
    assert "http" not in message


def test_lexical_maps_import_error_to_model_unavailable(monkeypatch) -> None:
    """M-02: ``ImportError`` tiktoken → доменная ошибка с role/model_name."""

    def _missing(name: str):
        raise ImportError("blocked")

    from rag_parser.infrastructure.sparse import lexical

    monkeypatch.setattr(core_tokenization, "ensure_encoding", _missing)
    lexical._get_encoding.cache_clear()

    with pytest.raises(ModelUnavailableError) as excinfo:
        lexical._get_encoding()

    assert excinfo.value.role == "sparse"
    assert excinfo.value.model_name == "tiktoken:cl100k_base"
    assert "tiktoken is required" in str(excinfo.value)


def test_lexical_maps_transport_error_to_model_unavailable(monkeypatch) -> None:
    """M-02: ``OSError``/``ValueError``→ доменная ошибка без ``str(exc)``."""

    def _broken(name: str):
        raise OSError("network down at http://internal.example")

    from rag_parser.infrastructure.sparse import lexical

    monkeypatch.setattr(core_tokenization, "ensure_encoding", _broken)
    lexical._get_encoding.cache_clear()

    with pytest.raises(ModelUnavailableError) as excinfo:
        lexical._get_encoding()

    message = str(excinfo.value)
    assert "is unavailable for SPARSE_PROVIDER=lexical" in message
    assert "http" not in message
    assert "network down" not in message
    assert excinfo.value.role == "sparse"


