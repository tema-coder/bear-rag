"""Политика HF-revision (I2-T7b, R-1) и fallback ``torch_dtype=`` (L-4).

Офлайн-тесты, без сети и без весов: ``torch``/``transformers``/токенайзер
подменяются фейками, которые только запоминают kwargs загрузки.

Покрываем четыре поведения R-1:

* ``HF_REQUIRE_PINNED_REVISION=1`` + пустой ``*_REVISION`` у реального
  провайдера → :class:`ConfigurationError` **при создании** (до вызова
  ``from_pretrained``: фейковый загрузчик не вызывается ни разу);
* ``HF_REQUIRE_PINNED_REVISION=1`` + заданный ``*_REVISION`` → штатная
  загрузка, revision доходит до загрузчика;
* ``HF_REQUIRE_PINNED_REVISION=0`` + пустой ENV → ровно один ``WARNING``
  на загрузку (не на батч) с именем нужного поля;
* ``stub``/``lexical`` флагом не затронуты: ``revision=None``, старт штатный.
"""

from __future__ import annotations

import logging
import sys
import types
from typing import Optional

import pytest

from rag_parser.core.config import Settings
from rag_parser.core.errors import ConfigurationError
from rag_parser.infrastructure.embeddings.qwen3.provider import Qwen3EmbeddingProvider
from rag_parser.infrastructure.embeddings.qwen3.stub import StubEmbeddingProvider
from rag_parser.infrastructure.rerank.qwen3.provider import Qwen3Reranker
from rag_parser.infrastructure.rerank.qwen3.stub import StubReranker
from rag_parser.infrastructure.sparse import neural_sparse
from rag_parser.infrastructure.sparse.lexical import LexicalSparseEncoder
from rag_parser.infrastructure.sparse.neural_sparse import NeuralSparseEncoder
from rag_parser.infrastructure.sparse.stub import StubSparseEncoder

REVISION_ENV_KEYS = (
    "EMBEDDING_REVISION",
    "SPARSE_REVISION",
    "RERANKER_REVISION",
    "HF_REQUIRE_PINNED_REVISION",
)


@pytest.fixture(autouse=True)
def _clean_revision_env(monkeypatch):
    """Не зависим от ENV машины: политика проверяется только через Settings."""
    for key in REVISION_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


def _settings(**overrides) -> Settings:
    return Settings(_env_file=None, **overrides)


# --------------------------------------------------------------------------- #
# Фейковые загрузчики: считают вызовы, ничего не грузят
# --------------------------------------------------------------------------- #


class _RecordingLoader:
    """Загрузчик-ловушка: фиксирует kwargs и возвращает заглушку."""

    def __init__(self, captured: dict, key: str, result=None) -> None:  # noqa: ANN001
        self._captured = captured
        self._key = key
        self._result = result

    def __call__(self, model_name: str, **kwargs):  # noqa: ANN003, ANN201
        self._captured[self._key] = {"model_name": model_name, **kwargs}
        return self._result if self._result is not None else object()


def _install_fake_dense_hub(monkeypatch, captured: dict) -> None:
    loader = _RecordingLoader(captured, "tokenizer")

    class _Config:
        hidden_size = 8
        use_cache = True
        _commit_hash = None

    class _Model:
        config = _Config()

        @classmethod
        def from_pretrained(cls, model_name, **kwargs):  # noqa: ANN001, ANN003
            captured["model"] = {"model_name": model_name, **kwargs}
            return cls()

        def eval(self):  # noqa: ANN201
            return self

        def to(self, device):  # noqa: ANN001, ANN201
            return self

    class _Tokenizer:
        @staticmethod
        def from_pretrained(model_name, **kwargs):  # noqa: ANN001, ANN003
            return loader(model_name, **kwargs)

    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False),
        float32="float32",
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        types.SimpleNamespace(AutoModel=_Model, AutoTokenizer=_Tokenizer),
    )


def _install_fake_rerank_hub(monkeypatch, captured: dict) -> None:
    class _Config:
        use_cache = True
        _commit_hash = None

    class _Model:
        config = _Config()

        @classmethod
        def from_pretrained(cls, model_name, **kwargs):  # noqa: ANN001, ANN003
            captured["model"] = {"model_name": model_name, **kwargs}
            return cls()

        def eval(self):  # noqa: ANN201
            return self

        def to(self, device):  # noqa: ANN001, ANN201
            return self

    class _Tokenizer:
        unk_token_id = 0
        pad_token_id = 0

        @staticmethod
        def from_pretrained(model_name, **kwargs):  # noqa: ANN001, ANN003
            captured["tokenizer"] = {"model_name": model_name, **kwargs}
            return _Tokenizer()

        def convert_tokens_to_ids(self, token):  # noqa: ANN001, ANN201
            return {"no": 2152, "yes": 9693}[token]

    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False),
        float32="float32",
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        types.SimpleNamespace(AutoModelForCausalLM=_Model, AutoTokenizer=_Tokenizer),
    )


class _RecordingTokenizerClass:
    def __init__(self, captured: dict) -> None:
        self._captured = captured

    def from_pretrained(self, model_name: str, **kwargs):  # noqa: ANN003, ANN201
        self._captured["tokenizer"] = {"model_name": model_name, **kwargs}
        return object()


# --------------------------------------------------------------------------- #
# R-1: fail-fast при HF_REQUIRE_PINNED_REVISION=1 (до загрузки весов)
# --------------------------------------------------------------------------- #


def test_dense_flag_one_empty_revision_fails_before_loading(monkeypatch) -> None:
    captured: dict = {}
    _install_fake_dense_hub(monkeypatch, captured)

    with pytest.raises(ConfigurationError) as excinfo:
        Qwen3EmbeddingProvider(
            _settings(EMBEDDING_REVISION="", HF_REQUIRE_PINNED_REVISION=True)
        )

    message = str(excinfo.value)
    assert "HF_REQUIRE_PINNED_REVISION" in message
    assert "EMBEDDING_REVISION" in message
    # Ключевое: ни одного обращения к HF Hub — ошибка до загрузки весов.
    assert captured == {}


def test_rerank_flag_one_empty_revision_fails_before_loading(monkeypatch) -> None:
    captured: dict = {}
    _install_fake_rerank_hub(monkeypatch, captured)

    with pytest.raises(ConfigurationError) as excinfo:
        Qwen3Reranker(
            _settings(RERANKER_REVISION="", HF_REQUIRE_PINNED_REVISION=True)
        )

    message = str(excinfo.value)
    assert "HF_REQUIRE_PINNED_REVISION" in message
    assert "RERANKER_REVISION" in message
    assert captured == {}


@pytest.mark.parametrize("provider", ["neural_sparse", "splade"])
def test_sparse_flag_one_empty_revision_fails_before_loading(
    monkeypatch, provider: str
) -> None:
    captured: dict = {}
    monkeypatch.setattr(
        neural_sparse,
        "_import_transformers",
        lambda name, source: _RecordingTokenizerClass(captured),
    )

    with pytest.raises(ConfigurationError) as excinfo:
        NeuralSparseEncoder(
            _settings(SPARSE_REVISION="", HF_REQUIRE_PINNED_REVISION=True),
            provider=provider,
        )

    message = str(excinfo.value)
    assert "HF_REQUIRE_PINNED_REVISION" in message
    assert "SPARSE_REVISION" in message
    assert captured == {}


def test_flag_one_with_pinned_revision_still_loads(monkeypatch) -> None:
    captured: dict = {}
    _install_fake_dense_hub(monkeypatch, captured)
    provider = Qwen3EmbeddingProvider(
        _settings(EMBEDDING_REVISION="sha-42", HF_REQUIRE_PINNED_REVISION=True)
    )

    provider._load()

    assert captured["tokenizer"]["revision"] == "sha-42"
    assert captured["model"]["revision"] == "sha-42"
    assert provider.info().revision == "sha-42"


def test_flag_one_with_pinned_revision_sparse_and_rerank_start() -> None:
    sparse = NeuralSparseEncoder(
        _settings(SPARSE_REVISION="deadbeef", HF_REQUIRE_PINNED_REVISION=True),
        provider="neural_sparse",
    )
    reranker = Qwen3Reranker(
        _settings(RERANKER_REVISION="sha-rr", HF_REQUIRE_PINNED_REVISION=True)
    )

    assert sparse.info().revision == "deadbeef"
    assert reranker.info().revision == "sha-rr"


# --------------------------------------------------------------------------- #
# R-1: флаг 0 — ровно один WARNING на загрузку
# --------------------------------------------------------------------------- #


def _mutable_ref_warnings(records, marker: str) -> list:
    return [
        record.getMessage()
        for record in records
        if "mutable ref" in record.getMessage() and marker in record.getMessage()
    ]


def test_dense_flag_zero_warns_once_per_load(monkeypatch, caplog) -> None:
    captured: dict = {}
    _install_fake_dense_hub(monkeypatch, captured)
    provider = Qwen3EmbeddingProvider(
        _settings(EMBEDDING_REVISION="", HF_REQUIRE_PINNED_REVISION=False)
    )

    with caplog.at_level(logging.WARNING):
        provider._load()
        provider._load()  # повторный вызов не перезагружает веса

    warnings = _mutable_ref_warnings(caplog.records, "EMBEDDING_REVISION")
    assert len(warnings) == 1
    assert provider.info().model_name in warnings[0]
    assert provider.info().revision is None


def test_sparse_flag_zero_warns_once_per_load(monkeypatch, caplog) -> None:
    captured: dict = {}
    encoder = NeuralSparseEncoder(
        _settings(SPARSE_REVISION="", HF_REQUIRE_PINNED_REVISION=False),
        provider="neural_sparse",
    )
    monkeypatch.setattr(
        neural_sparse,
        "_import_transformers",
        lambda name, source: _RecordingTokenizerClass(captured),
    )

    with caplog.at_level(logging.WARNING):
        encoder._ensure_tokenizer()
        encoder._ensure_tokenizer()

    warnings = _mutable_ref_warnings(caplog.records, "SPARSE_REVISION")
    assert len(warnings) == 1
    assert encoder.info().model_name in warnings[0]


def test_rerank_flag_zero_warns_once_per_load(monkeypatch, caplog) -> None:
    captured: dict = {}
    _install_fake_rerank_hub(monkeypatch, captured)
    reranker = Qwen3Reranker(
        _settings(RERANKER_REVISION="", HF_REQUIRE_PINNED_REVISION=False)
    )

    with caplog.at_level(logging.WARNING):
        reranker._load()
        reranker._load()

    warnings = _mutable_ref_warnings(caplog.records, "RERANKER_REVISION")
    assert len(warnings) == 1
    assert reranker.info().model_name in warnings[0]


def test_flag_zero_does_not_warn_when_revision_is_pinned(monkeypatch, caplog) -> None:
    captured: dict = {}
    _install_fake_dense_hub(monkeypatch, captured)
    provider = Qwen3EmbeddingProvider(
        _settings(EMBEDDING_REVISION="sha-42", HF_REQUIRE_PINNED_REVISION=False)
    )

    with caplog.at_level(logging.WARNING):
        provider._load()

    assert _mutable_ref_warnings(caplog.records, "EMBEDDING_REVISION") == []


# --------------------------------------------------------------------------- #
# R-1: stub/lexical флаг не затрагивает
# --------------------------------------------------------------------------- #


def test_stub_and_lexical_ignore_pinned_flag() -> None:
    pinned = _settings(HF_REQUIRE_PINNED_REVISION=True)

    dense = StubEmbeddingProvider(pinned)
    reranker = StubReranker(pinned)
    sparse_stub = StubSparseEncoder(pinned)
    lexical = LexicalSparseEncoder(pinned)

    assert dense.info().revision is None
    assert dense.embed("x")
    assert reranker.info().revision is None
    assert sparse_stub.info().revision is None
    assert lexical.info().revision is None
    assert sparse_stub.encode("текст").indices


# --------------------------------------------------------------------------- #
# L-4: fallback dtype= → torch_dtype= сохраняет revision
# --------------------------------------------------------------------------- #


def test_sparse_from_pretrained_fallback_keeps_revision() -> None:
    calls: list = []

    class _FakeMaskedLM:
        @classmethod
        def from_pretrained(cls, model_name, **kwargs):  # noqa: ANN001, ANN003
            calls.append({"model_name": model_name, **kwargs})
            if "dtype" in kwargs:
                raise TypeError("got an unexpected keyword argument 'dtype'")
            return "fallback-model"

    revision: Optional[str] = "sha-fallback"
    result = NeuralSparseEncoder._from_pretrained(
        _FakeMaskedLM,
        "org/model",
        types.SimpleNamespace(float32="float32"),
        None,
        revision,
    )

    assert result == "fallback-model"
    assert len(calls) == 2
    assert calls[0]["revision"] == "sha-fallback"
    assert calls[1]["revision"] == "sha-fallback"
    assert "dtype" in calls[0]
    assert "torch_dtype" in calls[1]
