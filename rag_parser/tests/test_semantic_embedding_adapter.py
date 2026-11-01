"""Offline-тесты моста ``EmbeddingProvider`` → chonkie ``BaseEmbeddings``.

Покрываем I5-T1 (REQ-26, RISK-11):

* ``embed``/``embed_batch`` отдают ``np.float32``-массивы нужной формы и
  сохраняют порядок;
* ``dimension`` берётся у провайдера;
* ``get_tokenizer()`` — объект с ``count_tokens_batch`` (а не функция);
* ``similarity`` наследуется из ``BaseEmbeddings`` (косинус);
* ошибки провайдера пробрасываются без fallback;
* ``repr`` без секретов/текста, входы провайдера не мутируются.

Сеть и веса моделей не нужны: используется детерминированный
``StubEmbeddingProvider`` и лёгкие fake-провайдеры.
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import List, Sequence

import numpy as np
import pytest

from rag_parser.chunkers.chonkie_embeddings import ChonkieEmbeddingAdapter
from rag_parser.core.errors import ConfigurationError, ModelUnavailableError
from rag_parser.core.ports import EmbeddingProvider, ModelInfo
from rag_parser.infrastructure.embeddings.qwen3.stub import StubEmbeddingProvider

REPO_ROOT = Path(__file__).resolve().parents[2]
ADAPTER_FILE = REPO_ROOT / "rag_parser" / "chunkers" / "chonkie_embeddings.py"
TEST_FILE = Path(__file__).resolve()


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


class _ListProvider(EmbeddingProvider):
    """Провайдер, возвращающий фиксированные ``list``-вектора."""

    def __init__(self, vectors: List[List[float]]) -> None:
        self._vectors = vectors
        self.calls: List[str] = []
        self.batch_calls: List[List[str]] = []
        self.vectors = vectors  # публичный снимок для проверки immutability

    @property
    def dimension(self) -> int:
        return len(self._vectors[0])

    def embed(self, text: str) -> List[float]:
        self.calls.append(text)
        return self._vectors[0]

    def embed_batch(self, texts: Sequence[str]) -> List[List[float]]:
        self.batch_calls.append(list(texts))
        return [self._vectors[i] for i in range(len(texts))]

    def info(self) -> ModelInfo:
        return ModelInfo(
            role="dense",
            provider="fake",
            model_name="fake-dense",
            revision=None,
            dimension=self.dimension,
            device="cpu",
            dtype="float32",
            max_tokens=None,
            loaded=True,
        )


class _BrokenProvider(EmbeddingProvider):
    """Провайдер, у которого модель недоступна."""

    @property
    def dimension(self) -> int:
        return 4

    def embed(self, text: str) -> List[float]:
        raise ModelUnavailableError(
            "weights are missing", role="dense", model_name="fake-dense"
        )

    def embed_batch(self, texts: Sequence[str]) -> List[List[float]]:
        raise ModelUnavailableError(
            "weights are missing", role="dense", model_name="fake-dense"
        )

    def info(self) -> ModelInfo:
        return ModelInfo(
            role="dense",
            provider="fake",
            model_name="fake-dense",
            revision=None,
            dimension=4,
            device="cpu",
            dtype="float32",
            max_tokens=None,
            loaded=False,
        )


class _ShortBatchProvider(_ListProvider):
    """Провайдер, теряющий вектора в батче (нарушение контракта)."""

    def embed_batch(self, texts: Sequence[str]) -> List[List[float]]:
        self.batch_calls.append(list(texts))
        return [self._vectors[0]]


@pytest.fixture()
def stub_adapter() -> ChonkieEmbeddingAdapter:
    return ChonkieEmbeddingAdapter(StubEmbeddingProvider())


# --------------------------------------------------------------------------- #
# 1-3. Вектора, батч, размерность
# --------------------------------------------------------------------------- #


def test_embed_returns_float32_vector(stub_adapter: ChonkieEmbeddingAdapter) -> None:
    vector = stub_adapter.embed("тестовый текст")

    assert isinstance(vector, np.ndarray)
    assert vector.dtype == np.float32
    assert vector.shape == (stub_adapter.dimension,)


def test_embed_batch_keeps_order_and_shape(
    stub_adapter: ChonkieEmbeddingAdapter,
) -> None:
    texts = ["первый", "второй"]
    vectors = stub_adapter.embed_batch(texts)

    assert len(vectors) == len(texts)
    assert all(isinstance(vector, np.ndarray) for vector in vectors)
    assert all(vector.dtype == np.float32 for vector in vectors)
    assert all(vector.shape == (stub_adapter.dimension,) for vector in vectors)
    # Порядок сохранён: батч совпадает с поштучными вызовами.
    np.testing.assert_array_equal(vectors[0], stub_adapter.embed("первый"))
    np.testing.assert_array_equal(vectors[1], stub_adapter.embed("второй"))


def test_dimension_matches_provider() -> None:
    provider = StubEmbeddingProvider()
    adapter = ChonkieEmbeddingAdapter(provider)

    assert adapter.dimension == provider.dimension


# --------------------------------------------------------------------------- #
# 4. Токенайзер-объект (RISK-11)
# --------------------------------------------------------------------------- #


def test_get_tokenizer_is_object_with_count_tokens_batch(
    stub_adapter: ChonkieEmbeddingAdapter,
) -> None:
    tokenizer = stub_adapter.get_tokenizer()

    # Именно объект, а не голая функция (RISK-11).
    assert not inspect.isfunction(tokenizer)
    assert callable(tokenizer.count_tokens_batch)
    assert tokenizer.count_tokens_batch(["a b", "hello world"]) == [2, 2]
    assert tokenizer.count_tokens("a b") == 2
    # ``TiktokenAutoTokenizer`` в chonkie 1.7 реализует encode/decode
    # (``tokenize`` из Protocol он не предоставляет).
    encoded = tokenizer.encode("hello world")
    assert len(encoded) == 2
    assert tokenizer.decode(encoded) == "hello world"


# --------------------------------------------------------------------------- #
# 5. similarity наследуется (косинус)
# --------------------------------------------------------------------------- #


def test_similarity_is_inherited_cosine(
    stub_adapter: ChonkieEmbeddingAdapter,
) -> None:
    vector = stub_adapter.embed("текст")
    axis_vector = np.zeros(stub_adapter.dimension, dtype=np.float32)
    axis_vector[0] = 1.0

    assert float(stub_adapter.similarity(vector, vector)) == pytest.approx(1.0)
    assert float(stub_adapter.similarity(vector, axis_vector)) < 1.0
    assert "similarity" not in ChonkieEmbeddingAdapter.__dict__


# --------------------------------------------------------------------------- #
# 6. Ошибки провайдера — без fallback
# --------------------------------------------------------------------------- #


def test_provider_error_is_propagated_without_fallback() -> None:
    adapter = ChonkieEmbeddingAdapter(_BrokenProvider())

    with pytest.raises(ModelUnavailableError) as single:
        adapter.embed("текст")
    assert single.value.role == "dense"
    assert single.value.model_name == "fake-dense"

    with pytest.raises(ModelUnavailableError):
        adapter.embed_batch(["a", "b"])


def test_short_batch_raises_configuration_error() -> None:
    adapter = ChonkieEmbeddingAdapter(_ShortBatchProvider([[1.0, 0.0, 0.0, 0.0]]))

    with pytest.raises(ConfigurationError):
        adapter.embed_batch(["a", "b"])


# --------------------------------------------------------------------------- #
# 7. repr без секретов и текста
# --------------------------------------------------------------------------- #


def test_repr_has_no_secrets_or_document_text(
    stub_adapter: ChonkieEmbeddingAdapter,
) -> None:
    secret_text = "SECRET_DOCUMENT_TEXT_12345"
    stub_adapter.embed(secret_text)

    text = repr(stub_adapter)

    assert text == "ChonkieEmbeddingAdapter(provider=dense)"
    assert secret_text not in text
    assert "fake-dense" not in text
    assert "sk-" not in text

    sources = ADAPTER_FILE.read_text(encoding="utf-8") + TEST_FILE.read_text(
        encoding="utf-8"
    )
    # Склеиваем литерал, чтобы сам гейт не совпадал с искомым legacy-именем.
    forbidden_model = "deep" + "vk/" + "USER" + "-bge-m3"
    assert forbidden_model not in sources


# --------------------------------------------------------------------------- #
# 8. Провайдер не мутируется
# --------------------------------------------------------------------------- #


def test_provider_and_inputs_are_not_mutated() -> None:
    vectors = [[0.5, 0.5, 0.5, 0.5], [0.0, 1.0, 0.0, 0.0]]
    provider = _ListProvider(vectors)
    adapter = ChonkieEmbeddingAdapter(provider)
    info_before = provider.info()
    texts = ["first", "second"]

    vectors_result = adapter.embed_batch(texts)
    single = adapter.embed("first")

    # Входной список текстов и вектора провайдера не изменены.
    assert texts == ["first", "second"]
    assert provider.vectors == [[0.5, 0.5, 0.5, 0.5], [0.0, 1.0, 0.0, 0.0]]
    assert provider.batch_calls == [["first", "second"]]

    # Возвращённые массивы не алиасят данные провайдера.
    vectors_result[0][0] = 99.0
    single[1] = 42.0
    assert provider.vectors[0][0] == pytest.approx(0.5)
    assert provider.vectors[1][1] == pytest.approx(1.0)

    # Поведение и метаданные провайдера прежние.
    assert provider.info() == info_before
    assert provider.embed("first") == [0.5, 0.5, 0.5, 0.5]
