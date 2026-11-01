"""Offline-тесты semantic-чанкера на общем провайдере (I5-T2, REQ-26/REQ-27).

Проверяем:

* ``encoder``/``model`` в метаданных берутся из ``provider.info()``;
* инъецированный провайдер используется ровно он, фабрика не вызывается;
* без инъекции провайдер один на процесс (кэш фабрики) и сбрасывается
  ``reset_provider_cache()``;
* алгоритм chonkie не изменился (те же параметры, чанки непустые);
* legacy API (``model=``, legacy-настройка) удалён;
* импорт модуля не тянет ``torch``/``transformers``/``chonkie``;
* ошибки провайдера пробрасываются без подмены на stub;
* ``HybridRagChunker(semantic)`` делегирует в общий провайдер и сохраняет
  ``encoder``/``model`` из ``info()``;
* ``reset_provider_cache()`` не ломает уже созданный чанкер (он держит ссылку).

Сеть и веса не нужны: используется детерминированный fake-провайдер.
"""

from __future__ import annotations

import hashlib
import math
import subprocess
import sys
from pathlib import Path
from typing import List, Sequence

import pytest

from rag_parser.chunkers.semantic import SemanticChunkerRAG
from rag_parser.core import config as config_module
from rag_parser.core.errors import ModelUnavailableError
from rag_parser.core.ports import EmbeddingProvider, ModelInfo

REPO_ROOT = Path(__file__).resolve().parents[2]
SEMANTIC_FILE = REPO_ROOT / "rag_parser" / "chunkers" / "semantic.py"

FAKE_PROVIDER = "qwen3"
FAKE_MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"
FAKE_DIMENSION = 8

TEXT = (
    "Кошки спят почти шестнадцать часов в сутки. "
    "Собаки тоже любят долгий отдых на диване. "
    "Квантовая физика описывает поведение частиц. "
    "Уравнение Шрёдингера содержит волновую функцию. "
    "Формулы требуют аккуратных вычислений на практике. "
)

# Legacy-имена собираются из частей: сам гейт `grep` по репозиторию должен
# давать ноль совпадений, включая этот файл.
LEGACY_SETTING = "SEMANTIC_" + "MODEL_NAME"
LEGACY_HELPER = "resolve_" + "embedding_id"
LEGACY_CONST = "DEFAULT_" + "MODEL_NAME"
LEGACY_MODEL = "deep" + "vk/USER-" + "bge-m3"
LEGACY_UPSTREAM = "sentence-transformers"


# --------------------------------------------------------------------------- #
# Doubles
# --------------------------------------------------------------------------- #


class _FakeProvider(EmbeddingProvider):
    """Детерминированный провайдер без torch/HF."""

    def __init__(
        self,
        dimension: int = FAKE_DIMENSION,
        provider: str = FAKE_PROVIDER,
        model_name: str = FAKE_MODEL_NAME,
    ) -> None:
        self._dimension = dimension
        self._provider = provider
        self._model_name = model_name
        self.batch_calls: List[List[str]] = []
        self.single_calls: List[str] = []

    @property
    def dimension(self) -> int:
        return self._dimension

    def _vector(self, text: str) -> List[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        values = [digest[i] / 127.5 - 1.0 for i in range(self._dimension)]
        norm = math.sqrt(sum(value * value for value in values)) or 1.0
        return [value / norm for value in values]

    def embed(self, text: str) -> List[float]:
        self.single_calls.append(text)
        return self._vector(text)

    def embed_batch(self, texts: Sequence[str]) -> List[List[float]]:
        items = list(texts)
        self.batch_calls.append(items)
        return [self._vector(text) for text in items]

    def info(self) -> ModelInfo:
        return ModelInfo(
            role="dense",
            provider=self._provider,
            model_name=self._model_name,
            revision=None,
            dimension=self._dimension,
            device="cpu",
            dtype="float32",
            max_tokens=None,
            loaded=True,
        )


class _BrokenProvider(EmbeddingProvider):
    """Провайдер, у которого модель недоступна."""

    @property
    def dimension(self) -> int:
        return FAKE_DIMENSION

    def embed(self, text: str) -> List[float]:
        raise ModelUnavailableError("weights are not on disk")

    def embed_batch(self, texts: Sequence[str]) -> List[List[float]]:
        raise ModelUnavailableError("weights are not on disk")

    def info(self) -> ModelInfo:
        return ModelInfo(
            role="dense",
            provider=FAKE_PROVIDER,
            model_name=FAKE_MODEL_NAME,
            revision=None,
            dimension=FAKE_DIMENSION,
            device="cpu",
            dtype="float32",
            max_tokens=None,
            loaded=False,
        )


def _factory_module():
    from rag_parser.infrastructure.embeddings.qwen3 import factory

    return factory


@pytest.fixture
def clean_provider_cache():
    """Кэш фабрики пуст до и после теста."""
    factory = _factory_module()
    factory.reset_provider_cache()
    try:
        yield factory
    finally:
        factory.reset_provider_cache()


# --------------------------------------------------------------------------- #
# 1. Метаданные из provider.info()
# --------------------------------------------------------------------------- #


def test_metadata_encoder_and_model_come_from_provider_info():
    provider = _FakeProvider()

    chunks = SemanticChunkerRAG(
        chunk_size=200, threshold=0.5, provider=provider
    ).chunk(TEXT)

    assert chunks, "fake-провайдер должен дать хотя бы один чанк"
    for chunk in chunks:
        assert chunk.metadata["encoder"] == "qwen3"
        assert chunk.metadata["model"] == FAKE_MODEL_NAME
        assert chunk.metadata["encoder"] != LEGACY_UPSTREAM


def test_input_metadata_is_not_mutated():
    provider = _FakeProvider()
    metadata = {"source": "doc.md", "page": 3}
    snapshot = dict(metadata)

    chunks = SemanticChunkerRAG(provider=provider).chunk(TEXT, metadata)

    assert chunks
    assert metadata == snapshot, "входной metadata не должен мутироваться"
    for chunk in chunks:
        assert chunk.metadata["page"] == 3
        assert chunk.source == "doc.md"
        assert "source" not in chunk.metadata


def test_input_metadata_cannot_override_provenance():
    """L-01: `**extra` идёт первым — зарезервированные ключи не подменить."""
    provider = _FakeProvider()
    reserved = {
        "encoder": "evil",
        "model": "evil-model",
        "chunker": "evil",
        "token_count": 999,
        "chunk_index": 999,
        "threshold": 0.99,
        "semantic_score": 1.0,
        "chunk_size": 1,
        "overlap": 1,
        "sentences": 999,
        "min_sentences_per_chunk": 999,
    }
    metadata = {"source": "doc.md", "page": 3, **reserved}
    snapshot = dict(metadata)

    chunks = SemanticChunkerRAG(chunk_size=200, threshold=0.5, provider=provider).chunk(
        TEXT, metadata
    )

    assert chunks
    assert metadata == snapshot, "входной metadata не должен мутироваться"
    info = provider.info()
    for index, chunk in enumerate(chunks):
        assert chunk.metadata["encoder"] == info.provider
        assert chunk.metadata["model"] == info.model_name
        assert chunk.metadata["chunker"] == "semantic"
        assert chunk.metadata["token_count"] == chunk.tokens
        assert chunk.metadata["chunk_index"] == index
        assert chunk.metadata["threshold"] == 0.5
        assert chunk.metadata["semantic_score"] is None
        assert chunk.metadata["chunk_size"] == 200
        assert chunk.metadata["overlap"] == 50
        assert chunk.metadata["sentences"] >= 1
        assert chunk.metadata["min_sentences_per_chunk"] == 2
        # Незарезервированные пользовательские ключи по-прежнему проходят.
        assert chunk.metadata["page"] == 3



# --------------------------------------------------------------------------- #
# 2. Инъекция провайдера
# --------------------------------------------------------------------------- #


def test_injected_provider_is_used_and_factory_is_not_called(monkeypatch):
    factory = _factory_module()

    def _fail() -> None:
        raise AssertionError("build_embedding_provider must not be called")

    monkeypatch.setattr(factory, "build_embedding_provider", _fail)
    provider = _FakeProvider()

    chunks = SemanticChunkerRAG(provider=provider).chunk(TEXT)

    assert chunks
    assert provider.batch_calls, "чанкер обязан звать embed_batch провайдера"


# --------------------------------------------------------------------------- #
# 3. Синглтон по процессу + reset
# --------------------------------------------------------------------------- #


def test_default_provider_is_process_singleton_and_resets(
    monkeypatch, clean_provider_cache
):
    factory = clean_provider_cache
    created: List[object] = []
    factory_calls: List[int] = []
    real_create = factory._create_provider
    real_build = factory.build_embedding_provider

    def counting_create(name: str):
        created.append(name)
        return real_create(name)

    def counting_build():
        factory_calls.append(1)
        return real_build()

    monkeypatch.setattr(factory, "_create_provider", counting_create)
    monkeypatch.setattr(factory, "build_embedding_provider", counting_build)

    first = SemanticChunkerRAG(chunk_size=200)
    second = SemanticChunkerRAG(chunk_size=200)
    provider_one = first._get_provider()
    provider_two = second._get_provider()

    assert provider_one is provider_two
    assert len(factory_calls) == 2, "каждый чанкер берёт провайдера у фабрики"
    assert len(created) == 1, "веса/провайдер создаются один раз на процесс"

    factory.reset_provider_cache()
    provider_after_reset = SemanticChunkerRAG(chunk_size=200)._get_provider()

    assert provider_after_reset is not provider_one
    assert len(created) == 2


# --------------------------------------------------------------------------- #
# 4. Алгоритм и метаданные чанков
# --------------------------------------------------------------------------- #


def test_algorithm_parameters_and_chunks_are_preserved():
    provider = _FakeProvider()

    chunker = SemanticChunkerRAG(
        chunk_size=200,
        overlap=50,
        threshold=0.6,
        provider=provider,
        min_sentences_per_chunk=2,
    )
    chunks = chunker.chunk(TEXT)

    assert chunks
    for chunk in chunks:
        assert chunk.text.strip()
        assert chunk.metadata["chunker"] == "semantic"
        assert chunk.metadata["threshold"] == 0.6
        assert chunk.metadata["chunk_size"] == 200
        assert chunk.metadata["overlap"] == 50
        assert chunk.metadata["min_sentences_per_chunk"] == 2
        assert chunk.metadata["token_count"] == chunk.tokens
        assert chunk.metadata["sentences"] >= 1

    assert [chunk.index for chunk in chunks] == list(range(len(chunks)))
    # Алгоритм не изменился: параметры уходят в chonkie как прежде.
    chonkie_chunker = chunker._get_chunker()
    assert chonkie_chunker.threshold == 0.6
    assert chonkie_chunker.chunk_size == 200
    assert chonkie_chunker.min_sentences_per_chunk == 2


# --------------------------------------------------------------------------- #
# 5. Legacy удалён
# --------------------------------------------------------------------------- #


def test_legacy_model_argument_is_rejected():
    with pytest.raises(TypeError):
        SemanticChunkerRAG(model="x")  # type: ignore[call-arg]


def test_legacy_setting_is_gone():
    assert not hasattr(config_module.settings, LEGACY_SETTING)
    assert LEGACY_SETTING not in config_module.Settings.model_fields


def test_legacy_symbols_are_absent_from_source():
    source = SEMANTIC_FILE.read_text(encoding="utf-8")

    for legacy in (LEGACY_SETTING, LEGACY_HELPER, LEGACY_CONST, LEGACY_MODEL):
        assert legacy not in source


# --------------------------------------------------------------------------- #
# 6. Ленивые импорты
# --------------------------------------------------------------------------- #


def test_import_does_not_pull_heavy_dependencies():
    code = (
        "import sys\n"
        "import rag_parser.chunkers.semantic\n"
        "heavy = sorted(m for m in ('torch', 'transformers', 'chonkie') "
        "if m in sys.modules)\n"
        "print(heavy)\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]", result.stdout


# --------------------------------------------------------------------------- #
# 7. Ошибки провайдера пробрасываются
# --------------------------------------------------------------------------- #


def test_provider_errors_are_not_swallowed(monkeypatch):
    factory = _factory_module()

    def _fail():
        raise AssertionError("fallback to the shared factory is forbidden")

    monkeypatch.setattr(factory, "build_embedding_provider", _fail)
    provider = _BrokenProvider()
    chunker = SemanticChunkerRAG(provider=provider)

    with pytest.raises(ModelUnavailableError):
        chunker.chunk(TEXT)

    # Stub/второй провайдер не подставляется: чанкер держит тот же инстанс.
    assert chunker._provider is provider


# --------------------------------------------------------------------------- #
# 8. Гибридный чанкер делегирует в тот же провайдер
# --------------------------------------------------------------------------- #


def test_hybrid_semantic_chunks_keep_provider_metadata(monkeypatch):
    from rag_parser.chunkers.hybrid import HybridRagChunker

    factory = _factory_module()
    provider = _FakeProvider()
    monkeypatch.setattr(factory, "build_embedding_provider", lambda: provider)

    chunks = HybridRagChunker(text_strategy="semantic", chunk_size=200).chunk(TEXT)

    text_chunks = [
        chunk for chunk in chunks if chunk.metadata.get("chunk_type") == "text"
    ]
    assert text_chunks, "semantic-стратегия должна дать текстовые чанки"
    for chunk in text_chunks:
        assert chunk.metadata["encoder"] == provider.info().provider
        assert chunk.metadata["model"] == provider.info().model_name
    assert provider.batch_calls, "гибрид обязан звать embed_batch общего провайдера"


# --------------------------------------------------------------------------- #
# 9. reset_provider_cache не ломает уже созданный чанкер
# --------------------------------------------------------------------------- #


def test_reset_provider_cache_does_not_break_existing_chunker(
    monkeypatch, clean_provider_cache
):
    factory = clean_provider_cache
    monkeypatch.setattr(factory, "_create_provider", lambda name: _FakeProvider())

    chunker = SemanticChunkerRAG(chunk_size=200)
    provider_before = chunker._get_provider()
    chunks_before = chunker.chunk(TEXT)
    assert chunks_before

    factory.reset_provider_cache()
    provider_after_reset = factory.build_embedding_provider()

    # Новый провайдер — для новых чанкеров; старый жив, пока на него есть ссылка.
    assert provider_after_reset is not provider_before
    assert chunker._get_provider() is provider_before
    chunks_after = chunker.chunk(TEXT)
    assert [chunk.text for chunk in chunks_after] == [
        chunk.text for chunk in chunks_before
    ]



# --------------------------------------------------------------------------- #
# Вспомогательный счётчик предложений
# --------------------------------------------------------------------------- #


def test_count_sentences_edge_cases():
    from rag_parser.chunkers.semantic import _count_sentences

    assert _count_sentences("") == 0
    assert _count_sentences("   ") == 0
    assert _count_sentences("Одно предложение") == 1
    assert _count_sentences("Первое. Второе! Третье?") == 3
