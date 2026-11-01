"""Offline-тесты dense-провайдеров: stub, фабрика и Qwen3 (без весов).

Покрываем требования I2-T1:

* REQ-4 — размерность, L2-норма, instruction-префикс только у запроса;
* REQ-9 — выбор по ENV, неизвестный провайдер → ``ConfigurationError``;
* REQ-10 — детерминированный stub, без авто-fallback;
* REQ-20 — разбиение на батчи и номер батча в ошибке;
* REQ-24 — импорт фабрики не тянет torch/transformers;
* REQ-25 — ``ModelInfo.loaded`` отражает реальное состояние;
* REQ-27 — кэш фабрики и ``reset_provider_cache()``.

Сеть и веса моделей не используются: тесты Qwen3 подменяют загрузку и
один forward-проход.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from rag_parser.core.config import Settings, settings
from rag_parser.core.errors import ConfigurationError, ModelUnavailableError
from rag_parser.infrastructure.embeddings.qwen3.factory import (
    build_embedding_provider,
    reset_provider_cache,
)
from rag_parser.infrastructure.embeddings.qwen3.provider import (
    Qwen3EmbeddingProvider,
    _resolve_device,
    _resolve_dtype,
)
from rag_parser.infrastructure.embeddings.qwen3.stub import StubEmbeddingProvider

REPO_ROOT = Path(__file__).resolve().parents[2]


# --------------------------------------------------------------------------- #
# Fixtures / helpers
# --------------------------------------------------------------------------- #


@pytest.fixture(autouse=True)
def _fresh_factory_cache():
    """Кэш фабрики — процессный; изолируем каждый тест."""
    reset_provider_cache()
    yield
    reset_provider_cache()


def _stub_settings(**overrides) -> Settings:
    return Settings(**{"EMBEDDING_PROVIDER": "stub", **overrides})


def _install_fake_inference(monkeypatch, calls, fail_on_call=None) -> None:
    """Подменяет загрузку модели и forward-проход, считая батчи."""

    def fake_load(self) -> None:  # noqa: ANN001 - тестовая заглушка
        self._model = object()

    def fake_encode_batch(self, texts, max_tokens):  # noqa: ANN001, ANN201
        calls.append(list(texts))
        if fail_on_call is not None and len(calls) == fail_on_call:
            raise RuntimeError("CUDA out of memory")
        return [[float(len(text))] for text in texts]

    monkeypatch.setattr(Qwen3EmbeddingProvider, "_load", fake_load)
    monkeypatch.setattr(Qwen3EmbeddingProvider, "_encode_batch", fake_encode_batch)


# --------------------------------------------------------------------------- #
# Stub
# --------------------------------------------------------------------------- #


def test_stub_vector_is_deterministic() -> None:
    provider = StubEmbeddingProvider(_stub_settings(EMBEDDING_DIM=64))
    first = provider.embed("один и тот же текст")
    second = provider.embed("один и тот же текст")
    another_instance = StubEmbeddingProvider(_stub_settings(EMBEDDING_DIM=64))

    assert first == second
    assert first == another_instance.embed("один и тот же текст")
    assert provider.embed_batch(["a"])[0] == provider.embed("a")


def test_stub_vector_dimension_and_norm() -> None:
    provider = StubEmbeddingProvider(_stub_settings(EMBEDDING_DIM=128))
    vector = provider.embed("проверка размерности и нормы")

    assert len(vector) == 128
    assert all(isinstance(value, float) for value in vector)
    assert sum(value * value for value in vector) ** 0.5 == pytest.approx(1.0, abs=1e-9)


def test_stub_default_dimension_comes_from_env() -> None:
    provider = StubEmbeddingProvider(_stub_settings())
    assert provider.dimension == settings.EMBEDDING_DIM
    assert len(provider.embed("x")) == settings.EMBEDDING_DIM


def test_stub_different_texts_differ() -> None:
    provider = StubEmbeddingProvider(_stub_settings(EMBEDDING_DIM=32))
    assert provider.embed("первый") != provider.embed("второй")


def test_stub_query_has_no_asymmetry_and_info_is_loaded() -> None:
    provider = StubEmbeddingProvider(_stub_settings(EMBEDDING_DIM=16))
    info = provider.info()

    assert provider.embed_query("запрос") == provider.embed("запрос")
    assert info.provider == "stub"
    assert info.role == "dense"
    assert info.dimension == 16
    assert info.device == "cpu"
    assert info.dtype == "float32"
    assert info.loaded is True


# --------------------------------------------------------------------------- #
# Фабрика
# --------------------------------------------------------------------------- #


def test_factory_returns_stub_for_env(monkeypatch) -> None:
    monkeypatch.setattr(settings, "EMBEDDING_PROVIDER", "stub")
    assert isinstance(build_embedding_provider(), StubEmbeddingProvider)


def test_factory_rejects_unknown_provider(monkeypatch) -> None:
    monkeypatch.setattr(settings, "EMBEDDING_PROVIDER", "nope")

    with pytest.raises(ConfigurationError) as excinfo:
        build_embedding_provider()

    assert "nope" in str(excinfo.value)
    assert "stub" in str(excinfo.value)
    assert isinstance(excinfo.value, RuntimeError)


def test_factory_caches_instance_until_reset(monkeypatch) -> None:
    monkeypatch.setattr(settings, "EMBEDDING_PROVIDER", "stub")

    first = build_embedding_provider()
    second = build_embedding_provider()
    assert first is second

    reset_provider_cache()
    third = build_embedding_provider()
    assert third is not first
    assert isinstance(third, StubEmbeddingProvider)


def test_qwen3_provider_construction_is_lazy(monkeypatch) -> None:
    """Создание qwen3-провайдера не импортирует и не грузит модель."""
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "transformers", None)
    monkeypatch.setattr(settings, "EMBEDDING_PROVIDER", "qwen3")

    provider = build_embedding_provider()
    info = provider.info()

    assert isinstance(provider, Qwen3EmbeddingProvider)
    assert info.provider == "qwen3"
    assert info.role == "dense"
    assert info.model_name == settings.EMBEDDING_MODEL_NAME
    assert info.dimension == settings.EMBEDDING_DIM
    assert info.max_tokens == settings.EMBEDDING_MAX_TOKENS
    assert info.loaded is False


def test_missing_heavy_dependency_becomes_model_unavailable(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)
    provider = Qwen3EmbeddingProvider(Settings())

    with pytest.raises(ModelUnavailableError) as excinfo:
        provider.embed("текст")

    assert excinfo.value.role == "dense"
    assert excinfo.value.model_name == settings.EMBEDDING_MODEL_NAME
    assert settings.EMBEDDING_MODEL_NAME in str(excinfo.value)


def test_factory_import_does_not_pull_heavy_dependencies() -> None:
    checker = (
        "import sys\n"
        "import rag_parser.infrastructure.embeddings.qwen3.factory as factory\n"
        "heavy = [m for m in ('torch', 'transformers') if m in sys.modules]\n"
        "assert not heavy, heavy\n"
        "assert factory.build_embedding_provider is not None\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", checker],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr


# --------------------------------------------------------------------------- #
# Qwen3: батчи, префикс, dtype
# --------------------------------------------------------------------------- #


def test_embed_batch_splits_by_batch_size(monkeypatch) -> None:
    calls: list = []
    _install_fake_inference(monkeypatch, calls)
    provider = Qwen3EmbeddingProvider(Settings(EMBEDDING_BATCH_SIZE=32))

    texts = [f"text-{index}" for index in range(100)]
    vectors = provider.embed_batch(texts)

    assert len(calls) == 4
    assert [len(call) for call in calls] == [32, 32, 32, 4]
    assert vectors == [[float(len(text))] for text in texts]


def test_embed_batch_empty_input_does_not_touch_model(monkeypatch) -> None:
    calls: list = []
    _install_fake_inference(monkeypatch, calls)
    provider = Qwen3EmbeddingProvider(Settings())

    assert provider.embed_batch([]) == []
    assert calls == []


def test_batch_failure_message_names_batch_and_model(monkeypatch) -> None:
    calls: list = []
    _install_fake_inference(monkeypatch, calls, fail_on_call=2)
    provider = Qwen3EmbeddingProvider(Settings(EMBEDDING_BATCH_SIZE=32))

    with pytest.raises(ModelUnavailableError) as excinfo:
        provider.embed_batch([f"text-{index}" for index in range(40)])

    message = str(excinfo.value)
    assert "batch 2" in message
    assert settings.EMBEDDING_MODEL_NAME in message
    assert excinfo.value.model_name == settings.EMBEDDING_MODEL_NAME


def test_info_loaded_reflects_real_state(monkeypatch) -> None:
    calls: list = []
    _install_fake_inference(monkeypatch, calls)
    provider = Qwen3EmbeddingProvider(Settings())

    assert provider.info().loaded is False
    provider.embed("текст")
    assert provider.info().loaded is True


def test_embed_uses_no_instruction_prefix(monkeypatch) -> None:
    captured: list = []

    def fake_encode(self, texts):  # noqa: ANN001, ANN201
        captured.append(list(texts))
        return [[0.0] for _ in texts]

    monkeypatch.setattr(Qwen3EmbeddingProvider, "_encode", fake_encode)
    provider = Qwen3EmbeddingProvider(Settings())

    provider.embed("документ")

    assert captured == [["документ"]]


def test_embed_query_prefix_matches_official_qwen_format(monkeypatch) -> None:
    captured: list = []

    def fake_encode(self, texts):  # noqa: ANN001, ANN201
        captured.append(list(texts))
        return [[0.0] for _ in texts]

    monkeypatch.setattr(Qwen3EmbeddingProvider, "_encode", fake_encode)
    provider = Qwen3EmbeddingProvider(Settings())

    provider.embed_query("запрос")

    instruction = settings.EMBEDDING_QUERY_INSTRUCTION
    assert captured == [[f"Instruct: {instruction}\nQuery:запрос"]]
    # research-01 §2.4: пробела после ``Query:`` быть не должно.
    assert "\nQuery: " not in captured[0][0]


def test_float16_on_cpu_is_rejected_at_start() -> None:
    with pytest.raises(ConfigurationError):
        Qwen3EmbeddingProvider(
            Settings(EMBEDDING_DEVICE="cpu", EMBEDDING_DTYPE="float16")
        )


class _FakeCuda:
    def __init__(self, available: bool) -> None:
        self._available = available

    def is_available(self) -> bool:
        return self._available


class _FakeTorch:
    def __init__(self, cuda_available: bool) -> None:
        self.cuda = _FakeCuda(cuda_available)


def test_device_resolution_auto_and_explicit() -> None:
    auto = Settings(EMBEDDING_DEVICE="auto")

    assert _resolve_device(auto, _FakeTorch(True)) == "cuda"
    assert _resolve_device(auto, _FakeTorch(False)) == "cpu"
    assert _resolve_device(Settings(EMBEDDING_DEVICE="cpu"), _FakeTorch(True)) == "cpu"


def test_dtype_resolution_auto_and_explicit() -> None:
    auto = Settings(EMBEDDING_DTYPE="auto")

    assert _resolve_dtype(auto, "cpu") == "float32"
    assert _resolve_dtype(auto, "cuda") == "float16"
    assert _resolve_dtype(Settings(EMBEDDING_DTYPE="float32"), "cuda") == "float32"
    with pytest.raises(ConfigurationError):
        _resolve_dtype(Settings(EMBEDDING_DTYPE="float16"), "cpu")


def test_stub_has_no_implicit_fallback(monkeypatch) -> None:
    """Ошибка qwen3 не подменяется stub-провайдером (REQ-10)."""
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setattr(settings, "EMBEDDING_PROVIDER", "qwen3")
    provider = build_embedding_provider()

    with pytest.raises(ModelUnavailableError):
        provider.embed("текст")
    assert not isinstance(provider, StubEmbeddingProvider)
