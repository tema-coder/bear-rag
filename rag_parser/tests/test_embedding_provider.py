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
import types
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


# --------------------------------------------------------------------------- #
# M-01: revision-пин HF-загрузки
# --------------------------------------------------------------------------- #


def _install_fake_hub(monkeypatch, captured: dict, commit_hash=None) -> None:
    """Подменяет ``torch``/``transformers``: запоминает kwargs загрузки."""

    class _Config:
        hidden_size = 8
        use_cache = True
        _commit_hash = commit_hash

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
            captured["tokenizer"] = {"model_name": model_name, **kwargs}
            return object()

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


def test_dense_info_revision_from_env_without_weights() -> None:
    provider = Qwen3EmbeddingProvider(
        Settings(_env_file=None, EMBEDDING_REVISION="sha-dense")
    )

    info = provider.info()

    assert info.revision == "sha-dense"
    assert info.loaded is False


def test_dense_load_passes_revision_to_hub(monkeypatch) -> None:
    captured: dict = {}
    _install_fake_hub(monkeypatch, captured)
    provider = Qwen3EmbeddingProvider(
        Settings(_env_file=None, EMBEDDING_REVISION="sha-dense")
    )

    provider._load()

    assert captured["tokenizer"]["revision"] == "sha-dense"
    assert captured["model"]["revision"] == "sha-dense"
    assert provider.info().revision == "sha-dense"


def test_dense_commit_hash_reported_when_env_is_empty(monkeypatch) -> None:
    captured: dict = {}
    _install_fake_hub(monkeypatch, captured, commit_hash="commit-abc")
    provider = Qwen3EmbeddingProvider(
        Settings(_env_file=None, EMBEDDING_REVISION="")
    )

    provider._load()

    # Пустой ENV → revision=None в вызове HF, но info() фиксирует факт.
    assert captured["model"]["revision"] is None
    assert provider.info().revision == "commit-abc"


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


# --------------------------------------------------------------------------- #
# REQ-4: pooling по attention_mask и L2-нормализация
# --------------------------------------------------------------------------- #


def test_last_token_pool_handles_both_padding_sides() -> None:
    """Пулинг = ``attention_mask.sum(-1) - 1`` (right) / ``-1`` (left).

    ``hidden[:, -1]`` без проверки стороны padding даёт ``pad``-токен при
    правом padding — именно этот случай ловит тест.
    """
    torch = pytest.importorskip("torch")
    from rag_parser.infrastructure.embeddings.qwen3.provider import _last_token_pool

    hidden = torch.arange(1.0, 13.0).reshape(2, 3, 2)  # (B=2, T=3, dim=2)

    right_mask = torch.tensor([[1, 1, 0], [1, 0, 0]])
    pooled_right = _last_token_pool(hidden, right_mask, torch)
    assert pooled_right.tolist() == hidden[[0, 1], [1, 0]].tolist()

    left_mask = torch.tensor([[0, 1, 1], [0, 0, 1]])
    pooled_left = _last_token_pool(hidden, left_mask, torch)
    assert pooled_left.tolist() == hidden[:, -1].tolist()


def test_encode_batch_normalizes_l2_in_float32() -> None:
    """REQ-4: вектор единичной L2-нормы, нормализация в fp32."""
    torch = pytest.importorskip("torch")
    import types

    class _Encoding(dict):
        def to(self, device):  # noqa: ANN001, D401 - duck typing BatchEncoding
            return self

    class _Tokenizer:
        def __call__(self, texts, **kwargs):  # noqa: ANN001, ANN003
            del kwargs
            ids = torch.tensor([[10, 11, 12]] * len(texts), dtype=torch.long)
            return _Encoding(input_ids=ids, attention_mask=torch.ones_like(ids))

    class _Model:
        device = torch.device("cpu")

        def __call__(self, **kwargs):  # noqa: ANN003
            batch = kwargs["input_ids"].shape[0]
            hidden = torch.tensor(
                [[[1.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 4.0]]],
                dtype=torch.float16,
            ).repeat(batch, 1, 1)
            return types.SimpleNamespace(last_hidden_state=hidden)

    provider = Qwen3EmbeddingProvider(Settings())
    provider._tokenizer = _Tokenizer()
    provider._model = _Model()

    vectors = provider._encode_batch(["a", "b"], max_tokens=8)

    assert len(vectors) == 2
    for vector in vectors:
        assert vector == pytest.approx([0.0, 0.0, 1.0], abs=1e-6)
        norm = sum(value * value for value in vector) ** 0.5
        assert norm == pytest.approx(1.0, abs=1e-6)


def test_stub_has_no_implicit_fallback(monkeypatch) -> None:
    """Ошибка qwen3 не подменяется stub-провайдером (REQ-10)."""
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setattr(settings, "EMBEDDING_PROVIDER", "qwen3")
    provider = build_embedding_provider()

    with pytest.raises(ModelUnavailableError):
        provider.embed("текст")
    assert not isinstance(provider, StubEmbeddingProvider)
