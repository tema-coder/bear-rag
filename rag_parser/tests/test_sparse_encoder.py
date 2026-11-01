"""Offline-тесты sparse-энкодеров (REQ-5, REQ-9, REQ-10, REQ-27, I2-T2).

Ни один тест здесь не грузит веса и не ходит в сеть:

* ``stub`` / ``lexical`` — реальные реализации без нейросети;
* ``neural_sparse`` / ``splade`` — проверяются на фейковых ``logits``:
  изолируется именно pooling + нелинейность + инварианты REQ-5, а загрузка
  весов остаётся в интеграционном тесте (``-m integration``).

Проверяем:
  * ``indices`` строго возрастают, ``len(indices) == len(values)``, все
    ``values > 0``, ``len <= SPARSE_TOP_TERMS`` — для всех провайдеров;
  * детерминизм и сохранение порядка в ``encode_batch``;
  * ``relu`` для ``neural_sparse`` против ``log(1 + relu)`` для ``splade``;
  * обнуление special-токенов;
  * фабрика: реестр, ``ConfigurationError`` на неизвестное значение,
    кэш «один объект на процесс» + ``reset_sparse_cache``;
  * импорт фабрики не тянет ``torch``/``transformers``/``tiktoken``
    (subprocess-проверка);
  * ENV-контракт I2-T2: дефолты, ENUM ``SPARSE_PROVIDER``, потолок
    ``SPARSE_BATCH_SIZE``.
"""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from rag_parser.core.config import (
    DEFAULT_SPARSE_MODEL_NAME,
    SPARSE_BATCH_SIZE_MAX,
    SPARSE_PROVIDER_CHOICES,
    Settings,
)
from rag_parser.core.errors import ConfigurationError, ModelUnavailableError
from rag_parser.core.ports import SparseEncoder, SparseVector
from rag_parser.infrastructure.sparse import (
    LexicalSparseEncoder,
    NeuralSparseEncoder,
    StubSparseEncoder,
    build_sparse_encoder,
    reset_sparse_cache,
    sparse_provider_names,
)
from rag_parser.infrastructure.sparse.stub import STUB_VOCAB_SIZE
from rag_parser.infrastructure.sparse._common import finalize_sparse

REPO_ROOT = Path(__file__).resolve().parents[2]
SPARSE_ENV_KEYS = (
    "SPARSE_PROVIDER",
    "SPARSE_MODEL_NAME",
    "SPARSE_REVISION",
    "SPARSE_MAX_TOKENS",
    "SPARSE_TOP_TERMS",
    "SPARSE_BATCH_SIZE",
)


# --------------------------------------------------------------------------- #
# Фикстуры и хелперы
# --------------------------------------------------------------------------- #


@pytest.fixture(autouse=True)
def _clear_factory_cache():
    """Кэш фабрики — процессный, поэтому изолируем каждый тест."""
    reset_sparse_cache()
    yield
    reset_sparse_cache()


@pytest.fixture
def make_settings(monkeypatch):
    """``Settings`` без .env и без SPARSE_* из окружения машины."""

    def _factory(**overrides) -> Settings:
        for key in SPARSE_ENV_KEYS:
            monkeypatch.delenv(key, raising=False)
        return Settings(_env_file=None, **overrides)

    return _factory


def assert_sparse_invariants(vector: SparseVector, top_terms: int) -> None:
    """Инварианты REQ-5, общие для всех провайдеров."""
    assert isinstance(vector, SparseVector)
    assert isinstance(vector.indices, tuple)
    assert isinstance(vector.values, tuple)
    assert len(vector.indices) == len(vector.values)
    assert len(vector.indices) <= top_terms
    assert all(isinstance(index, int) and index >= 0 for index in vector.indices)
    # Строго возрастающие индексы (Qdrant требует упорядоченный sparse).
    assert list(vector.indices) == sorted(set(vector.indices))
    assert all(value > 0.0 for value in vector.values)
    assert all(isinstance(value, float) for value in vector.values)


TEXTS = [
    "Область применения настоящего стандарта распространяется на изделия.",
    "Порядок сертификации продукции и правила маркировки.",
    "Порядок сертификации продукции и правила маркировки.",  # дубль
    "",
]


# --------------------------------------------------------------------------- #
# finalize_sparse: инварианты REQ-5 на «сырых» весах
# --------------------------------------------------------------------------- #


class TestFinalizeSparse:
    def test_sorts_by_index_not_by_weight(self):
        vector = finalize_sparse({9: 5.0, 2: 1.0, 5: 3.0}, top_terms=10)
        assert vector.indices == (2, 5, 9)
        assert vector.values == (1.0, 3.0, 5.0)

    def test_top_terms_selects_highest_weights(self):
        vector = finalize_sparse({1: 1.0, 2: 9.0, 3: 5.0}, top_terms=2)
        assert vector.indices == (2, 3)
        assert vector.values == (9.0, 5.0)

    def test_zeros_negatives_and_negative_indices_are_dropped(self):
        vector = finalize_sparse({1: 0.0, 2: -1.0, -3: 4.0, 4: 2.0}, top_terms=10)
        assert vector.indices == (4,)
        assert vector.values == (2.0,)

    def test_empty_input_gives_empty_vector(self):
        assert finalize_sparse({}, top_terms=10) == SparseVector((), ())

    def test_does_not_mutate_input(self):
        scores = {3: 2.0, 1: 1.0}
        finalize_sparse(scores, top_terms=1)
        assert scores == {3: 2.0, 1: 1.0}

    def test_non_positive_top_terms_rejected(self):
        with pytest.raises(ValueError):
            finalize_sparse({1: 1.0}, top_terms=0)


# --------------------------------------------------------------------------- #
# stub
# --------------------------------------------------------------------------- #


class TestStubSparseEncoder:
    def test_invariants_and_non_empty(self, make_settings):
        encoder = StubSparseEncoder(make_settings())
        vector = encoder.encode(TEXTS[0])

        assert vector.indices, "stub должен давать непустой вектор на тексте"
        assert_sparse_invariants(vector, make_settings().SPARSE_TOP_TERMS)
        assert all(0 <= index < STUB_VOCAB_SIZE for index in vector.indices)

    def test_is_deterministic(self, make_settings):
        encoder = StubSparseEncoder(make_settings())
        assert encoder.encode("Стандарт качества") == encoder.encode("Стандарт качества")

    def test_normalization_is_case_insensitive(self, make_settings):
        encoder = StubSparseEncoder(make_settings())
        assert encoder.encode("Стандарт Качества") == encoder.encode("стандарт качества")

    def test_different_texts_differ(self, make_settings):
        encoder = StubSparseEncoder(make_settings())
        assert encoder.encode("первый текст") != encoder.encode("второй текст")

    def test_empty_text_gives_empty_vector(self, make_settings):
        encoder = StubSparseEncoder(make_settings())
        assert encoder.encode("") == SparseVector(indices=(), values=())
        assert encoder.encode("   \n\t ") == SparseVector(indices=(), values=())

    def test_batch_preserves_order(self, make_settings):
        encoder = StubSparseEncoder(make_settings())
        batch = encoder.encode_batch(TEXTS)
        assert len(batch) == len(TEXTS)
        assert batch == [encoder.encode(text) for text in TEXTS]

    def test_top_terms_is_respected(self, make_settings):
        settings = make_settings(SPARSE_TOP_TERMS=3)
        encoder = StubSparseEncoder(settings)
        long_text = " ".join(f"терм{index}" for index in range(50))
        vector = encoder.encode(long_text)
        assert len(vector.indices) == 3
        assert_sparse_invariants(vector, 3)

    def test_info_reports_sparse_stub_loaded(self, make_settings):
        info = StubSparseEncoder(make_settings()).info()
        assert info.role == "sparse"
        assert info.provider == "stub"
        assert info.dimension is None
        assert info.loaded is True
        assert info.max_tokens == 512

    def test_encode_query_is_default_port_path(self, make_settings):
        """L-01/REQ-12: асимметрии нет, ``encode_query`` наследует дефолт порта."""
        encoder = StubSparseEncoder(make_settings())

        assert type(encoder).encode_query is SparseEncoder.encode_query
        assert encoder.encode_query("Стандарт качества") == encoder.encode(
            "Стандарт качества"
        )


# --------------------------------------------------------------------------- #
# lexical
# --------------------------------------------------------------------------- #


class TestLexicalSparseEncoder:
    def test_invariants(self, make_settings):
        encoder = LexicalSparseEncoder(make_settings())
        vector = encoder.encode(TEXTS[0])

        assert vector.indices
        assert_sparse_invariants(vector, make_settings().SPARSE_TOP_TERMS)
        # id tiktoken cl100k_base всегда < 100 277.
        assert all(index < 100_277 for index in vector.indices)

    def test_is_deterministic_and_batch_order(self, make_settings):
        encoder = LexicalSparseEncoder(make_settings())
        assert encoder.encode(TEXTS[0]) == encoder.encode(TEXTS[0])
        assert encoder.encode_batch(TEXTS) == [encoder.encode(text) for text in TEXTS]

    def test_repeated_token_has_higher_weight(self, make_settings):
        encoder = LexicalSparseEncoder(make_settings())
        once = encoder.encode("x x")
        twice = encoder.encode("x x x")

        pairs_once = dict(zip(once.indices, once.values))
        pairs_twice = dict(zip(twice.indices, twice.values))
        repeated = set(pairs_once) & set(pairs_twice)
        grew = [index for index in repeated if pairs_twice[index] > pairs_once[index]]

        assert grew, "повтор токена должен повышать вес"
        # Сублинейный tf: 1 + log(2), а не 1 + 2.
        for index in grew:
            assert pairs_twice[index] == pytest.approx(1.0 + math.log(2.0))

    def test_special_tokens_do_not_raise(self, make_settings):
        """``disallowed_special=()``: служебные строки — обычный текст."""
        encoder = LexicalSparseEncoder(make_settings())
        vector = encoder.encode("<|endoftext|> обычный текст")
        assert_sparse_invariants(vector, make_settings().SPARSE_TOP_TERMS)

    def test_empty_text_gives_empty_vector(self, make_settings):
        encoder = LexicalSparseEncoder(make_settings())
        assert encoder.encode("") == SparseVector(indices=(), values=())

    def test_top_terms_is_respected(self, make_settings):
        settings = make_settings(SPARSE_TOP_TERMS=2)
        encoder = LexicalSparseEncoder(settings)
        vector = encoder.encode(TEXTS[0])
        assert len(vector.indices) == 2
        assert_sparse_invariants(vector, 2)

    def test_bomb_query_stays_bounded(self, make_settings):
        """M-02: ~2 МБ ``"a " * 10**6`` не раздувают вектор.

        ``lexical`` усекает BPE-id до ``SPARSE_MAX_TOKENS`` до подсчёта
        частот, поэтому размер вектора ограничен ``SPARSE_TOP_TERMS``
        независимо от длины входа.
        """
        settings = make_settings(SPARSE_TOP_TERMS=32, SPARSE_MAX_TOKENS=512)
        encoder = LexicalSparseEncoder(settings)

        vector = encoder.encode("a " * 10**6)

        assert len(vector.indices) <= 32
        assert_sparse_invariants(vector, 32)

    def test_info_reports_sparse_lexical_loaded(self, make_settings):
        info = LexicalSparseEncoder(make_settings()).info()
        assert info.role == "sparse"
        assert info.provider == "lexical"
        assert info.model_name == "tiktoken:cl100k_base"
        assert info.dimension is None
        assert info.loaded is True

    def test_encode_query_is_default_port_path(self, make_settings):
        """L-01/REQ-12: асимметрии нет, ``encode_query`` наследует дефолт порта."""
        encoder = LexicalSparseEncoder(make_settings())

        assert type(encoder).encode_query is SparseEncoder.encode_query
        assert encoder.encode_query(TEXTS[0]) == encoder.encode(TEXTS[0])


# --------------------------------------------------------------------------- #
# neural_sparse / splade на фейковых logits (без весов)
# --------------------------------------------------------------------------- #

_VOCAB = 8
_PAD = 0  # special id


class _FakeEncoding(dict):
    """Замена ``BatchEncoding``: ``.to(device)`` возвращает себя."""

    def to(self, device):  # noqa: ANN001, D401 - duck typing
        return self


class _FakeTokenizer:
    all_special_ids = [_PAD]

    def __call__(self, text, add_special_tokens=True, **kwargs):  # noqa: ANN001
        del add_special_tokens, kwargs
        # Три токена запроса: 5, 5, 3 (дубль должен схлопнуться в словаре).
        assert isinstance(text, str)
        return {"input_ids": [5, 5, 3]}

    def convert_ids_to_tokens(self, token_id):
        return f"tok{token_id}"


class _FakeModel:
    """``BertForMaskedLM``-совместимая заглушка: только ``logits``."""

    device = "cpu"

    def __init__(self, logits):  # noqa: ANN001
        self._logits = logits

    def __call__(self, **kwargs):  # noqa: ANN003
        del kwargs
        return type("Output", (), {"logits": self._logits})()


@pytest.fixture
def fake_neural(make_settings):
    """Готовый ``NeuralSparseEncoder`` с фейковыми весами и токенайзером.

    Возвращает фабрику ``(provider) -> encoder`` с фиксированными logits:

    batch = 2 текста, T = 4, V = 8;
    в первом тексте позиция 0 — маска 0 (padding), позиция 1 = [_, 2, ...].
    """

    torch = pytest.importorskip("torch")

    def _build(provider: str) -> NeuralSparseEncoder:
        settings = make_settings(
            SPARSE_PROVIDER=provider,
            SPARSE_TOP_TERMS=4,
        )
        encoder = NeuralSparseEncoder(settings, provider=provider)
        logits = torch.tensor(
            [
                [
                    [9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0],  # маска 0 → игнор
                    [-5.0, 2.0, 0.5, 0.0, -1.0, 3.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # маска 0 → игнор
                ],
                [
                    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                ],
            ]
        )
        attention_mask = torch.tensor([[0, 1, 1, 0], [0, 0, 1, 0]])

        encoder._tokenizer = _FakeTokenizer()
        encoder._model = _FakeModel(logits)
        encoder._tokenize = lambda texts, max_tokens: _FakeEncoding(  # noqa: ARG005
            {
                "input_ids": torch.zeros((len(texts), 4), dtype=torch.long),
                "attention_mask": attention_mask[: len(texts)],
            }
        )
        return encoder

    return _build


class TestNeuralSparseFormula:
    def test_relu_pooling_for_neural_sparse(self, fake_neural):
        encoder = fake_neural("neural_sparse")
        vector = encoder.encode("первый текст")

        assert_sparse_invariants(vector, 4)
        # relu(max по непустым токенам): id1 = 2, id2 = 0.5, id5 = 3.
        # Позиции с маской 0 отбрасываются (в т.ч. id0 = 9.0 в padding),
        # id0 (special/pad) дополнительно обнуляется после pooling.
        assert vector.indices == (1, 2, 5)
        assert vector.values == pytest.approx((2.0, 0.5, 3.0))

    def test_splade_uses_log1p(self, fake_neural):
        torch = pytest.importorskip("torch")
        encoder = fake_neural("splade")
        vector = encoder.encode("первый текст")

        assert_sparse_invariants(vector, 4)
        assert vector.indices == (1, 2, 5)
        expected = torch.log1p(torch.tensor([2.0, 0.5, 3.0])).tolist()
        assert vector.values == pytest.approx(expected)

    def test_special_tokens_are_zeroed(self, fake_neural):
        for provider in ("neural_sparse", "splade"):
            encoder = fake_neural(provider)
            assert 0 not in encoder.encode("первый текст").indices

    def test_zero_rows_give_empty_vector(self, fake_neural):
        encoder = fake_neural("neural_sparse")
        batch = encoder.encode_batch(["первый текст", "второй текст"])
        # Второй текст: единственный непустой токен (позиция 2) даёт нулевые
        # logits, поэтому после pooling строка нулевая.
        assert batch[1] == SparseVector(indices=(), values=())
        assert batch[0].indices == (1, 2, 5)

    def test_batch_preserves_order(self, fake_neural):
        encoder = fake_neural("neural_sparse")
        texts = ["первый текст", "второй текст"]
        batch = encoder.encode_batch(texts)
        assert len(batch) == len(texts)
        # Одиночный encode использует ту же маску, что и первая строка батча.
        assert batch[0] == encoder.encode(texts[0])
        for vector in batch:
            assert_sparse_invariants(vector, 4)

    def test_empty_batch(self, fake_neural):
        assert fake_neural("neural_sparse").encode_batch([]) == []

    def test_info_not_loaded_before_forward(self, make_settings):
        encoder = NeuralSparseEncoder(make_settings(), provider="neural_sparse")
        info = encoder.info()
        assert info.loaded is False
        assert info.provider == "neural_sparse"
        assert info.role == "sparse"
        assert info.dimension is None
        assert info.max_tokens == 512

    def test_unknown_neural_provider_rejected(self, make_settings):
        with pytest.raises(ConfigurationError):
            NeuralSparseEncoder(make_settings(), provider="bge_m3")


class TestSparseBatching:
    """REQ-20: ``SPARSE_BATCH_SIZE`` и адресная ошибка батча.

    ``_forward_batch`` подменяется, поэтому веса не нужны: проверяется
    именно нарезка входа и текст ошибки при сбое конкретного батча.
    """

    def test_encode_batch_splits_by_batch_size(self, make_settings, monkeypatch):
        settings = make_settings(SPARSE_PROVIDER="neural_sparse", SPARSE_BATCH_SIZE=2)
        encoder = NeuralSparseEncoder(settings, provider="neural_sparse")
        calls: list = []

        monkeypatch.setattr(encoder, "_load", lambda: None)

        def fake_forward(texts, max_tokens, top_terms):  # noqa: ANN001, ARG001
            calls.append(list(texts))
            return [SparseVector((1,), (1.0,)) for _ in texts]

        monkeypatch.setattr(encoder, "_forward_batch", fake_forward)

        texts = ["t1", "t2", "t3", "t4", "t5"]
        vectors = encoder.encode_batch(texts)

        assert [len(batch) for batch in calls] == [2, 2, 1]
        assert len(vectors) == len(texts)
        # Порядок батчей = порядок входа (батчи не перемешиваются).
        assert [item for batch in calls for item in batch] == texts

    def test_batch_failure_names_batch_and_model(self, make_settings, monkeypatch):
        settings = make_settings(SPARSE_PROVIDER="neural_sparse", SPARSE_BATCH_SIZE=2)
        encoder = NeuralSparseEncoder(settings, provider="neural_sparse")
        calls: list = []

        monkeypatch.setattr(encoder, "_load", lambda: None)

        def failing_forward(texts, max_tokens, top_terms):  # noqa: ANN001, ARG001
            calls.append(list(texts))
            if len(calls) == 2:
                raise RuntimeError("CUDA out of memory")
            return [SparseVector((1,), (1.0,)) for _ in texts]

        monkeypatch.setattr(encoder, "_forward_batch", failing_forward)

        with pytest.raises(ModelUnavailableError) as excinfo:
            encoder.encode_batch(["a", "b", "c", "d"])

        message = str(excinfo.value)
        assert "batch 2" in message
        assert settings.SPARSE_MODEL_NAME in message
        assert excinfo.value.role == "sparse"
        assert excinfo.value.model_name == settings.SPARSE_MODEL_NAME


class TestNeuralSparseLoading:
    """Пути загрузки без весов: ошибки и статический ``idf.json``."""

    def test_tokenizer_load_failure_is_domain_error(self, make_settings, monkeypatch):
        from rag_parser.infrastructure.sparse import neural_sparse

        class _FailingTokenizer:
            @staticmethod
            def from_pretrained(*args, **kwargs):  # noqa: ANN002, ANN003
                raise OSError("network is unreachable")

        monkeypatch.setattr(
            neural_sparse,
            "_import_transformers",
            lambda name, source: _FailingTokenizer,
        )
        encoder = NeuralSparseEncoder(make_settings(), provider="neural_sparse")
        with pytest.raises(ModelUnavailableError) as excinfo:
            encoder.encode("текст")
        assert excinfo.value.role == "sparse"
        assert excinfo.value.model_name == make_settings().SPARSE_MODEL_NAME

    def test_idf_json_is_parsed_and_cached(self, make_settings, tmp_path, monkeypatch):
        import huggingface_hub

        idf_path = tmp_path / "idf.json"
        idf_path.write_text('{"tok1": 1.5, "tok2": "2"}', encoding="utf-8")
        calls = []

        def _fake_download(  # noqa: ANN001
            model_name, filename, token=None, revision=None
        ):
            del token, revision
            calls.append((model_name, filename))
            return str(idf_path)

        monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_download)
        encoder = NeuralSparseEncoder(make_settings(), provider="neural_sparse")

        idf = encoder._load_idf()

        assert idf == {"tok1": 1.5, "tok2": 2.0}
        assert encoder._load_idf() is idf, "idf должен кэшироваться в процессе"
        assert calls == [(make_settings().SPARSE_MODEL_NAME, "idf.json")]

    def test_idf_failure_is_domain_error(self, make_settings, monkeypatch):
        import huggingface_hub

        def _failing_download(*args, **kwargs):  # noqa: ANN002, ANN003
            raise OSError("cannot download idf.json")

        monkeypatch.setattr(huggingface_hub, "hf_hub_download", _failing_download)
        encoder = NeuralSparseEncoder(make_settings(), provider="neural_sparse")

        with pytest.raises(ModelUnavailableError):
            encoder._load_idf()


class _RecordingTokenizer:
    """Токенайзер-«бомба»: много id, но честно уважает truncation/max_length."""

    all_special_ids = [_PAD]

    def __init__(self, total_ids: int = 9000) -> None:
        self._total_ids = total_ids
        self.calls: list = []
        self.converted: list = []

    def __call__(self, text, **kwargs):  # noqa: ANN001
        self.calls.append({"text_len": len(text), **kwargs})
        limit = kwargs.get("max_length") if kwargs.get("truncation") else None
        total = min(self._total_ids, int(limit)) if limit else self._total_ids
        return {"input_ids": list(range(1, total + 1))}

    def convert_ids_to_tokens(self, token_id):  # noqa: ANN001
        self.converted.append(token_id)
        return f"tok{token_id}"


class TestNeuralSparseQueryPath:
    """Официальный query-энкодер: статический idf.json, без forward."""

    def test_idf_lookup_is_applied(self, make_settings):
        encoder = NeuralSparseEncoder(make_settings(), provider="neural_sparse")
        encoder._tokenizer = _FakeTokenizer()
        encoder._idf = {"tok5": 2.0, "tok3": 0.0}

        vector = encoder.encode_query("запрос")

        assert_sparse_invariants(vector, make_settings().SPARSE_TOP_TERMS)
        assert vector.indices == (5,)
        assert vector.values == (2.0,)

    def test_query_is_truncated_to_sparse_max_tokens(self, make_settings):
        """M-02: ~2 МБ запроса токенизируются ровно с бюджетом ``_tokenize``."""
        settings = make_settings(SPARSE_MAX_TOKENS=128, SPARSE_TOP_TERMS=256)
        encoder = NeuralSparseEncoder(settings, provider="neural_sparse")
        tokenizer = _RecordingTokenizer()
        encoder._tokenizer = tokenizer
        encoder._idf = {f"tok{index}": 1.0 for index in range(1, 129)}

        vector = encoder.encode_query("a " * 10**6)

        assert len(tokenizer.calls) == 1
        call = tokenizer.calls[0]
        assert call["text_len"] > 1_000_000
        assert call["add_special_tokens"] is False
        assert call["truncation"] is True
        assert call["max_length"] == 128
        assert call["return_token_type_ids"] is False
        # Python-цикл по id ограничен бюджетом, а не длиной запроса.
        assert len(tokenizer.converted) <= 128
        assert len(vector.indices) <= 256

    def test_query_slice_bounds_non_truncating_tokenizer(self, make_settings):
        """Defense-in-depth: токенайзер, игнорирующий kwargs, не раздувает цикл."""
        settings = make_settings(SPARSE_MAX_TOKENS=64, SPARSE_TOP_TERMS=16)
        encoder = NeuralSparseEncoder(settings, provider="neural_sparse")

        class _IgnoringTokenizer(_RecordingTokenizer):
            def __call__(self, text, **kwargs):  # noqa: ANN001, ARG002
                return {"input_ids": list(range(1, 10_001))}

        tokenizer = _IgnoringTokenizer()
        encoder._tokenizer = tokenizer
        encoder._idf = {f"tok{index}": 1.0 for index in range(1, 10_001)}

        vector = encoder.encode_query("a " * 10**6)

        assert len(tokenizer.converted) <= 64
        assert len(vector.indices) <= 16

    def test_splade_query_falls_back_to_forward(self, fake_neural):
        encoder = fake_neural("splade")
        assert encoder.encode_query("запрос") == encoder.encode("запрос")

    def test_neural_sparse_overrides_port_default(self, make_settings):
        """L-01: переопределение вызывается через тип порта (асимметрия M-02)."""
        assert NeuralSparseEncoder.encode_query is not SparseEncoder.encode_query

        encoder: SparseEncoder = NeuralSparseEncoder(
            make_settings(), provider="neural_sparse"
        )
        encoder._tokenizer = _FakeTokenizer()
        encoder._idf = {"tok5": 2.0, "tok3": 0.0}

        # Дефолт порта ушёл бы в ``encode`` → загрузка весов (ModelUnavailable);
        # здесь срабатывает idf-путь: только токен с весом > 0.
        assert encoder.encode_query("запрос") == SparseVector(
            indices=(5,), values=(2.0,)
        )


class TestSparseRevision:
    """M-01: ``SPARSE_REVISION`` доходит до info() и до загрузчиков."""

    def test_info_revision_from_env_without_weights(self, make_settings):
        encoder = NeuralSparseEncoder(
            make_settings(SPARSE_REVISION="sha-0123456789abcdef"),
            provider="neural_sparse",
        )
        info = encoder.info()
        assert info.revision == "sha-0123456789abcdef"
        assert info.loaded is False

    def test_info_revision_is_none_by_default(self, make_settings):
        info = NeuralSparseEncoder(make_settings(), provider="neural_sparse").info()
        assert info.revision is None

    def test_tokenizer_load_passes_revision(self, make_settings, monkeypatch):
        from rag_parser.infrastructure.sparse import neural_sparse

        captured = {}

        class _Tokenizer:
            @staticmethod
            def from_pretrained(model_name, **kwargs):  # noqa: ANN001, ANN003
                captured["model_name"] = model_name
                captured.update(kwargs)
                return object()

        monkeypatch.setattr(
            neural_sparse, "_import_transformers", lambda name, source: _Tokenizer
        )
        encoder = NeuralSparseEncoder(
            make_settings(SPARSE_REVISION="deadbeef"), provider="neural_sparse"
        )

        encoder._ensure_tokenizer()

        assert captured["revision"] == "deadbeef"

    def test_idf_download_uses_revision(self, make_settings, tmp_path, monkeypatch):
        import huggingface_hub

        idf_path = tmp_path / "idf.json"
        idf_path.write_text('{"tok1": 1.5}', encoding="utf-8")
        revisions: list = []

        def _fake_download(  # noqa: ANN001
            model_name, filename, token=None, revision=None
        ):
            del model_name, filename, token
            revisions.append(revision)
            return str(idf_path)

        monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_download)
        encoder = NeuralSparseEncoder(
            make_settings(SPARSE_REVISION="cafebabe"), provider="neural_sparse"
        )

        assert encoder._load_idf() == {"tok1": 1.5}
        assert revisions == ["cafebabe"]


# --------------------------------------------------------------------------- #
# Фабрика
# --------------------------------------------------------------------------- #


class TestSparseFactory:
    def test_registry_covers_spec_names(self):
        assert set(sparse_provider_names()) == {
            "neural_sparse",
            "splade",
            "lexical",
            "stub",
        }
        assert set(SPARSE_PROVIDER_CHOICES) == set(sparse_provider_names())

    @pytest.mark.parametrize(
        "provider,expected_type",
        [
            ("neural_sparse", NeuralSparseEncoder),
            ("splade", NeuralSparseEncoder),
            ("lexical", LexicalSparseEncoder),
            ("stub", StubSparseEncoder),
        ],
    )
    def test_each_provider_from_registry(self, make_settings, provider, expected_type):
        encoder = build_sparse_encoder(make_settings(SPARSE_PROVIDER=provider))
        assert isinstance(encoder, expected_type)
        assert encoder.info().provider == provider
        assert encoder.info().role == "sparse"

    def test_unknown_provider_raises_configuration_error(self, make_settings):
        settings = make_settings()
        # ``Settings`` не пропустит неизвестное значение, поэтому подменяем
        # поле напрямую — фабрика обязана валидировать и сама.
        object.__setattr__(settings, "SPARSE_PROVIDER", "bge_m3")
        with pytest.raises(ConfigurationError) as excinfo:
            build_sparse_encoder(settings)
        assert "bge_m3" in str(excinfo.value)
        assert "neural_sparse" in str(excinfo.value)

    def test_no_auto_fallback_to_stub(self, make_settings):
        """Неизвестный провайдер не превращается молча в stub."""
        settings = make_settings()
        object.__setattr__(settings, "SPARSE_PROVIDER", "unknown")
        with pytest.raises(ConfigurationError):
            build_sparse_encoder(settings)

    def test_cache_returns_single_object_and_reset_clears(self):
        first = build_sparse_encoder()
        second = build_sparse_encoder()
        assert first is second

        reset_sparse_cache()
        third = build_sparse_encoder()
        assert third is not first

    def test_explicit_settings_bypass_cache(self, make_settings):
        stub_settings = make_settings(SPARSE_PROVIDER="stub")
        first = build_sparse_encoder(stub_settings)
        second = build_sparse_encoder(stub_settings)
        assert first is not second
        assert isinstance(first, StubSparseEncoder)


# --------------------------------------------------------------------------- #
# Тяжёлые зависимости не импортируются
# --------------------------------------------------------------------------- #

HEAVY_MODULES = ("torch", "transformers", "tiktoken", "qdrant_client")


def test_factory_import_does_not_load_heavy_modules():
    code = (
        "import sys; "
        "import rag_parser.infrastructure.sparse; "
        "print(','.join(m for m in %r if m in sys.modules))" % (HEAVY_MODULES,)
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    loaded = [name for name in result.stdout.strip().split(",") if name]
    assert loaded == [], f"sparse import pulled: {loaded}"


# --------------------------------------------------------------------------- #
# ENV-контракт I2-T2
# --------------------------------------------------------------------------- #


class TestSparseSettings:
    def test_defaults(self, make_settings):
        settings = make_settings()
        assert settings.SPARSE_PROVIDER == "neural_sparse"
        assert settings.SPARSE_MODEL_NAME == DEFAULT_SPARSE_MODEL_NAME
        assert settings.SPARSE_MODEL_NAME == (
            "opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1"
        )
        assert settings.SPARSE_BATCH_SIZE == 8
        assert settings.SPARSE_MAX_TOKENS == 512
        assert settings.SPARSE_TOP_TERMS == 256

    def test_splade_is_not_default(self, make_settings):
        """Решение B5: NC-модель не может быть дефолтом."""
        settings = make_settings()
        assert settings.SPARSE_PROVIDER != "splade"
        assert settings.SPARSE_MODEL_NAME != "naver/splade-v3"

    @pytest.mark.parametrize("provider", list(SPARSE_PROVIDER_CHOICES))
    def test_allowed_providers(self, make_settings, provider):
        assert make_settings(SPARSE_PROVIDER=provider).SPARSE_PROVIDER == provider

    @pytest.mark.parametrize("provider", ["", "bge_m3", "SPLADE", "neural-sparse"])
    def test_invalid_provider_rejected(self, make_settings, provider):
        with pytest.raises(ValidationError):
            make_settings(SPARSE_PROVIDER=provider)

    @pytest.mark.parametrize("value", [1, 4, 8, SPARSE_BATCH_SIZE_MAX])
    def test_batch_size_within_limit_accepted(self, make_settings, value):
        assert make_settings(SPARSE_BATCH_SIZE=value).SPARSE_BATCH_SIZE == value

    @pytest.mark.parametrize("value", [SPARSE_BATCH_SIZE_MAX + 1, 64, 0, -1])
    def test_batch_size_above_limit_rejected(self, make_settings, value):
        with pytest.raises(ValidationError):
            make_settings(SPARSE_BATCH_SIZE=value)

    def test_env_override_is_applied(self, monkeypatch, make_settings):
        make_settings()
        monkeypatch.setenv("SPARSE_PROVIDER", "lexical")
        monkeypatch.setenv("SPARSE_BATCH_SIZE", "4")
        settings = Settings(_env_file=None)
        assert settings.SPARSE_PROVIDER == "lexical"
        assert settings.SPARSE_BATCH_SIZE == 4
