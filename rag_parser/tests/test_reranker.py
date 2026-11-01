"""Offline-тесты реранкера: stub, фабрика, Qwen3 без весов и усечение.

Покрываем требования I2-T3:

* REQ-6 — длина/порядок скоров, строгая монотонность на stub;
* REQ-9 — выбор по ``RERANKER_PROVIDER``, неизвестное значение →
  ``ConfigurationError``;
* REQ-10 — детерминированный stub без авто-fallback;
* REQ-24 — импорт фабрики не тянет ``torch``/``transformers``;
* REQ-25 — ленивая загрузка: ``info().loaded is False`` до первого
  ``rerank``, пустой список пассажей модель не грузит.

Отдельно проверяется критичный инвариант research-01 §4.5: при усечении
пары суффикс ``assistant\\n<think>\\n\\n</think>\\n\\n`` остаётся в конце
(обрезается левая часть), иначе ``logits[-1]`` — не позиция ответа.

Сеть и веса не используются: Qwen3-тесты подменяют загрузку либо не
доходят до неё.
"""

from __future__ import annotations

import math
import subprocess
import sys
import types
from pathlib import Path

import pytest

from rag_parser.core.config import Settings, settings
from rag_parser.core.errors import ConfigurationError, ModelUnavailableError
from rag_parser.infrastructure.rerank.qwen3.factory import (
    build_reranker,
    reset_reranker_cache,
)
from rag_parser.infrastructure.rerank.qwen3.provider import (
    ANSWER_SUFFIX,
    Qwen3Reranker,
    build_explicit_prompt,
    build_messages,
    prepare_input_rows,
    resolve_answer_token_ids,
    split_prompt,
    truncate_keeping_suffix,
)
from rag_parser.infrastructure.rerank.qwen3.stub import StubReranker

REPO_ROOT = Path(__file__).resolve().parents[2]


# --------------------------------------------------------------------------- #
# Fixtures / helpers
# --------------------------------------------------------------------------- #


@pytest.fixture(autouse=True)
def _fresh_factory_cache():
    """Кэш фабрики — процессный; изолируем каждый тест."""
    reset_reranker_cache()
    yield
    reset_reranker_cache()


class _FakeTokenizer:
    """Минимальный токенизатор: 1 символ → 1 id, без весов и сети."""

    pad_token_id = 151643
    unk_token_id = 151643

    def __init__(self) -> None:
        self._ids: dict[str, int] = {}
        self._next = 100
        self.chat_template_calls = 0

    def _encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for char in text:
            if char not in self._ids:
                self._ids[char] = self._next
                self._next += 1
            ids.append(self._ids[char])
        return ids

    def __call__(self, text: str, add_special_tokens: bool = False):
        return {"input_ids": self._encode(text)}

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        self.chat_template_calls += 1
        instruction = next(
            message["content"] for message in messages if message["role"] == "system"
        )
        query = next(
            message["content"] for message in messages if message["role"] == "query"
        )
        document = next(
            message["content"] for message in messages if message["role"] == "document"
        )
        return build_explicit_prompt(query, document, instruction)

    def convert_tokens_to_ids(self, token: str) -> int:
        return {"no": 2152, "yes": 9693}.get(token, self.unk_token_id)


class _BrokenTemplateTokenizer(_FakeTokenizer):
    """Шаблон отрендерил мусор: должен сработать fallback на путь A."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        self.chat_template_calls += 1
        return "garbage prompt without any markers"


# --------------------------------------------------------------------------- #
# Stub
# --------------------------------------------------------------------------- #


def test_stub_scores_have_input_length_and_order() -> None:
    reranker = StubReranker(Settings())
    passages = ["совсем не по теме", "немного про климат", "климат и погода"]

    scores = reranker.rerank("климат погода", passages)

    assert len(scores) == len(passages)
    assert all(isinstance(score, float) for score in scores)
    assert all(0.0 <= score <= 1.0 for score in scores)
    # Порядок соответствует входу: более похожий пассаж — не ниже.
    assert scores == sorted(scores)


def test_stub_scores_are_strictly_monotone_by_relevance() -> None:
    reranker = StubReranker(Settings())
    query = "нейронные сети обучение"
    passages = [
        "погода в москве сегодня",
        "нейронные сети",
        "нейронные сети обучение методы",
    ]

    scores = reranker.rerank(query, passages)

    assert scores[0] < scores[1] < scores[2]
    assert scores[2] == pytest.approx(1.0)


def test_stub_is_deterministic_across_instances() -> None:
    first = StubReranker(Settings())
    second = StubReranker(Settings())
    passages = ["первый пассаж", "второй пассаж"]

    assert first.rerank("пассаж", passages) == second.rerank("пассаж", passages)


def test_stub_empty_passages_and_empty_query() -> None:
    reranker = StubReranker(Settings())

    assert reranker.rerank("запрос", []) == []
    assert reranker.rerank("", ["пассаж", "другой"]) == [0.0, 0.0]


def test_stub_info_reports_loaded_cpu() -> None:
    reranker = StubReranker(Settings(RERANKER_MAX_TOKENS=512))
    info = reranker.info()

    assert info.role == "rerank"
    assert info.provider == "stub"
    assert info.model_name == "stub"
    assert info.dimension is None
    assert info.device == "cpu"
    assert info.dtype == "float32"
    assert info.max_tokens == 512
    assert info.loaded is True


# --------------------------------------------------------------------------- #
# Фабрика
# --------------------------------------------------------------------------- #


def test_factory_builds_stub_from_env(monkeypatch) -> None:
    monkeypatch.setattr(settings, "RERANKER_PROVIDER", "stub")

    assert isinstance(build_reranker(), StubReranker)


def test_factory_builds_qwen3_from_env(monkeypatch) -> None:
    monkeypatch.setattr(settings, "RERANKER_PROVIDER", "qwen3")

    assert isinstance(build_reranker(), Qwen3Reranker)


def test_factory_rejects_unknown_provider(monkeypatch) -> None:
    monkeypatch.setattr(settings, "RERANKER_PROVIDER", "nope")

    with pytest.raises(ConfigurationError) as excinfo:
        build_reranker()

    assert "nope" in str(excinfo.value)
    assert "stub" in str(excinfo.value)
    assert "qwen3" in str(excinfo.value)
    assert isinstance(excinfo.value, RuntimeError)


def test_factory_caches_instance_until_reset(monkeypatch) -> None:
    monkeypatch.setattr(settings, "RERANKER_PROVIDER", "stub")

    first = build_reranker()
    second = build_reranker()
    assert first is second

    reset_reranker_cache()
    third = build_reranker()
    assert third is not first
    assert isinstance(third, StubReranker)


def test_qwen3_construction_is_lazy(monkeypatch) -> None:
    """Создание qwen3-реранкера не импортирует torch и не грузит модель."""
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "transformers", None)
    monkeypatch.setattr(settings, "RERANKER_PROVIDER", "qwen3")

    reranker = build_reranker()
    info = reranker.info()

    assert isinstance(reranker, Qwen3Reranker)
    assert info.provider == "qwen3"
    assert info.role == "rerank"
    assert info.model_name == settings.RERANKER_MODEL_NAME
    assert info.dimension is None
    assert info.max_tokens == settings.RERANKER_MAX_TOKENS
    assert info.loaded is False


def test_qwen3_empty_passages_do_not_load_model(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)
    reranker = Qwen3Reranker(Settings())

    # Без torch вызов _load() упал бы: пустой вход обязан вернуться раньше.
    assert reranker.rerank("запрос", []) == []
    assert reranker.info().loaded is False


def test_missing_heavy_dependency_becomes_model_unavailable(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)
    reranker = Qwen3Reranker(Settings())

    with pytest.raises(ModelUnavailableError) as excinfo:
        reranker.rerank("запрос", ["пассаж"])

    assert excinfo.value.role == "rerank"
    assert excinfo.value.model_name == settings.RERANKER_MODEL_NAME
    assert settings.RERANKER_MODEL_NAME in str(excinfo.value)


# --------------------------------------------------------------------------- #
# M-01: revision-пин HF-загрузки
# --------------------------------------------------------------------------- #


def _install_fake_hub(monkeypatch, captured: dict, commit_hash=None) -> None:
    """Подменяет ``torch``/``transformers``: запоминает kwargs загрузки."""

    class _Config:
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


def test_reranker_info_revision_from_env_without_weights() -> None:
    reranker = Qwen3Reranker(
        Settings(_env_file=None, RERANKER_REVISION="sha-rerank")
    )

    info = reranker.info()

    assert info.revision == "sha-rerank"
    assert info.loaded is False


def test_reranker_load_passes_revision_to_hub(monkeypatch) -> None:
    captured: dict = {}
    _install_fake_hub(monkeypatch, captured)
    reranker = Qwen3Reranker(
        Settings(_env_file=None, RERANKER_REVISION="sha-rerank")
    )

    reranker._load()

    assert captured["tokenizer"]["revision"] == "sha-rerank"
    assert captured["model"]["revision"] == "sha-rerank"
    assert reranker.info().revision == "sha-rerank"


def test_reranker_commit_hash_reported_when_env_is_empty(monkeypatch) -> None:
    captured: dict = {}
    _install_fake_hub(monkeypatch, captured, commit_hash="commit-rr")
    reranker = Qwen3Reranker(Settings(_env_file=None, RERANKER_REVISION=""))

    reranker._load()

    assert captured["model"]["revision"] is None
    assert reranker.info().revision == "commit-rr"


def test_score_batch_uses_softmax_over_no_and_yes() -> None:
    """Скор = P(yes) из пары логитов последней позиции; порядок сохранён."""
    torch = pytest.importorskip("torch")

    class _FakeConfig:
        use_cache = True

    class _FakeModel:
        device = torch.device("cpu")
        config = _FakeConfig()

        def __call__(self, input_ids, attention_mask):  # noqa: ANN001, ANN201
            logits = torch.zeros((input_ids.shape[0], input_ids.shape[1], 10000))
            logits[0, -1, 2152] = 5.0  # no сильнее → низкий скор
            logits[0, -1, 9693] = 1.0
            logits[1, -1, 2152] = 1.0  # yes сильнее → высокий скор
            logits[1, -1, 9693] = 5.0
            return types.SimpleNamespace(logits=logits)

    reranker = Qwen3Reranker(Settings(RERANKER_MAX_TOKENS=256))
    reranker._tokenizer = _FakeTokenizer()
    reranker._model = _FakeModel()
    reranker._no_id = 2152
    reranker._yes_id = 9693
    reranker._device = "cpu"
    reranker._dtype = "float32"

    scores = reranker.rerank("запрос", ["первый", "второй"])

    assert len(scores) == 2
    assert scores[0] == pytest.approx(1.0 / (1.0 + math.exp(4.0)), rel=1e-5)
    assert scores[0] < 0.5 < scores[1]
    assert reranker.info().loaded is True


def test_factory_import_does_not_pull_heavy_dependencies() -> None:
    checker = (
        "import sys\n"
        "import rag_parser.infrastructure.rerank.qwen3.factory as factory\n"
        "heavy = [m for m in ('torch', 'transformers') if m in sys.modules]\n"
        "assert not heavy, heavy\n"
        "assert factory.build_reranker is not None\n"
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
# Промпт: сообщения, суффикс, усечение
# --------------------------------------------------------------------------- #


def test_messages_use_query_and_document_roles() -> None:
    messages = build_messages("вопрос", "документ", "инструкция")

    assert [message["role"] for message in messages] == [
        "system",
        "query",
        "document",
    ]
    assert messages[1]["content"] == "вопрос"
    assert messages[2]["content"] == "документ"


def test_explicit_prompt_ends_with_answer_suffix() -> None:
    prompt = build_explicit_prompt("вопрос", "документ")

    assert prompt.endswith(ANSWER_SUFFIX)
    assert "<Instruct>:" in prompt
    assert "<Query>:" in prompt
    assert "<Document>:" in prompt


def test_split_prompt_separates_answer_suffix() -> None:
    prompt = build_explicit_prompt("вопрос", "документ") + "\n"

    head, suffix = split_prompt(prompt)

    assert suffix == ANSWER_SUFFIX
    assert "<Document>: документ" in head
    assert not head.endswith(ANSWER_SUFFIX)


def test_split_prompt_rejects_missing_suffix() -> None:
    with pytest.raises(ModelUnavailableError) as excinfo:
        split_prompt("<|im_start|>system\nбез суффикса")

    assert excinfo.value.role == "rerank"


def test_truncation_keeps_suffix_and_cuts_the_left_side() -> None:
    suffix = [901, 902, 903, 904]
    input_ids = list(range(12)) + suffix

    truncated = truncate_keeping_suffix(input_ids, suffix, max_tokens=8)

    assert len(truncated) == 8
    assert truncated[-len(suffix) :] == suffix
    # Обрезана именно левая часть: первые id последовательности исчезли.
    assert truncated[:4] == [8, 9, 10, 11]
    assert 0 not in truncated


def test_truncation_is_noop_when_sequence_fits() -> None:
    suffix = [7, 8]
    input_ids = [1, 2, 3, 7, 8]

    assert truncate_keeping_suffix(input_ids, suffix, max_tokens=5) == input_ids


def test_truncation_rejects_non_positive_budget() -> None:
    with pytest.raises(ModelUnavailableError):
        truncate_keeping_suffix([1, 2], [1, 2], max_tokens=0)


def test_prepare_input_rows_keeps_suffix_for_long_passage() -> None:
    tokenizer = _FakeTokenizer()
    suffix_ids = tokenizer(ANSWER_SUFFIX)["input_ids"]
    long_passage = "очень длинный документ " * 100

    rows = prepare_input_rows(tokenizer, "запрос", [long_passage], max_tokens=60)

    assert len(rows) == 1
    row = rows[0]
    assert len(row) <= 60
    assert row[-len(suffix_ids) :] == suffix_ids
    # Промпт действительно усечён: контент не влез целиком.
    assert len(long_passage) > 60


def test_prepare_input_rows_preserves_input_order() -> None:
    tokenizer = _FakeTokenizer()
    rows = prepare_input_rows(
        tokenizer, "запрос", ["а", "бб", "ввв"], max_tokens=512
    )

    assert len(rows) == 3
    # Порядок строк = порядок пассажей: длины строго возрастают.
    assert len(rows[0]) < len(rows[1]) < len(rows[2])


def test_prepare_input_rows_falls_back_on_broken_chat_template() -> None:
    tokenizer = _BrokenTemplateTokenizer()
    suffix_ids = tokenizer(ANSWER_SUFFIX)["input_ids"]

    rows = prepare_input_rows(tokenizer, "вопрос", ["документ"], max_tokens=256)

    assert tokenizer.chat_template_calls == 1
    assert rows[0][-len(suffix_ids) :] == suffix_ids


def test_resolve_answer_token_ids_uses_tokenizer() -> None:
    assert resolve_answer_token_ids(_FakeTokenizer()) == (2152, 9693)


def test_resolve_answer_token_ids_rejects_unknown_tokens() -> None:
    class _NoTokens(_FakeTokenizer):
        def convert_tokens_to_ids(self, token: str) -> int:
            return self.unk_token_id

    with pytest.raises(ModelUnavailableError):
        resolve_answer_token_ids(_NoTokens())


def test_resolve_answer_token_ids_rejects_identical_ids() -> None:
    class _SameIds(_FakeTokenizer):
        def convert_tokens_to_ids(self, token: str) -> int:
            return 42

    with pytest.raises(ModelUnavailableError):
        resolve_answer_token_ids(_SameIds())
