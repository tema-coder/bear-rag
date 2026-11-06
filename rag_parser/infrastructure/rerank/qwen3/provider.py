"""Реранкер ``Qwen/Qwen3-Reranker-0.6B`` на ``transformers``.

Реализация следует research-01 (§4) и контракту ``Reranker``
(``core/ports.py``):

* ``AutoTokenizer`` + ``AutoModelForCausalLM``, без ``trust_remote_code``;
* промпт собирается ``tokenizer.apply_chat_template`` с ролями
  ``system`` (инструкция) / ``query`` / ``document``; если активный шаблон
  отрендерил неожиданную структуру (research-01 §4.2, «ловушка 1»), промпт
  собирается по официальному пути A (``prefix``/``suffix`` строками) —
  молчаливый слом исключён валидацией маркеров;
* ``padding_side="left"`` и ручной left-padding батча: последняя колонка
  всегда реальный токен, а не ``pad_token``;
* score = ``softmax(logits[answer_position][[no_id, yes_id]])[1]``; id
  ``no``/``yes`` берутся **из токенизатора** (research-01: 2152/9693 —
  только контрольное значение);
* при усечении пары суффикс
  ``<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n`` сохраняется
  всегда: обрезается префикс/контент, но не хвост (research-01 §4.5).
  Иначе ``logits[-1]`` — не позиция ответа, и скор молча ломается;
* ``rerank(query, passages)`` возвращает ``list[float]`` той же длины и в
  том же порядке; пустой список пассажей не грузит модель;
* ``info()`` отражает фактическое состояние загрузки (REQ-25);
* ошибка загрузки/инференса → :class:`ModelUnavailableError`.

Модуль импортируется без ``torch``/``transformers``: оба импортируются
только внутри :meth:`Qwen3Reranker._load` и :meth:`Qwen3Reranker._score_batch`.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from rag_parser.core.config import Settings, settings as default_settings
from rag_parser.core.errors import ModelUnavailableError
from rag_parser.core.ports import ModelInfo, Reranker
from rag_parser.infrastructure.hf_revision import (
    resolve_hf_revision,
    warn_mutable_ref,
)

logger = logging.getLogger(__name__)

__all__ = [
    "ANSWER_SUFFIX",
    "DEFAULT_INSTRUCTION",
    "Qwen3Reranker",
    "SYSTEM_PROMPT",
    "build_explicit_prompt",
    "build_messages",
    "prepare_input_rows",
    "resolve_answer_token_ids",
    "split_prompt",
    "truncate_keeping_suffix",
]

_ROLE = "rerank"
_PROVIDER = "qwen3"

# research-01 §4.2: системная инструкция карточки модели (путь A).
SYSTEM_PROMPT = (
    "Judge whether the Document meets the requirements based on the Query "
    'and the Instruct provided. Note that the answer can only be "yes" or "no".'
)
DEFAULT_INSTRUCTION = (
    "Given a web search query, retrieve relevant passages that answer the query"
)

# research-01 §4.2/§4.5: этот хвост обязан остаться в конце промпта.
# ``logits[-1]`` — позиция ответа только при выполненном условии.
ANSWER_SUFFIX = "<|im_start|>assistant\n<think>\n\n</think>\n\n"

# Официальный путь A (карточка модели, research-01 §4.2). Используется как
# проверенный fallback, если ``chat_template`` отрендерил другую структуру.
_EXPLICIT_PREFIX = f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n"
_EXPLICIT_SUFFIX = "<|im_end|>\n" + ANSWER_SUFFIX

_PROMPT_MARKERS = ("<Instruct>:", "<Query>:", "<Document>:")

# Значения из ``1_LogitScore/config.json`` — только для диагностики, не
# для сравнения: реальные id всегда берутся из токенизатора.
_REFERENCE_TOKEN_IDS = {"no": 2152, "yes": 9693}

# Один forward на 8 пар: 50 пар × 2048 токенов — основной источник пика
# памяти на CPU (research-01 §5.2). Конфиг не меняем (границы I2-T3).
_INFERENCE_BATCH_SIZE = 8


def _is_local_model_dir(model_name: str) -> bool:
    """``True``, если ``RERANKER_MODEL_NAME`` — существующий каталог (A-6)."""
    try:
        return Path(model_name).expanduser().is_dir()
    except OSError:  # pragma: no cover - защита от битого пути
        return False


# --------------------------------------------------------------------------- #
# Чистые вспомогательные функции (тестируются без весов)
# --------------------------------------------------------------------------- #


def build_messages(
    query: str, document: str, instruction: str = DEFAULT_INSTRUCTION
) -> List[Dict[str, str]]:
    """Сообщения для ``apply_chat_template`` (роли ``query``/``document``).

    В шаблоне ``chat_template.jinja`` роль ``system`` содержит инструкцию,
    а ``<Query>:``/``<Document>:`` дорисовывает сам шаблон — поэтому тексты
    передаются «сырыми», без ручных маркеров.
    """
    return [
        {"role": "system", "content": instruction},
        {"role": "query", "content": query},
        {"role": "document", "content": document},
    ]


def build_explicit_prompt(
    query: str, document: str, instruction: str = DEFAULT_INSTRUCTION
) -> str:
    """Промпт по официальному пути A (без ``chat_template``).

    Возвращает ``prefix + content + suffix``; заканчивается ровно
    :data:`ANSWER_SUFFIX` (research-01 §4.2).
    """
    content = f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {document}"
    return _EXPLICIT_PREFIX + content + _EXPLICIT_SUFFIX


def _validate_head(head: str) -> None:
    missing = [marker for marker in _PROMPT_MARKERS if marker not in head]
    if missing:
        raise ModelUnavailableError(
            "reranker chat template rendered an unexpected prompt: missing "
            f"{missing}; refusing to score on a silently broken prompt",
            role=_ROLE,
        )


def split_prompt(prompt: str) -> Tuple[str, str]:
    """Делит промпт на ``(head, suffix)``, гарантируя хвост ответа.

    ``head`` — всё до ``ANSWER_SUFFIX``, ``suffix`` — сам суффикс. Хвостовые
    переводы строк после суффикса отбрасываются: иначе последний токен
    промпта — не позиция ответа.
    """
    index = prompt.rfind(ANSWER_SUFFIX)
    if index < 0:
        raise ModelUnavailableError(
            "reranker prompt does not end with the answer suffix "
            f"{ANSWER_SUFFIX!r}; logits[-1] is not an answer position",
            role=_ROLE,
        )
    trailing = prompt[index + len(ANSWER_SUFFIX) :]
    if trailing.strip():
        raise ModelUnavailableError(
            "reranker prompt has non-whitespace content after the answer "
            f"suffix: {trailing!r}",
            role=_ROLE,
        )
    head = prompt[:index]
    _validate_head(head)
    return head, ANSWER_SUFFIX


def _render_prompt(
    tokenizer: Any,
    query: str,
    document: str,
    instruction: str = DEFAULT_INSTRUCTION,
) -> Tuple[str, str]:
    """Рендер промпта через ``chat_template`` с fallback на путь A."""
    messages = build_messages(query, document, instruction)
    try:
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    except Exception as exc:  # noqa: BLE001 - шаблон может не знать ролей
        logger.warning(
            "reranker chat_template failed (%s); using explicit prompt", exc
        )
        prompt = None
    if isinstance(prompt, str):
        try:
            return split_prompt(prompt)
        except ModelUnavailableError as exc:
            logger.warning(
                "reranker chat_template rendered unexpected structure (%s); "
                "using explicit prompt",
                exc,
            )
    return split_prompt(build_explicit_prompt(query, document, instruction))


def _tokenize(tokenizer: Any, text: str) -> List[int]:
    """``ids`` из токенизатора; v5 возвращает ``BatchEncoding``, а не список."""
    encoded = tokenizer(text, add_special_tokens=False)
    ids = encoded["input_ids"]
    return [int(token_id) for token_id in ids]


def truncate_keeping_suffix(
    input_ids: Sequence[int],
    suffix_ids: Sequence[int],
    max_tokens: int,
) -> List[int]:
    """Усекает последовательность слева, сохраняя хвост ``suffix_ids``.

    Обрезается **левая часть** (префикс/контент), суффикс
    ``assistant\\n<think>\\n\\n</think>\\n\\n`` остаётся в конце: иначе
    ``logits[-1]`` перестаёт быть позицией ответа (research-01 §4.5).
    """
    if max_tokens <= 0:
        raise ModelUnavailableError(
            f"RERANKER_MAX_TOKENS must be > 0, got {max_tokens}",
            role=_ROLE,
        )
    ids = [int(token_id) for token_id in input_ids]
    suffix = [int(token_id) for token_id in suffix_ids]
    if not suffix:
        return ids[-max_tokens:]
    if len(ids) >= len(suffix) and ids[-len(suffix) :] == suffix:
        head = ids[: -len(suffix)]
    else:
        head = ids
    keep = max_tokens - len(suffix)
    if keep <= 0:
        # Суффикс длиннее бюджета целиком не помещается; сохраняем максимум
        # его хвоста. При штатном ``RERANKER_MAX_TOKENS=2048`` недостижимо.
        return suffix[-max_tokens:]
    if len(head) > keep:
        head = head[-keep:]
    return head + suffix


def prepare_input_rows(
    tokenizer: Any,
    query: str,
    passages: Sequence[str],
    max_tokens: int,
    instruction: str = DEFAULT_INSTRUCTION,
) -> List[List[int]]:
    """Готовит token-id строки пар (query, passage) под бюджет модели.

    Контент усекается справа (бюджет = ``max_tokens - len(suffix_ids)``),
    затем :func:`truncate_keeping_suffix` страхует инвариант «суффикс в
    конце». Порядок строк = порядок ``passages``.
    """
    suffix_ids = _tokenize(tokenizer, ANSWER_SUFFIX)
    if not suffix_ids:
        raise ModelUnavailableError(
            "reranker tokenizer produced empty ids for the answer suffix",
            role=_ROLE,
        )
    budget = max_tokens - len(suffix_ids)
    if budget <= 0:
        raise ModelUnavailableError(
            f"RERANKER_MAX_TOKENS={max_tokens} is too small for the answer "
            f"suffix ({len(suffix_ids)} tokens)",
            role=_ROLE,
        )
    rows: List[List[int]] = []
    for document in passages:
        head, _suffix = _render_prompt(tokenizer, query, document, instruction)
        head_ids = _tokenize(tokenizer, head)
        if len(head_ids) > budget:
            head_ids = head_ids[:budget]
        rows.append(
            truncate_keeping_suffix(head_ids + suffix_ids, suffix_ids, max_tokens)
        )
    return rows


def resolve_answer_token_ids(tokenizer: Any) -> Tuple[int, int]:
    """Возвращает ``(no_id, yes_id)`` из токенизатора, а не из хардкода."""
    unk_id = getattr(tokenizer, "unk_token_id", None)
    resolved: Dict[str, int] = {}
    for token in ("no", "yes"):
        token_id = tokenizer.convert_tokens_to_ids(token)
        if (
            not isinstance(token_id, int)
            or isinstance(token_id, bool)
            or token_id < 0
            or token_id == unk_id
        ):
            raise ModelUnavailableError(
                f"reranker tokenizer has no dedicated token {token!r} "
                f"(got {token_id!r})",
                role=_ROLE,
            )
        resolved[token] = token_id
    if resolved["no"] == resolved["yes"]:
        raise ModelUnavailableError(
            "reranker tokenizer maps 'no' and 'yes' to the same id "
            f"{resolved['no']}; cannot compute the answer score",
            role=_ROLE,
        )
    for token, token_id in resolved.items():
        reference = _REFERENCE_TOKEN_IDS[token]
        if token_id != reference:
            logger.warning(
                "reranker tokenizer id for %r is %d, reference checkpoint "
                "value is %d",
                token,
                token_id,
                reference,
            )
    return resolved["no"], resolved["yes"]


# --------------------------------------------------------------------------- #
# Провайдер
# --------------------------------------------------------------------------- #


class Qwen3Reranker(Reranker):
    """Реранкер Qwen3 с ленивой потокобезопасной загрузкой."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self._settings = settings if settings is not None else default_settings
        self._lock = threading.Lock()
        self._tokenizer: Any = None
        self._model: Any = None
        self._device: Optional[str] = None
        self._dtype: Optional[str] = None
        self._no_id: Optional[int] = None
        self._yes_id: Optional[int] = None
        # A-6: локальный каталог с весами — никакой HF-сети и пина revision.
        self._local_model_path = _is_local_model_dir(self.model_name)
        # M-01: ENV-revision виден в info() ещё до загрузки весов.
        # I2-T7b: при HF_REQUIRE_PINNED_REVISION=1 пустой ENV — отказ старта
        # здесь, до любого обращения к HF Hub (единая точка проверки).
        if self._local_model_path:
            self._env_revision = None
        else:
            self._env_revision = resolve_hf_revision(
                self._settings,
                self._settings.RERANKER_REVISION,
                "RERANKER_REVISION",
                role=_ROLE,
                model_name=self.model_name,
            )
        self._revision: Optional[str] = self._env_revision

    @property
    def model_name(self) -> str:
        return str(self._settings.RERANKER_MODEL_NAME)

    # ------------------------------------------------------------------ #
    # Контракт Reranker
    # ------------------------------------------------------------------ #

    def rerank(self, query: str, passages: Sequence[str]) -> List[float]:
        """Score каждого пассажа; длина и порядок совпадают с ``passages``."""
        items = list(passages)
        if not items:
            # REQ-25: пустой вход не должен грузить веса.
            return []
        self._load()
        scores: List[float] = []
        for start in range(0, len(items), _INFERENCE_BATCH_SIZE):
            batch = items[start : start + _INFERENCE_BATCH_SIZE]
            batch_number = start // _INFERENCE_BATCH_SIZE + 1
            try:
                scores.extend(self._score_batch(query, batch))
            except ModelUnavailableError:
                raise
            except Exception as exc:
                raise ModelUnavailableError(
                    f"rerank batch {batch_number} ({len(batch)} pairs) failed "
                    f"for model {self.model_name}: {exc}",
                    role=_ROLE,
                    model_name=self.model_name,
                ) from exc
        return scores

    def info(self) -> ModelInfo:
        """``loaded`` отражает фактическое состояние (REQ-25)."""
        return ModelInfo(
            role=_ROLE,
            provider=_PROVIDER,
            model_name=self.model_name,
            revision=self._revision,
            dimension=None,
            device=self._device or "auto",
            dtype=self._dtype or "auto",
            max_tokens=int(self._settings.RERANKER_MAX_TOKENS),
            loaded=self._model is not None,
        )

    # ------------------------------------------------------------------ #
    # Загрузка и инференс
    # ------------------------------------------------------------------ #

    def _load(self) -> None:
        """Ленивая потокобезопасная загрузка токенайзера и модели."""
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            model_name = self.model_name
            try:
                import torch
            except ImportError as exc:  # pragma: no cover - зависит от окружения
                raise ModelUnavailableError(
                    f"torch is required to load reranker {model_name}; "
                    "install requirements-embeddings.txt",
                    role=_ROLE,
                    model_name=model_name,
                ) from exc
            try:
                from transformers import AutoModelForCausalLM, AutoTokenizer
            except ImportError as exc:  # pragma: no cover - зависит от окружения
                raise ModelUnavailableError(
                    f"transformers is required to load reranker {model_name}; "
                    "install requirements-embeddings.txt",
                    role=_ROLE,
                    model_name=model_name,
                ) from exc

            device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype_name = "float16" if device == "cuda" else "float32"
            torch_dtype = getattr(torch, dtype_name)
            token = self._settings.HF_TOKEN.get_secret_value() or None
            # M-01 / bandit B615: revision обязателен (None = ветка по умолчанию).
            # Значение проверено в конструкторе (I2-T7b); здесь только warning.
            revision = self._env_revision
            # M-01 / bandit B615: revision обязателен (None = ветка по умолчанию).
            # Значение проверено в конструкторе (I2-T7b); здесь только warning.
            try:
                if self._local_model_path:
                    # A-6: локальный каталог — сеть не нужна, revision не
                    # передаётся (веса уже зафиксированы на диске).
                    tokenizer = AutoTokenizer.from_pretrained(  # nosec B615
                        model_name,
                        padding_side="left",
                        token=token,
                        local_files_only=True,
                    )
                    model = AutoModelForCausalLM.from_pretrained(  # nosec B615
                        model_name,
                        dtype=torch_dtype,
                        attn_implementation="sdpa",
                        token=token,
                        local_files_only=True,
                    )
                else:
                    if revision is None:
                        warn_mutable_ref("RERANKER_REVISION", model_name=model_name)
                    tokenizer = AutoTokenizer.from_pretrained(
                        model_name,
                        padding_side="left",
                        token=token,
                        revision=revision,
                    )
                    model = AutoModelForCausalLM.from_pretrained(
                        model_name,
                        dtype=torch_dtype,
                        attn_implementation="sdpa",
                        token=token,
                        revision=revision,
                    )
                model = model.eval().to(device)
            except Exception as exc:
                raise ModelUnavailableError(
                    f"failed to load reranker {model_name} on {device}: {exc}",
                    role=_ROLE,
                    model_name=model_name,
                ) from exc

            no_id, yes_id = resolve_answer_token_ids(tokenizer)
            model_config = getattr(model, "config", None)
            if model_config is not None:
                # Модель не генерирует: KV-cache только ест память.
                model_config.use_cache = False

            commit_hash = getattr(model_config, "_commit_hash", None)
            self._tokenizer = tokenizer
            self._device = device
            self._dtype = dtype_name
            self._no_id = no_id
            self._yes_id = yes_id
            # M-01: явный ENV-revision приоритетнее; иначе — commit hash.
            self._revision = revision or (str(commit_hash) if commit_hash else None)
            # Присваиваем последним: именно это поле сигнализирует loaded=True.
            self._model = model
            logger.info(
                "reranker loaded: %s@%s on %s (%s), no_id=%d, yes_id=%d",
                model_name,
                self._revision or "default",
                device,
                dtype_name,
                no_id,
                yes_id,
            )

    def _score_batch(self, query: str, passages: Sequence[str]) -> List[float]:
        """Один forward-проход по батчу пар; возвращает P(yes) для каждой."""
        import torch

        tokenizer = self._tokenizer
        model = self._model
        if tokenizer is None or model is None or self._no_id is None or self._yes_id is None:
            raise ModelUnavailableError(
                f"reranker {self.model_name} is not loaded",
                role=_ROLE,
                model_name=self.model_name,
            )
        max_tokens = int(self._settings.RERANKER_MAX_TOKENS)
        rows = prepare_input_rows(tokenizer, query, passages, max_tokens)

        max_length = max(len(row) for row in rows)
        pad_token_id = getattr(tokenizer, "pad_token_id", None)
        if pad_token_id is None:
            pad_token_id = 0
        input_ids = torch.full(
            (len(rows), max_length), int(pad_token_id), dtype=torch.long
        )
        attention_mask = torch.zeros((len(rows), max_length), dtype=torch.long)
        for index, row in enumerate(rows):
            offset = max_length - len(row)
            # Ручной left-padding: последняя колонка всегда реальный токен,
            # поэтому ``logits[:, -1]`` — позиция ответа (research-01 §4.4).
            input_ids[index, offset:] = torch.tensor(row, dtype=torch.long)
            attention_mask[index, offset:] = 1
        input_ids = input_ids.to(model.device)
        attention_mask = attention_mask.to(model.device)

        with torch.inference_mode():
            output = model(input_ids=input_ids, attention_mask=attention_mask)
        last = output.logits[:, -1, :]
        pair = torch.stack(
            [last[:, self._no_id], last[:, self._yes_id]], dim=1
        ).float()
        return torch.softmax(pair, dim=1)[:, 1].cpu().tolist()
