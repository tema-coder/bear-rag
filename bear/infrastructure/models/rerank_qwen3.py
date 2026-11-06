"""Qwen3-Reranker адаптер (REQ-M6).

Порт официального рецепта: промпт ``Instruct/Query/Document`` + хвост
``assistant``; score = ``softmax(logits[answer])[yes]``. Длина ответа равна
длине пассажей, порядок сохраняется. Сеть запрещена
(``local_files_only=True``); ``torch``/``transformers`` ленивые.
"""

from __future__ import annotations

import asyncio
import gc
import sys
import threading
from collections.abc import Sequence
from typing import Any

from bear.domain.entities import ModelDescriptor
from bear.domain.errors import ConfigurationError, ModelUnavailableError
from bear.domain.ports import Reranker

from .config import DEFAULT_RERANK_INSTRUCTION, ModelRuntimeSettings
from .manifest import ModelEntry, descriptor_from_entry, entry_available

__all__ = [
    "ANSWER_SUFFIX",
    "SYSTEM_PROMPT",
    "Qwen3Reranker",
    "build_explicit_prompt",
    "truncate_keeping_suffix",
]

SYSTEM_PROMPT = (
    "Judge whether the Document meets the requirements based on the Query "
    'and the Instruct provided. Note that the answer can only be "yes" or "no".'
)
ANSWER_SUFFIX = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
_EXPLICIT_PREFIX = f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n"
_EXPLICIT_SUFFIX = "<|im_end|>\n" + ANSWER_SUFFIX


def build_explicit_prompt(
    query: str,
    document: str,
    instruction: str = DEFAULT_RERANK_INSTRUCTION,
) -> str:
    """Официальный путь A: ``prefix + content + suffix`` (research-01 §4.2)."""
    content = f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {document}"
    return _EXPLICIT_PREFIX + content + _EXPLICIT_SUFFIX


def truncate_keeping_suffix(
    input_ids: Sequence[int],
    suffix_ids: Sequence[int],
    max_tokens: int,
) -> list[int]:
    """Усекает левую часть, сохраняя хвост ответа (``logits[-1]``)."""
    if max_tokens <= 0:
        raise ModelUnavailableError(
            f"RERANKER_MAX_TOKENS must be > 0, got {max_tokens}", role="rerank"
        )
    suffix = list(suffix_ids)
    if len(suffix) >= max_tokens:
        return suffix[-max_tokens:]
    head = list(input_ids)
    if head[-len(suffix) :] == suffix:
        head = head[: -len(suffix)]
    budget = max_tokens - len(suffix)
    return head[:budget] + suffix


def _load_kwargs(entry: ModelEntry) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "local_files_only": True,
        "trust_remote_code": bool(entry.trust_remote_code),
    }
    if entry.source == "hf":
        kwargs["revision"] = entry.revision
    return kwargs


def _answer_token_id(tokenizer: Any, word: str, *, fallback: int) -> int:
    value = tokenizer.convert_tokens_to_ids(word)
    if value is None or value == getattr(tokenizer, "unk_token_id", None):
        ids = tokenizer.encode(word, add_special_tokens=False)
        if ids:
            return int(ids[-1])
        return fallback
    return int(value)


class Qwen3Reranker(Reranker):
    """Реранкер Qwen3 с ленивой загрузкой и батчевым scoring."""

    def __init__(
        self,
        entry: ModelEntry,
        settings: ModelRuntimeSettings | None = None,
    ) -> None:
        if entry.provider != "qwen3_reranker":
            raise ConfigurationError(f"provider: {entry.provider!r} is not qwen3_reranker")
        self._entry = entry
        self._settings = settings or ModelRuntimeSettings()
        self._lock = threading.RLock()
        self._tokenizer: Any = None
        self._model: Any = None
        self._device: str | None = None
        self._no_id: int | None = None
        self._yes_id: int | None = None
        self._source = str(entry.model_name)

    def _resolve_device(self, torch_module: Any) -> str:
        if self._settings.device != "auto":
            return self._settings.device
        return "cuda" if torch_module.cuda.is_available() else "cpu"

    def _load(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            try:
                import torch
                from transformers import AutoModelForCausalLM, AutoTokenizer
            except ImportError as exc:  # pragma: no cover
                raise ModelUnavailableError(
                    f"torch/transformers are required for reranker {self._entry.id!r}",
                    role="rerank",
                    model_name=self._entry.id,
                ) from exc
            device = self._resolve_device(torch)
            dtype = torch.float16 if (self._entry.dtype == "float16" and device == "cuda") else torch.float32
            kwargs = _load_kwargs(self._entry)
            try:
                tokenizer = AutoTokenizer.from_pretrained(self._source, **kwargs)
                model: Any
                try:
                    model = AutoModelForCausalLM.from_pretrained(
                        self._source, dtype=dtype, **kwargs
                    )
                except TypeError as exc:
                    if "dtype" not in str(exc):
                        raise
                    model = AutoModelForCausalLM.from_pretrained(
                        self._source, torch_dtype=dtype, **kwargs
                    )
                model.to(device)
                model.eval()
            except Exception as exc:
                raise ModelUnavailableError(
                    f"reranker {self._entry.id!r} is unavailable offline: "
                    f"{type(exc).__name__}: {exc}",
                    role="rerank",
                    model_name=self._entry.id,
                ) from exc
            self._tokenizer = tokenizer
            self._model = model
            self._device = device
            self._no_id = _answer_token_id(tokenizer, "no", fallback=2152)
            self._yes_id = _answer_token_id(tokenizer, "yes", fallback=9693)

    def _score_batch(self, query: str, passages: Sequence[str]) -> list[float]:
        self._load()
        import torch

        tokenizer = self._tokenizer
        assert tokenizer is not None and self._device is not None
        pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
        max_tokens = int(self._entry.max_tokens)
        suffix_ids = list(
            tokenizer(ANSWER_SUFFIX, add_special_tokens=False)["input_ids"]
        )
        rows: list[list[int]] = []
        for passage in passages:
            prompt = build_explicit_prompt(
                query, str(passage), self._settings.rerank_instruction
            )
            ids = list(tokenizer(prompt, add_special_tokens=False)["input_ids"])
            rows.append(truncate_keeping_suffix(ids, suffix_ids, max_tokens))
        width = max(len(row) for row in rows)
        input_ids = [
            [pad_id] * (width - len(row)) + row for row in rows
        ]
        attention = [[0] * (width - len(row)) + [1] * len(row) for row in rows]
        batch = {
            "input_ids": torch.tensor(input_ids, dtype=torch.long, device=self._device),
            "attention_mask": torch.tensor(attention, dtype=torch.long, device=self._device),
        }
        with torch.inference_mode():
            logits = self._model(**batch).logits[:, -1, :]
            pair = logits[:, [self._no_id, self._yes_id]]
            probabilities = torch.softmax(pair.float(), dim=-1)[:, 1]
        return probabilities.cpu().tolist()

    async def rerank(self, query: str, passages: Sequence[str]) -> list[float]:
        source = tuple(str(passage) for passage in passages)
        if not source:
            return []

        def run() -> list[float]:
            scores: list[float] = []
            batch_size = int(self._settings.rerank_batch_size)
            for start in range(0, len(source), batch_size):
                scores.extend(self._score_batch(query, source[start : start + batch_size]))
            return scores

        return await asyncio.to_thread(run)

    def info(self) -> ModelDescriptor:
        return descriptor_from_entry(
            self._entry,
            available=entry_available(self._entry),
            loaded=self._model is not None,
        )

    def unload(self) -> None:
        self._model = None
        self._tokenizer = None
        self._device = None
        gc.collect()
        torch = sys.modules.get("torch")
        if torch is not None and getattr(torch, "cuda", None) is not None:
            try:
                torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001, S110
                pass
