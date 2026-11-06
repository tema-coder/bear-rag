"""Sparse-адаптеры ``neural_sparse`` и ``lexical`` (REQ-M5).

``neural_sparse`` портирован из ``rag_parser``: документы — forward
``AutoModelForMaskedLM`` с ``relu(logits) * attention_mask`` и ``max`` по
токенам; запрос — официальный статический ``idf.json`` (без forward).
Загрузка всегда ``local_files_only=True``; ``idf.json`` читается из
локального каталога или локального HF-снапшота, не из сети.

``lexical`` — полностью офлайн-энкодер по нормализованным токенам; веса
``1 + log(tf)``, индексы — стабильный ``crc32`` (детерминированно между
процессами). Это не BPE и не learned sparse: качество ниже, зато нет сети и
дополнительных словарей.
"""

from __future__ import annotations

import asyncio
import gc
import json
import math
import re
import sys
import threading
import zlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from bear.domain.entities import ModelDescriptor, SparseVector
from bear.domain.errors import ConfigurationError, ModelUnavailableError
from bear.domain.ports import SparseEncoder

from .config import ModelRuntimeSettings
from .fingerprint import snapshot_dir, weights_fingerprint
from .manifest import ModelEntry, descriptor_from_entry, entry_available, entry_path

__all__ = ["LexicalSparseEncoder", "OpenSearchSparseEncoder", "finalize_sparse"]

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)
_LEXICAL_VOCAB_SIZE = 1 << 20


def finalize_sparse(scores: dict[int, float], top_terms: int) -> SparseVector:
    """Инварианты REQ-M5: индексы строго возрастают, веса > 0, top-terms."""
    if top_terms <= 0:
        raise ValueError("top_terms must be greater than 0")
    cleaned = {
        int(index): float(value)
        for index, value in scores.items()
        if int(index) >= 0 and float(value) > 0.0 and math.isfinite(float(value))
    }
    if not cleaned:
        return SparseVector(indices=(), values=())
    ranked = sorted(cleaned.items(), key=lambda item: item[1], reverse=True)[:top_terms]
    ranked.sort(key=lambda item: item[0])
    return SparseVector(
        indices=tuple(index for index, _ in ranked),
        values=tuple(value for _, value in ranked),
    )


def _resolve_source(entry: ModelEntry) -> str:
    if entry.source == "hf":
        return str(entry.model_name)
    path = entry_path(entry)
    if path is None:
        raise ModelUnavailableError(
            f"sparse model {entry.id!r} has no local path",
            role="sparse",
            model_name=entry.id,
        )
    return str(path)


def _load_kwargs(entry: ModelEntry) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "local_files_only": True,
        "trust_remote_code": bool(entry.trust_remote_code),
    }
    if entry.source == "hf":
        kwargs["revision"] = entry.revision
    return kwargs


def _from_pretrained(
    model_class: Any,
    source: str,
    torch_dtype: Any,
    kwargs: dict[str, Any],
) -> Any:
    """``from_pretrained`` с совместимостью ``dtype``/``torch_dtype``."""
    try:
        return model_class.from_pretrained(source, dtype=torch_dtype, **kwargs)
    except TypeError as exc:
        if "dtype" not in str(exc):
            raise
        return model_class.from_pretrained(source, torch_dtype=torch_dtype, **kwargs)


class OpenSearchSparseEncoder(SparseEncoder):
    """Learned-sparse OpenSearch: документы — forward, запрос — ``idf.json``."""

    def __init__(
        self,
        entry: ModelEntry,
        settings: ModelRuntimeSettings | None = None,
    ) -> None:
        if entry.provider != "neural_sparse":
            raise ConfigurationError(f"provider: {entry.provider!r} is not neural_sparse")
        self._entry = entry
        self._settings = settings or ModelRuntimeSettings()
        self._lock = threading.RLock()
        self._tokenizer: Any = None
        self._model: Any = None
        self._idf: dict[str, float] | None = None
        self._device: str | None = None
        self._source = _resolve_source(entry)

    # --- загрузка ------------------------------------------------------ #
    def _resolve_device(self, torch_module: Any) -> str:
        if self._settings.device != "auto":
            return self._settings.device
        return "cuda" if torch_module.cuda.is_available() else "cpu"

    def _load_tokenizer(self) -> None:
        if self._tokenizer is not None:
            return
        with self._lock:
            if self._tokenizer is not None:
                return
            try:
                from transformers import AutoTokenizer
            except ImportError as exc:  # pragma: no cover
                raise ModelUnavailableError(
                    f"transformers is required for sparse model {self._entry.id!r}",
                    role="sparse",
                    model_name=self._entry.id,
                ) from exc
            try:
                self._tokenizer = AutoTokenizer.from_pretrained(
                    self._source, **_load_kwargs(self._entry)
                )
            except Exception as exc:
                raise ModelUnavailableError(
                    f"sparse model {self._entry.id!r} is unavailable offline: "
                    f"{type(exc).__name__}: {exc}",
                    role="sparse",
                    model_name=self._entry.id,
                ) from exc

    def _load_model(self) -> None:
        if self._model is not None:
            return
        self._load_tokenizer()
        with self._lock:
            if self._model is not None:
                return
            try:
                import torch
                from transformers import AutoModelForMaskedLM
            except ImportError as exc:  # pragma: no cover
                raise ModelUnavailableError(
                    f"torch/transformers are required for sparse model {self._entry.id!r}",
                    role="sparse",
                    model_name=self._entry.id,
                ) from exc
            device = self._resolve_device(torch)
            if self._settings.verify_weights and self._entry.sha256 != "internal":
                root = (
                    entry_path(self._entry)
                    if self._entry.source == "local_path"
                    else snapshot_dir(self._entry.model_name or "", self._entry.revision)
                )
                if root is not None and root.is_dir():
                    actual = weights_fingerprint(root)
                    if actual != self._entry.sha256:
                        raise ConfigurationError(
                            f"sha256: weights fingerprint mismatch for {self._entry.id!r}"
                        )
            try:
                model = _from_pretrained(
                    AutoModelForMaskedLM,
                    self._source,
                    torch.float32,
                    _load_kwargs(self._entry),
                )
                model.to(device)
                model.eval()
            except Exception as exc:
                raise ModelUnavailableError(
                    f"sparse model {self._entry.id!r} is unavailable offline: "
                    f"{type(exc).__name__}: {exc}",
                    role="sparse",
                    model_name=self._entry.id,
                ) from exc
            self._model = model
            self._device = device

    # --- idf ----------------------------------------------------------- #
    def _load_idf(self) -> dict[str, float]:
        if self._idf is not None:
            return self._idf
        if self._entry.idf is False:
            return {}
        path: Path | None = None
        if self._entry.source == "local_path":
            root = entry_path(self._entry)
            if root is not None:
                path = root / "idf.json"
        else:
            try:
                from huggingface_hub import hf_hub_download

                downloaded = hf_hub_download(
                    repo_id=str(self._entry.model_name),
                    filename="idf.json",
                    revision=self._entry.revision,
                    local_files_only=True,
                )
                path = Path(downloaded)
            except Exception as exc:
                raise ModelUnavailableError(
                    f"idf.json for {self._entry.id!r} is unavailable offline: "
                    f"{type(exc).__name__}: {exc}",
                    role="sparse",
                    model_name=self._entry.id,
                ) from exc
        if path is None or not path.is_file():
            raise ModelUnavailableError(
                f"idf.json for {self._entry.id!r} is missing in the local snapshot",
                role="sparse",
                model_name=self._entry.id,
            )
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ConfigurationError(
                f"idf: cannot read idf.json for {self._entry.id!r}: {exc}"
            ) from exc
        self._idf = {str(token): float(value) for token, value in data.items()}
        return self._idf

    # --- кодирование --------------------------------------------------- #
    def _encode_documents(self, texts: Sequence[str]) -> list[SparseVector]:
        source = tuple(str(text) for text in texts)
        if not source:
            return []
        self._load_model()
        import torch

        assert self._tokenizer is not None and self._device is not None
        result: list[SparseVector] = []
        batch_size = int(self._settings.sparse_batch_size)
        max_tokens = int(self._entry.max_tokens)
        for start in range(0, len(source), batch_size):
            batch = list(source[start : start + batch_size])
            inputs = self._tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_tokens,
                return_tensors="pt",
            )
            inputs = {key: value.to(self._device) for key, value in inputs.items()}
            with torch.inference_mode():
                logits = self._model(**inputs).logits
                activated = torch.relu(logits) * inputs["attention_mask"].unsqueeze(-1)
                pooled = activated.max(dim=1).values
            rows = pooled.float().cpu().tolist()
            for row in rows:
                scores = {
                    index: value
                    for index, value in enumerate(row)
                    if value > 0.0
                }
                result.append(
                    finalize_sparse(scores, self._settings.sparse_top_terms)
                )
        return result

    def _encode_query_sync(self, text: str) -> SparseVector:
        if self._entry.idf is False:
            return self._encode_documents((text,))[0]
        self._load_tokenizer()
        assert self._tokenizer is not None
        encoded = self._tokenizer(
            text,
            add_special_tokens=False,
            truncation=True,
            max_length=int(self._entry.max_tokens),
            return_token_type_ids=False,
        )
        token_ids = list(encoded["input_ids"])[: int(self._entry.max_tokens)]
        idf = self._load_idf()
        scores: dict[int, float] = {}
        for raw_id in token_ids:
            token_id = int(raw_id)
            token = str(self._tokenizer.convert_ids_to_tokens(token_id))
            weight = float(idf.get(token, 0.0))
            if weight > 0.0:
                scores[token_id] = weight
        return finalize_sparse(scores, self._settings.sparse_top_terms)

    async def encode(self, text: str) -> SparseVector:
        return (await self.encode_batch((text,)))[0]

    async def encode_batch(self, texts: Sequence[str]) -> list[SparseVector]:
        source = tuple(str(text) for text in texts)
        return await asyncio.to_thread(self._encode_documents, source)

    async def encode_query(self, text: str) -> SparseVector:
        return await asyncio.to_thread(self._encode_query_sync, text)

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


class LexicalSparseEncoder(SparseEncoder):
    """Офлайн lexical: токены ``\\w+``, ``crc32``-индексы, вес ``1+log(tf)``."""

    def __init__(
        self,
        entry: ModelEntry,
        settings: ModelRuntimeSettings | None = None,
    ) -> None:
        if entry.provider != "lexical":
            raise ConfigurationError(f"provider: {entry.provider!r} is not lexical")
        self._entry = entry
        self._settings = settings or ModelRuntimeSettings()
        self._loaded = True

    def _encode_sync(self, text: str) -> SparseVector:
        tokens = [token.lower() for token in _TOKEN_RE.findall(text)]
        if not tokens:
            return SparseVector(indices=(), values=())
        counts: dict[int, int] = {}
        for token in tokens:
            index = zlib.crc32(token.encode("utf-8")) % _LEXICAL_VOCAB_SIZE
            counts[index] = counts.get(index, 0) + 1
        scores = {index: 1.0 + math.log(count) for index, count in counts.items()}
        return finalize_sparse(scores, self._settings.sparse_top_terms)

    async def encode(self, text: str) -> SparseVector:
        return self._encode_sync(text)

    async def encode_batch(self, texts: Sequence[str]) -> list[SparseVector]:
        source = tuple(str(text) for text in texts)
        return await asyncio.to_thread(
            lambda: [self._encode_sync(text) for text in source]
        )

    async def encode_query(self, text: str) -> SparseVector:
        return self._encode_sync(text)

    def info(self) -> ModelDescriptor:
        return descriptor_from_entry(
            self._entry,
            available=entry_available(self._entry),
            loaded=self._loaded,
        )

    def unload(self) -> None:
        self._loaded = False
