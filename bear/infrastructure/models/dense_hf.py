"""Generic HF dense-эмбеддинги (REQ-M4).

Один адаптер на все dense-модели манифеста: pooling ``last_token``/``mean``/
``cls``, L2-нормализация и instruction-префикс только для query. Загрузка
всегда ``local_files_only=True`` (сеть запрещена), ``revision`` передаётся
только для ``source=hf``. ``torch``/``transformers`` импортируются лениво.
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
from bear.domain.ports import EmbeddingProvider

from .config import ModelRuntimeSettings
from .fingerprint import snapshot_dir, weights_fingerprint
from .manifest import ModelEntry, descriptor_from_entry, entry_available, entry_path

__all__ = ["HFDenseEmbedding", "pool_hidden_state"]


def _resolve_device(torch_module: Any, requested: str) -> str:
    if requested != "auto":
        return requested
    return "cuda" if torch_module.cuda.is_available() else "cpu"


def _torch_dtype(torch_module: Any, entry: ModelEntry, device: str) -> Any:
    # fp16 на CPU непрактичен; для стенда молча используем fp32, не меняя
    # манифест (ревизия/размерность важнее точности dtype на CPU).
    if entry.dtype == "float16" and device != "cuda":
        return torch_module.float32
    return torch_module.float16 if entry.dtype == "float16" else torch_module.float32


def pool_hidden_state(
    hidden: Any,
    attention_mask: Any,
    pooling: str,
    torch_module: Any,
) -> Any:
    """Pooling по последнему слою: ``last_token``/``mean``/``cls``."""
    if pooling == "cls":
        return hidden[:, 0]
    if pooling == "mean":
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
    if pooling == "last_token":
        left_padding = bool(
            (attention_mask[:, -1].sum() == attention_mask.shape[0]).item()
        )
        if left_padding:
            return hidden[:, -1]
        sequence_lengths = attention_mask.sum(dim=1) - 1
        rows = torch_module.arange(hidden.shape[0], device=hidden.device)
        return hidden[rows, sequence_lengths]
    raise ConfigurationError(f"pooling: unsupported pooling {pooling!r}")


def _l2_normalize(values: Any, torch_module: Any) -> Any:
    from torch.nn import functional

    return functional.normalize(values, p=2, dim=1)


def _from_pretrained(model_class: Any, source: str, torch_dtype: Any, kwargs: dict[str, Any]) -> Any:
    """``from_pretrained`` с совместимостью ``dtype``/``torch_dtype``."""
    try:
        return model_class.from_pretrained(source, dtype=torch_dtype, **kwargs)
    except TypeError as exc:
        if "dtype" not in str(exc):
            raise
        return model_class.from_pretrained(source, torch_dtype=torch_dtype, **kwargs)


class HFDenseEmbedding(EmbeddingProvider):
    """Dense-провайдер манифеста поверх ``transformers``."""

    def __init__(
        self,
        entry: ModelEntry,
        settings: ModelRuntimeSettings | None = None,
    ) -> None:
        if entry.role.value != "dense":
            raise ConfigurationError(f"role: {entry.role.value!r} is not dense")
        self._entry = entry
        self._settings = settings or ModelRuntimeSettings()
        self._lock = threading.RLock()
        self._tokenizer: Any = None
        self._model: Any = None
        self._device: str | None = None
        self._weights_sha256: str | None = None
        self._source = self._resolve_source()

    @property
    def dimension(self) -> int:
        return int(self._entry.dimension or 0)

    def _resolve_source(self) -> str:
        if self._entry.source == "hf":
            return str(self._entry.model_name)
        path = entry_path(self._entry)
        if path is None:
            raise ModelUnavailableError(
                f"dense model {self._entry.id!r} has no local path",
                role="dense",
                model_name=self._entry.id,
            )
        return str(path)

    def _load_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "local_files_only": True,
            "trust_remote_code": bool(self._entry.trust_remote_code),
        }
        if self._entry.source == "hf":
            kwargs["revision"] = self._entry.revision
        return kwargs

    def _verify_weights(self, source: str) -> None:
        if not self._settings.verify_weights:
            return
        if self._entry.sha256 == "internal":
            return
        if self._entry.source == "local_path":
            root = entry_path(self._entry)
        else:
            root = snapshot_dir(self._entry.model_name or "", self._entry.revision)
        if root is None or not root.is_dir():
            return
        actual = weights_fingerprint(root)
        self._weights_sha256 = actual
        if actual != self._entry.sha256:
            raise ConfigurationError(
                f"sha256: weights fingerprint mismatch for {self._entry.id!r}"
            )

    def _load(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            try:
                import torch
                from transformers import AutoModel, AutoTokenizer
            except ImportError as exc:  # pragma: no cover - зависит от окружения
                raise ModelUnavailableError(
                    f"torch/transformers are required to load dense model {self._entry.id!r}",
                    role="dense",
                    model_name=self._entry.id,
                ) from exc

            device = _resolve_device(torch, self._settings.device)
            torch_dtype = _torch_dtype(torch, self._entry, device)
            kwargs = self._load_kwargs()
            self._verify_weights(self._source)
            try:
                tokenizer = AutoTokenizer.from_pretrained(
                    self._source,
                    padding_side="left" if self._entry.pooling == "last_token" else "right",
                    **kwargs,
                )
                model = _from_pretrained(AutoModel, self._source, torch_dtype, kwargs)
                model.to(device)
                model.eval()
            except ConfigurationError:
                raise
            except Exception as exc:  # граница адаптера
                raise ModelUnavailableError(
                    f"dense model {self._entry.id!r} is unavailable offline: "
                    f"{type(exc).__name__}: {exc}",
                    role="dense",
                    model_name=self._entry.id,
                ) from exc

            hidden_size = getattr(getattr(model, "config", None), "hidden_size", None)
            if hidden_size is not None and int(hidden_size) != self.dimension:
                self._model = None
                raise ConfigurationError(
                    f"dimension: model {self._entry.id!r} reports hidden_size="
                    f"{int(hidden_size)}, manifest says {self.dimension}"
                )
            self._tokenizer = tokenizer
            self._model = model
            self._device = device

    def _encode_sync(self, texts: Sequence[str], *, query: bool) -> list[list[float]]:
        source = tuple(str(text) for text in texts)
        if not source:
            return []
        self._load()
        import torch

        payload = list(source)
        if query and self._entry.query_instruction:
            instruction = self._entry.query_instruction
            payload = [f"Instruct: {instruction}\nQuery:{text}" for text in payload]
        assert self._device is not None
        batch_size = int(self._settings.dense_batch_size)
        vectors: list[list[float]] = []
        with torch.inference_mode():
            for start in range(0, len(payload), batch_size):
                vectors.extend(self._encode_batch(payload[start : start + batch_size], torch))
        return vectors

    def _encode_batch(self, batch: list[str], torch_module: Any) -> list[list[float]]:
        inputs = self._tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=int(self._entry.max_tokens),
            return_tensors="pt",
        )
        assert self._device is not None
        inputs = {key: value.to(self._device) for key, value in inputs.items()}
        outputs = self._model(**inputs)
        pooled = pool_hidden_state(
            outputs.last_hidden_state,
            inputs["attention_mask"],
            str(self._entry.pooling),
            torch_module,
        )
        if self._entry.normalize:
            pooled = _l2_normalize(pooled, torch_module)
        return pooled.float().cpu().tolist()

    async def embed(self, text: str) -> list[float]:
        return (await asyncio.to_thread(self._encode_sync, (text,), query=False))[0]

    async def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        source = tuple(str(text) for text in texts)
        return await asyncio.to_thread(self._encode_sync, source, query=False)

    async def embed_query(self, text: str) -> list[float]:
        return (await asyncio.to_thread(self._encode_sync, (text,), query=True))[0]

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
            except Exception:  # noqa: BLE001, S110 - диагностика не должна падать
                pass
