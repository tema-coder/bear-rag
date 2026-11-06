"""MILCO learned-sparse адаптер (REQ-M3, REQ-M5).

Перенос ``eval/sparse_milco.py`` без импорта бенчмарка: локальный
sentence-transformers ``SparseEncoder`` с ``trust_remote_code=True`` и
``local_files_only=True``; sparse COO-тензор приводится к доменному
``SparseVector``. Перед загрузкой всегда сверяется ``remote_code_sha256``
(REQ-M3); ``weights_fingerprint`` — по флагу ``verify_weights`` (REQ-M10).
"""

from __future__ import annotations

import asyncio
import gc
import math
import os
import sys
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from bear.domain.entities import ModelDescriptor, SparseVector
from bear.domain.errors import ConfigurationError, ModelUnavailableError
from bear.domain.ports import SparseEncoder

from .config import ModelRuntimeSettings
from .fingerprint import remote_code_fingerprint, weights_fingerprint
from .manifest import ModelEntry, descriptor_from_entry, entry_available, entry_path

__all__ = ["MilcoSparseEncoder"]

_OFFLINE_ENV = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
}


def _as_rows(output: Any, expected: int) -> list[Any]:
    """Нормализует выход ``SparseEncoder.encode*`` к списку 1-D COO-тензоров."""
    items = list(output) if isinstance(output, (list, tuple)) else [output]
    rows: list[Any] = []
    for item in items:
        if item is None:
            rows.append(None)
            continue
        dim = int(item.dim()) if hasattr(item, "dim") else 1
        if dim <= 1:
            rows.append(item)
            continue
        for index in range(int(item.shape[0])):
            rows.append(item[index])
    if len(rows) != expected:
        raise ValueError(f"sparse encoder returned {len(rows)} rows for {expected} texts")
    return rows


def _row_to_vector(row: Any) -> SparseVector:
    """1-D sparse COO → ``SparseVector`` (индексы возрастают, веса > 0)."""
    if row is None:
        return SparseVector(indices=(), values=())
    sparse = row.coalesce() if hasattr(row, "coalesce") else row
    indices = sparse.indices().tolist()
    values = sparse.values().tolist()
    if indices and isinstance(indices[0], list):
        indices = indices[0]
    pairs: list[tuple[int, float]] = []
    for raw_index, raw_value in zip(indices, values):
        index = int(raw_index)
        value = float(raw_value)
        if index < 0 or not math.isfinite(value) or value <= 0.0:
            continue
        pairs.append((index, value))
    pairs.sort(key=lambda pair: pair[0])
    return SparseVector(
        indices=tuple(index for index, _ in pairs),
        values=tuple(value for _, value in pairs),
    )


class MilcoSparseEncoder(SparseEncoder):
    """Порт ``SparseEncoder`` поверх локального MILCO-снапшота."""

    def __init__(
        self,
        entry: ModelEntry,
        settings: ModelRuntimeSettings | None = None,
    ) -> None:
        if entry.provider != "milco":
            raise ConfigurationError(f"provider: {entry.provider!r} is not milco")
        self._entry = entry
        self._settings = settings or ModelRuntimeSettings()
        self._lock = threading.RLock()
        self._model: Any = None
        self._output_dim: int | None = None
        self._weights: str | None = None
        path = entry_path(entry)
        if path is None:
            raise ModelUnavailableError(
                f"milco model {entry.id!r} has no local path",
                role="sparse",
                model_name=entry.id,
            )
        self._path: Path = path

    # --- проверки целостности ----------------------------------------- #
    def remote_code_sha256(self) -> str:
        """Фактический отпечаток ``*.py`` в каталоге модели."""
        return remote_code_fingerprint(self._path)

    def weights_sha256(self) -> str:
        """Фактический ``weights_fingerprint`` каталога модели (лениво)."""
        if self._weights is None:
            self._weights = weights_fingerprint(self._path)
        return self._weights

    def verify(self) -> None:
        """Сверяет remote-code и (если включено) веса с манифестом."""
        actual_code = self.remote_code_sha256()
        if actual_code != self._entry.remote_code_sha256:
            raise ConfigurationError(
                f"remote_code_sha256: mismatch for {self._entry.id!r}; "
                "refusing to execute remote code"
            )
        if (
            self._settings.verify_weights
            and self._entry.sha256 != "internal"
            and self.weights_sha256() != self._entry.sha256
        ):
            raise ConfigurationError(
                f"sha256: weights fingerprint mismatch for {self._entry.id!r}"
            )

    # --- загрузка ------------------------------------------------------ #
    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            self.verify()
            os.environ.update(_OFFLINE_ENV)
            try:
                from sentence_transformers import SparseEncoder

                device = None if self._settings.device == "auto" else self._settings.device
                model = SparseEncoder(
                    str(self._path),
                    device=device,
                    trust_remote_code=True,
                    local_files_only=True,
                )
                max_tokens = int(self._entry.max_tokens)
                if hasattr(model, "max_seq_length"):
                    model.max_seq_length = min(
                        max_tokens, int(getattr(model, "max_seq_length", max_tokens))
                    )
            except ConfigurationError:
                raise
            except Exception as exc:
                raise ModelUnavailableError(
                    f"MILCO {self._entry.id!r} is unavailable offline: "
                    f"{type(exc).__name__}: {exc}",
                    role="sparse",
                    model_name=self._entry.id,
                ) from exc
            self._model = model
            return model

    # --- кодирование --------------------------------------------------- #
    def _encode_sync(self, texts: Sequence[str], *, query: bool) -> list[SparseVector]:
        source = tuple(str(text) for text in texts)
        result: list[SparseVector] = [SparseVector((), ()) for _ in source]
        non_empty = [
            (position, text) for position, text in enumerate(source) if text.strip()
        ]
        if not non_empty:
            return result
        model = self._load_model()
        payload = [text for _, text in non_empty]
        encode = getattr(model, "encode_query" if query else "encode_document", None)
        if encode is None:  # pragma: no cover - старые SparseEncoder
            encode = model.encode
        output = encode(
            payload,
            batch_size=min(int(self._settings.sparse_batch_size), len(payload)),
            show_progress_bar=False,
            convert_to_sparse_tensor=True,
        )
        rows = _as_rows(output, len(payload))
        for (position, _), row in zip(non_empty, rows):
            result[position] = _row_to_vector(row)
            if self._output_dim is None:
                shape: Any = getattr(row, "shape", ())
                if len(shape):
                    self._output_dim = int(shape[-1]) or None
        return result

    async def encode(self, text: str) -> SparseVector:
        return (await self.encode_batch((text,)))[0]

    async def encode_batch(self, texts: Sequence[str]) -> list[SparseVector]:
        source = tuple(str(text) for text in texts)
        return await asyncio.to_thread(self._encode_sync, source, query=False)

    async def encode_query(self, text: str) -> SparseVector:
        return (await asyncio.to_thread(self._encode_sync, (text,), query=True))[0]

    def info(self) -> ModelDescriptor:
        return descriptor_from_entry(
            self._entry,
            available=entry_available(self._entry),
            loaded=self._model is not None,
        )

    def unload(self) -> None:
        self._model = None
        gc.collect()
        torch = sys.modules.get("torch")
        if torch is not None and getattr(torch, "cuda", None) is not None:
            try:
                torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001, S110
                pass
