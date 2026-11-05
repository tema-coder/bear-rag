"""MILCO (learned sparse) — адаптер под порт ``SparseEncoder`` (E7-T1).

MILCO — SPLADE-подобный learned sparse энкодер (SPLADE-v3 + multilingual
connector). Модель распространяется как HF-снапшот с ``trust_remote_code``;
веса лежат локально, сеть в eval-контуре запрещена. Поэтому адаптер:

* загружает ``sentence_transformers.SparseEncoder`` **лениво** и только с
  ``local_files_only=True`` / offline-ENV;
* конвертирует sparse COO-тензор в иммутабельный
  :class:`~rag_parser.core.ports.SparseVector`;
* любую ошибку загрузки отдаёт как
  :class:`~rag_parser.core.errors.ModelUnavailableError` (сообщение без
  полного пути и без текстов документов);
* фиксирует ``weights_sha256`` локального снапшота через :mod:`eval.weights`.

Модуль лёгкий: ``torch``/``sentence_transformers`` импортируются только в
:meth:`MilcoSparseEncoder._load_model`. ``rag_parser`` используется лишь как
источник портов/DTO — инфраструктура прод-кода не импортируется.
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

from eval.runtime import OFFLINE_ENV
from eval.weights import weights_fingerprint
from rag_parser.core.errors import ModelUnavailableError
from rag_parser.core.ports import ModelInfo, SparseEncoder, SparseVector

__all__ = [
    "MILCO_ALIASES",
    "MilcoSparseEncoder",
    "canonical_milco_alias",
    "is_milco_model",
    "resolve_milco_model",
]

#: Короткие имена моделей из задачи → каталог локального снапшота.
MILCO_ALIASES: Final[dict[str, str]] = {
    "300m": "milco_300m",
    "650m": "milco_650m",
}

#: Корень репозитория: ``eval/sparse_milco.py`` → ``eval`` → repo root.
_REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[1]

#: Предел текста ошибки (без полного пути/секретов).
_ERROR_LIMIT: Final[int] = 300


def _basename(name: str) -> str:
    """Имя последнего компонента пути в нижнем регистре (``/x/milco_650m/``)."""
    text = str(name).strip().rstrip("/\\")
    return Path(text).name.lower() if text else ""


def is_milco_model(name: str | os.PathLike[str]) -> bool:
    """Похоже ли имя/путь на MILCO (``300m``/``650m``/``omai-research/milco-*``).

    Проверка не ходит на диск: только строка. Используется для выбора
    адаптера в :mod:`eval.store.stack`; прод-фабрика ``rag_parser`` не
    меняется.
    """
    text = str(name).strip()
    if not text:
        return False
    lowered = text.lower().replace("\\", "/")
    if lowered.startswith("omai-research/milco"):
        return True
    base = _basename(lowered)
    return base.startswith("milco_") or base.startswith("milco-")


def canonical_milco_alias(name: str | os.PathLike[str]) -> str | None:
    """``300m``/``650m`` для известных локальных имён, иначе ``None``."""
    base = _basename(str(name)).replace("-", "_")
    if base in ("300m", "milco_300m"):
        return "300m"
    if base in ("650m", "milco_650m"):
        return "650m"
    return None


def resolve_milco_model(model: str | os.PathLike[str]) -> str:
    """Резолвит ``300m``/``650m``/``milco_*`` в локальный путь, если он есть.

    Если путь уже существует или это hub-имя (``omai-research/milco-*``),
    возвращается исходная строка: загрузчик сам решит, доступен ли снапшот
    offline. Сеть здесь не используется.
    """
    text = str(model).strip()
    if not text:
        return text
    candidate = Path(text).expanduser()
    if candidate.exists():
        return str(candidate)
    alias = canonical_milco_alias(text)
    if alias is not None:
        local = _REPO_ROOT / MILCO_ALIASES[alias]
        if local.exists():
            return str(local)
    return text


def _short_error(exc: Exception) -> str:
    """Однострочное безопасное описание ошибки (без текстов документов)."""
    message = " ".join(str(exc).split())
    return message[:_ERROR_LIMIT]


def _as_rows(output: Any, expected: int) -> list[Any]:
    """Нормализует выход ``SparseEncoder.encode*`` к списку 1-D COO-тензоров."""
    if isinstance(output, (list, tuple)):
        items = list(output)
    else:
        items = [output]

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
        raise ValueError(
            f"sparse encoder returned {len(rows)} rows for {expected} texts"
        )
    return rows


def _row_to_vector(row: Any) -> SparseVector:
    """1-D sparse COO → ``SparseVector`` (индексы по возрастанию, values > 0)."""
    if row is None:
        return SparseVector(indices=(), values=())
    sparse = row.coalesce() if hasattr(row, "coalesce") else row
    indices_tensor = sparse.indices()
    values_tensor = sparse.values()
    indices_list = indices_tensor.tolist()
    # COO 1-D row: ``indices`` имеет shape (1, nnz) → одна строка.
    if indices_list and isinstance(indices_list[0], list):
        indices_list = indices_list[0]
    values_list = values_tensor.tolist()
    pairs: list[tuple[int, float]] = []
    for raw_index, raw_value in zip(indices_list, values_list):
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
    """Порт ``SparseEncoder`` поверх локального MILCO-снапшота.

    Args:
        model: имя/путь снапшота (``milco_650m``, ``omai-research/milco-*``).
        device: ``auto`` | ``cpu`` | ``cuda`` (передаётся ``SparseEncoder``).
        max_length: предел токенов; ``None`` — ``max_seq_length`` модели
            (у MILCO 8192). Для чанков eval-контура обычно 512.
        batch_size: размер батча при кодировании.
        local_files_only: всегда ``True`` в eval-контуре (сеть запрещена).
    """

    def __init__(
        self,
        model: str | os.PathLike[str],
        *,
        device: str | None = None,
        max_length: int | None = None,
        batch_size: int = 8,
        local_files_only: bool = True,
    ) -> None:
        text = str(model).strip()
        if not text:
            raise ValueError("model must be a non-empty name or path")
        if max_length is not None and (
            isinstance(max_length, bool)
            or not isinstance(max_length, int)
            or max_length <= 0
        ):
            raise ValueError(f"max_length must be a positive int; got {max_length!r}")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError(f"batch_size must be a positive int; got {batch_size!r}")
        requested = (
            os.environ.get("MILCO_DEVICE", "auto") if device is None else device
        )
        if not isinstance(requested, str) or not requested.strip():
            raise ValueError(f"device must be a non-empty string; got {device!r}")

        self._model_ref = text
        self._path = resolve_milco_model(text)
        self._device_requested = requested.strip()
        self._max_length_requested = max_length
        self._batch_size = int(batch_size)
        self._local_files_only = bool(local_files_only)
        self._model: Any | None = None
        self._effective_max_length = max_length
        self._output_dim: int | None = None
        self._weights: dict[str, Any] | None = None

    # --- Ленивая загрузка ------------------------------------------------- #

    @property
    def loaded(self) -> bool:
        """Загружены ли веса (для тестов и диагностики)."""
        return self._model is not None

    def _load_model(self) -> Any:
        """Создаёт ``SparseEncoder``; импорт тяжёлого стека — только здесь."""
        from sentence_transformers import SparseEncoder

        device = None if self._device_requested == "auto" else self._device_requested
        return SparseEncoder(
            self._path,
            device=device,
            trust_remote_code=True,
            local_files_only=self._local_files_only,
        )

    def load(self) -> "MilcoSparseEncoder":
        """Загружает модель (идемпотентно) и возвращает ``self``."""
        self._ensure_model()
        return self

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        os.environ.update(OFFLINE_ENV)
        try:
            model = self._load_model()
            if self._max_length_requested is not None:
                model.max_seq_length = min(
                    int(self._max_length_requested),
                    int(getattr(model, "max_seq_length", self._max_length_requested)),
                )
            self._model = model
            self._effective_max_length = int(
                getattr(model, "max_seq_length", self._max_length_requested or 0)
            )
        except ModelUnavailableError:
            raise
        except Exception as exc:  # граница адаптера: любая ошибка загрузки
            raise ModelUnavailableError(
                f"MILCO {Path(self._path).name!r} is unavailable offline: "
                f"{type(exc).__name__}: {_short_error(exc)}"
            ) from exc
        return self._model

    # --- Кодирование ------------------------------------------------------ #

    def _encode(self, texts: Sequence[str], *, query: bool) -> list[SparseVector]:
        source = tuple(str(text) for text in texts)
        result: list[SparseVector] = [SparseVector((), ()) for _ in source]
        non_empty = [
            (position, text)
            for position, text in enumerate(source)
            if text.strip()
        ]
        if not non_empty:
            return result
        model = self._ensure_model()
        payload = [text for _, text in non_empty]
        encode = getattr(model, "encode_query" if query else "encode_document", None)
        if encode is None:  # pragma: no cover - старые SparseEncoder
            encode = model.encode
        output = encode(
            payload,
            batch_size=min(self._batch_size, len(payload)),
            show_progress_bar=False,
            convert_to_sparse_tensor=True,
        )
        rows = _as_rows(output, len(payload))
        for (position, _), row in zip(non_empty, rows):
            result[position] = _row_to_vector(row)
            if self._output_dim is None:
                shape = getattr(row, "shape", ())
                if len(shape):
                    self._output_dim = int(shape[-1]) or None
        return result

    def encode(self, text: str) -> SparseVector:
        """Разреженный вектор документа."""
        return self._encode([text], query=False)[0]

    def encode_batch(self, texts: Sequence[str]) -> list[SparseVector]:
        """Батчевое кодирование с сохранением порядка (пустые — пустые)."""
        return self._encode(texts, query=False)

    def encode_query(self, text: str) -> SparseVector:
        """Асимметричный запрос; MILCO использует тот же энкодер."""
        return self._encode([text], query=True)[0]

    # --- Метаданные ------------------------------------------------------- #

    @property
    def model_name(self) -> str:
        """Имя/путь, с которым создан адаптер (для ``run.json``)."""
        return self._model_ref

    @property
    def output_dim(self) -> int | None:
        """Размерность словаря sparse-вектора (после первого кодирования)."""
        return self._output_dim

    @property
    def weights(self) -> dict[str, Any] | None:
        """``weights_fingerprint`` локального снапшота (лениво, без сети)."""
        if self._weights is None:
            self._weights = weights_fingerprint(self._path)
        return self._weights

    @property
    def weights_sha256(self) -> str | None:
        """Короткий доступ к ``weights_sha256`` для артефактов прогона."""
        fingerprint = self.weights
        if not fingerprint:
            return None
        value = fingerprint.get("weights_sha256")
        return None if value is None else str(value)

    def info(self) -> ModelInfo:
        """Метаданные модели; до загрузки ``loaded=False`` и без torch.

        ``revision`` берётся из ``SPARSE_REVISION`` (``local-<sha12>`` локального
        снапшота): так ``run.json`` фиксирует ту же ревизию, что входит в
        ``config_hash``, даже когда адаптер не ходит в hub за commit-hash.
        """
        loaded = self._model is not None
        device = (
            str(getattr(self._model, "device", self._device_requested))
            if loaded
            else self._device_requested
        )
        revision = (os.environ.get("SPARSE_REVISION") or "").strip() or None
        return ModelInfo(
            role="sparse",
            provider="milco",
            model_name=self._model_ref,
            revision=revision,
            dimension=self._output_dim,
            device=device,
            dtype="float32",
            max_tokens=self._effective_max_length,
            loaded=loaded,
        )
