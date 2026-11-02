"""Конфигурация харнесса оценки, ``config_hash`` и ``run_id`` (REQ-11, REQ-14).

Модуль собирает три вещи, нужные каждому прогону:

* :class:`EvalConfig` — иммутабельный набор параметров прогона (seed, чанкеры,
  ``chunk_size``/``overlap``, ``top_k``/``prefetch``/``rrf_k``, пути артефактов);
* :func:`config_hash` — SHA-256 по канонической структуре **ровно из 10 ключей**
  ТЗ REQ-11; секреты (``HF_TOKEN``, ``QDRANT_API_KEY``) в хеш не попадают;
* :func:`make_run_id` — ``YYYYMMDDTHHMMSSZ-<hash[:8]>`` (UTC, без микросекунд).

Тяжёлых зависимостей нет: ``Settings`` из ``rag_parser.core.config`` — только
pydantic, схема коллекции — только stdlib-константы. ``dedoc``/``docling`` при
импорте и при расчёте хеша не вызываются (REQ-17, TECH-4).
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

from eval.errors import EvalConfigError

__all__ = [
    "CHUNKERS",
    "DEFAULT_SEED",
    "EVAL_ROOT",
    "HASH_KEYS",
    "EvalConfig",
    "EvalPaths",
    "canonical_json",
    "collection_schema",
    "config_hash",
    "make_run_id",
    "parser_version",
]

#: Корень пакета ``eval/`` — база путей по умолчанию (REQ-13).
EVAL_ROOT: Final[Path] = Path(__file__).resolve().parent

#: Фиксированный seed прогона: воспроизводимость bootstrap/стратификации
#: (REQ-14, REQ-21).
DEFAULT_SEED: Final[int] = 42

#: Основные конфиги чанкинга прогона: REQ-2 (``semantic`` — отдельная абляция).
CHUNKERS: Final[tuple[str, ...]] = ("recursive", "token")

#: Имя распределения в метаданных пакета. ``rag-parser`` может быть не
#: установлен как дистрибутив (запуск из checkout) — тогда ``unversioned``.
PARSER_DISTRIBUTION: Final[str] = "rag-parser"

#: Ключи ``config_hash`` строго по ТЗ REQ-11 (ровно 10, в алфавитном порядке).
HASH_KEYS: Final[tuple[str, ...]] = (
    "chunk_size",
    "chunker",
    "collection_schema",
    "embedder_model",
    "embedder_revision",
    "embedding_dim",
    "overlap",
    "parser_version",
    "sparse_model",
    "sparse_revision",
)

#: ENV-переменные, значения которых попадают в хеш (не секреты).
#: Имена совпадают с полями ``Settings``: ``case_sensitive=True``, поэтому
#: регистр важен, а секретов (``HF_TOKEN``, ``QDRANT_API_KEY``) здесь нет.
_HASHED_ENV_KEYS: Final[tuple[str, ...]] = (
    "EMBEDDING_MODEL_NAME",
    "EMBEDDING_REVISION",
    "SPARSE_MODEL_NAME",
    "SPARSE_REVISION",
    "EMBEDDING_DIM",
)


def parser_version() -> str:
    """Версия дистрибутива ``rag-parser`` или ``"unversioned"``.

    Запуск из checkout без ``pip install`` — штатный режим: метаданных нет,
    прогон всё равно должен быть воспроизводим (TECH-4). ``dedoc``/``docling``
    здесь не импортируются: версия берётся только из метаданных пакета.
    """
    try:
        return importlib.metadata.version(PARSER_DISTRIBUTION)
    except (importlib.metadata.PackageNotFoundError, ValueError):
        return "unversioned"


def canonical_json(value: Any) -> bytes:
    """Каноническая JSON-сериализация в UTF-8-байты.

    Формат фиксирован: ``sort_keys=True``, компактные разделители, отключённый
    ``ensure_ascii``. ``NaN``/``Inf`` запрещены (``ValueError``): не
    детерминированное значение не должно попасть в ``config_hash``.

    Raises:
        EvalConfigError: значение не сериализуемо или содержит ``NaN``/``Inf``
            (:class:`EvalConfigError` — подкласс :class:`ValueError`).
    """
    try:
        text = json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise EvalConfigError(
            "value is not canonical-JSON serializable (NaN/Inf are forbidden)"
        ) from exc
    return text.encode("utf-8")


@dataclass(frozen=True, slots=True)
class EvalPaths:
    """Пути артефактов харнесса относительно корня ``eval/``.

    Каталоги не создаются: ``eval/datasets/**`` и ``eval/results/**``
    появляются только в задачах E2+.
    """

    root: Path = EVAL_ROOT
    datasets: Path = EVAL_ROOT / "datasets" / "local"
    results: Path = EVAL_ROOT / "results"

    def __post_init__(self) -> None:
        # Нормализация типов на создании объекта: ``dataclass(frozen=True)``
        # запрещает присваивание, поэтому используется object.__setattr__
        # (объект только что создан и ещё никому не виден).
        object.__setattr__(self, "root", Path(self.root))
        object.__setattr__(self, "datasets", Path(self.datasets))
        object.__setattr__(self, "results", Path(self.results))


@dataclass(frozen=True, slots=True)
class EvalConfig:
    """Параметры прогона бенчмарка (REQ-2, REQ-7, REQ-10, TECH-6).

    Объект неизменяем (AGENTS.md п.7): изменение настройки — новый объект через
    :func:`dataclasses.replace`. Поля ``seed``, ``top_k``, ``paths`` и прочие
    прогонные настройки в ``config_hash`` не входят — хеш зависит только от
    10 ключей ТЗ REQ-11.
    """

    seed: int = DEFAULT_SEED
    chunkers: tuple[str, ...] = CHUNKERS
    chunk_size: int = 200
    overlap: int = 50
    top_k: int = 20
    prefetch: int = 50
    rrf_k: int = 60
    use_rerank: bool = False
    max_rerank_candidates: tuple[int, ...] = (20, 30, 50)
    paths: EvalPaths = field(default_factory=EvalPaths)
    labels_path: Path | None = None
    manifest_path: Path | None = None

    def __post_init__(self) -> None:
        # Приведение к иммутабельным типам (список → tuple) на создании:
        # дальше объект не меняется (AGENTS.md п.7).
        object.__setattr__(self, "chunkers", tuple(self.chunkers))
        object.__setattr__(
            self, "max_rerank_candidates", tuple(self.max_rerank_candidates)
        )
        if isinstance(self.paths, Mapping):
            # Удобство конструктора: пути можно передать словарём.
            object.__setattr__(self, "paths", EvalPaths(**dict(self.paths)))
        elif not isinstance(self.paths, EvalPaths):
            raise EvalConfigError("paths must be EvalPaths")
        labels = self.labels_path
        manifest = self.manifest_path
        default_labels = self.paths.datasets / "labels.jsonl"
        object.__setattr__(
            self,
            "labels_path",
            Path(labels) if labels is not None else default_labels,
        )
        object.__setattr__(
            self,
            "manifest_path",
            Path(manifest)
            if manifest is not None
            else self.paths.datasets / "manifest.json",
        )
        self._validate()

    def _validate(self) -> None:
        """Проверки диапазонов; ошибка — :class:`EvalConfigError`."""
        if not isinstance(self.seed, int) or self.seed < 0:
            raise EvalConfigError(f"seed must be a non-negative int; got {self.seed!r}")
        if not self.chunkers:
            raise EvalConfigError("chunkers must not be empty")
        if any(not isinstance(name, str) or not name for name in self.chunkers):
            raise EvalConfigError("chunkers must contain non-empty strings")
        if not isinstance(self.chunk_size, int) or self.chunk_size <= 0:
            raise EvalConfigError(
                f"chunk_size must be a positive int; got {self.chunk_size!r}"
            )
        if not isinstance(self.overlap, int) or not 0 <= self.overlap < self.chunk_size:
            raise EvalConfigError(
                "overlap must be an int in [0, chunk_size); "
                f"got overlap={self.overlap!r}, chunk_size={self.chunk_size!r}"
            )
        if not isinstance(self.top_k, int) or self.top_k <= 0:
            raise EvalConfigError(f"top_k must be a positive int; got {self.top_k!r}")
        if not isinstance(self.prefetch, int) or self.prefetch <= 0:
            raise EvalConfigError(
                f"prefetch must be a positive int; got {self.prefetch!r}"
            )
        if self.prefetch < self.top_k:
            raise EvalConfigError(
                f"prefetch ({self.prefetch}) must be >= top_k ({self.top_k})"
            )
        if not isinstance(self.rrf_k, int) or self.rrf_k <= 0:
            raise EvalConfigError(f"rrf_k must be a positive int; got {self.rrf_k!r}")
        if not isinstance(self.use_rerank, bool):
            raise EvalConfigError("use_rerank must be a bool")
        if not self.max_rerank_candidates:
            raise EvalConfigError("max_rerank_candidates must not be empty")
        if any(
            not isinstance(value, int) or value <= 0
            for value in self.max_rerank_candidates
        ):
            raise EvalConfigError(
                "max_rerank_candidates must contain positive ints; "
                f"got {self.max_rerank_candidates!r}"
            )


def collection_schema() -> dict[str, Any]:
    """Схема eval-коллекции для ``config_hash`` (REQ-6, REQ-11).

    Берутся только stdlib-константы ``rag_parser``; ``qdrant_client`` не
    импортируется. ``sparse_idf`` фиксирован ``False`` (TECH-7,
    ``QDRANT_SPARSE_IDF=false``).

    Returns:
        Новый словарь: ``payload_keys`` (отсортированный список), имена
        named-векторов, метрика dense и флаг IDF. Вызывающий может мутировать
        результат, не затрагивая константы ``rag_parser``.
    """
    from rag_parser.infrastructure.vector_store.schema import (
        DENSE_VECTOR_NAME,
        DISTANCE,
        PAYLOAD_KEYS,
        SPARSE_VECTOR_NAME,
    )

    return {
        "payload_keys": sorted(PAYLOAD_KEYS),
        "dense": DENSE_VECTOR_NAME,
        "sparse": SPARSE_VECTOR_NAME,
        "distance": DISTANCE,
        "sparse_idf": False,
    }


def _hash_payload(
    config: EvalConfig,
    env: Mapping[str, str] | None = None,
    *,
    chunker: str | None = None,
) -> dict[str, Any]:
    """Собирает каноническую структуру хеша ровно из :data:`HASH_KEYS`.

    Значения моделей/размерности читаются из ``rag_parser.core.config.Settings``
    (только атрибуты) с переопределением из ``env`` по белому списку
    :data:`_HASHED_ENV_KEYS`. Секреты не читаются вообще: ``HF_TOKEN`` и
    ``QDRANT_API_KEY`` не входят ни в белый список, ни в результат.
    """
    if not isinstance(config, EvalConfig):
        raise EvalConfigError("config must be EvalConfig")
    # Копия: входной mapping не мутируем и не удерживаем (AGENTS.md п.7).
    environment: dict[str, str] = dict(env or {})
    from rag_parser.core.config import Settings

    overrides = {
        field_name: environment[field_name]
        for field_name in _HASHED_ENV_KEYS
        if field_name in environment
    }
    try:
        settings = Settings(**overrides)
    except Exception as exc:  # pydantic ValidationError и родственные
        raise EvalConfigError("invalid eval settings override") from exc

    chunker_value = chunker if chunker is not None else ",".join(config.chunkers)
    return {
        "parser_version": parser_version(),
        "chunker": chunker_value,
        "chunk_size": int(config.chunk_size),
        "overlap": int(config.overlap),
        "embedder_model": str(settings.EMBEDDING_MODEL_NAME),
        "embedder_revision": str(settings.EMBEDDING_REVISION),
        "sparse_model": str(settings.SPARSE_MODEL_NAME),
        "sparse_revision": str(settings.SPARSE_REVISION),
        "embedding_dim": int(settings.EMBEDDING_DIM),
        "collection_schema": collection_schema(),
    }


def config_hash(
    config: EvalConfig,
    env: Mapping[str, str] | None = None,
    *,
    chunker: str | None = None,
) -> str:
    """SHA-256 ``config_hash`` — ключ кэша индекса (REQ-11, ADR-009).

    Args:
        config: параметры прогона.
        env: переопределения ENV (``EMBEDDING_MODEL_NAME``,
            ``EMBEDDING_REVISION``, ``SPARSE_MODEL_NAME``, ``SPARSE_REVISION``,
            ``EMBEDDING_DIM``); прочие переменные, включая секреты,
            игнорируются.
        chunker: имя одного чанкера; по умолчанию — конфиги прогона через
            запятую. Для коллекции ``rag_eval_<hash>`` (REQ-6) E3 передаёт
            конкретный чанкер явно.

    Returns:
        64 hex-символа, стабильные между процессами при одинаковом входе.

    Raises:
        EvalConfigError: невалидные ``config``/``env``.
    """
    payload = _hash_payload(config, env, chunker=chunker)
    return hashlib.sha256(canonical_json(payload)).hexdigest()


def make_run_id(now: datetime, config_hash: str) -> str:
    """``run_id`` прогона: ``YYYYMMDDTHHMMSSZ-<hash[:8]>`` (REQ-14).

    Время приводится к UTC и обрезается до секунд; ``naive`` ``datetime``
    трактуется как UTC.

    Args:
        now: момент старта прогона.
        config_hash: hex-дайджест из :func:`config_hash` (минимум 8 символов).

    Raises:
        EvalConfigError: ``now`` не ``datetime`` либо ``config_hash`` не hex.

    Returns:
        ``run_id``, пригодный как имя каталога ``eval/results/<run_id>``.
    """
    if not isinstance(now, datetime):
        raise EvalConfigError(f"now must be a datetime; got {type(now).__name__}")
    moment = now.replace(tzinfo=timezone.utc) if now.tzinfo is None else now
    moment = moment.astimezone(timezone.utc)
    digest = str(config_hash).strip().lower()
    if len(digest) < 8 or any(char not in "0123456789abcdef" for char in digest[:8]):
        raise EvalConfigError("config_hash must be a hex digest of at least 8 chars")
    return f"{moment.strftime('%Y%m%dT%H%M%SZ')}-{digest[:8]}"
