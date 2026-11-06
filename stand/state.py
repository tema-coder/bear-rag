"""Состояние стенда BEAR (REQ-S2, REQ-S15, REQ-S18).

Модуль намеренно не импортирует Streamlit: ``StandState`` — обычный frozen
dataclass, который можно создавать, инвалидировать и сериализовать в
offline-тестах. Приложение кладёт объект в ``st.session_state`` через
:func:`store_session_state`.

Инварианты:

* ``run_id`` — UUID-строка и одновременно ``space_id`` стенда; меняется при
  смене конфигурации;
* ``tenant_id`` всегда ``"stand"``;
* смена конфигурации (модели/чанкинг) даёт новый ``config_hash``,
  ``collection``, ``run_id``, сбрасывает индекс и историю и выставляет
  ``stale=True`` — старый run на диске не трогается;
* входные объекты не мутируются: все изменения возвращают новый экземпляр.
"""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from bear.domain.dto import IndexStats
from bear.domain.entities import Chunk
from bear.domain.errors import ConfigurationError
from stand.runs import normalize_run_id

__all__ = [
    "ALLOWED_CHUNKING_STRATEGIES",
    "CONFIG_CHANGED_MESSAGE",
    "SESSION_KEY",
    "SearchRecord",
    "StandConfig",
    "StandDocument",
    "StandState",
    "append_history",
    "clear_session_state",
    "create_state",
    "load_session_state",
    "mark_indexed",
    "mark_not_indexed",
    "mark_stale",
    "state_from_record",
    "state_to_record",
    "store_session_state",
    "with_chunks",
    "with_config",
    "with_document",
    "with_run_id",
]

TENANT_ID = "stand"
SESSION_KEY = "stand_state"

ALLOWED_CHUNKING_STRATEGIES: tuple[str, ...] = (
    "none",
    "fixed",
    "sentence",
    "semantic",
    "recursive",
)

CONFIG_CHANGED_MESSAGE = (
    "Конфигурация изменилась, требуется переиндексация. "
    "Старый прогон остался на диске и доступен на странице Runs."
)


def _utcnow() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@dataclass(frozen=True, slots=True)
class StandConfig:
    """Выбранная в UI конфигурация стенда (влияет на hash и коллекцию)."""

    dense_model_id: str
    sparse_model_id: str
    rerank_model_id: str | None = None
    chunking_strategy: str = "recursive"
    chunk_size: int = 200
    overlap: int = 50
    threshold: float | None = None
    sparse_top_terms: int = 256

    def __post_init__(self) -> None:
        for name in ("dense_model_id", "sparse_model_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ConfigurationError(f"{name} must be a non-empty string")
        if self.rerank_model_id is not None and (
            not isinstance(self.rerank_model_id, str)
            or not self.rerank_model_id.strip()
        ):
            raise ConfigurationError("rerank_model_id must be a non-empty string or null")
        strategy = str(self.chunking_strategy).strip().lower()
        if strategy not in ALLOWED_CHUNKING_STRATEGIES:
            raise ConfigurationError(
                "chunking_strategy: unsupported value "
                f"{self.chunking_strategy!r}; expected one of "
                + ", ".join(ALLOWED_CHUNKING_STRATEGIES)
            )
        object.__setattr__(self, "chunking_strategy", strategy)
        if isinstance(self.chunk_size, bool) or not isinstance(self.chunk_size, int):
            raise ConfigurationError("chunk_size must be an integer")
        if self.chunk_size < 1:
            raise ConfigurationError("chunk_size must be >= 1")
        if isinstance(self.overlap, bool) or not isinstance(self.overlap, int):
            raise ConfigurationError("overlap must be an integer")
        if self.overlap < 0:
            raise ConfigurationError("overlap must be >= 0")
        if self.overlap >= self.chunk_size:
            raise ConfigurationError("overlap must be smaller than chunk_size")
        if self.threshold is not None:
            try:
                threshold = float(self.threshold)
            except (TypeError, ValueError) as exc:
                raise ConfigurationError("threshold must be a number or null") from exc
            if threshold < 0:
                raise ConfigurationError("threshold must be >= 0")
            object.__setattr__(self, "threshold", threshold)
        if (
            isinstance(self.sparse_top_terms, bool)
            or not isinstance(self.sparse_top_terms, int)
            or self.sparse_top_terms < 1
        ):
            raise ConfigurationError("sparse_top_terms must be a positive integer")

    def to_dict(self) -> dict[str, Any]:
        """Новый JSON-совместимый словарь (входная конфигурация не меняется)."""

        return {
            "dense_model_id": self.dense_model_id,
            "sparse_model_id": self.sparse_model_id,
            "rerank_model_id": self.rerank_model_id,
            "chunking_strategy": self.chunking_strategy,
            "chunk_size": self.chunk_size,
            "overlap": self.overlap,
            "threshold": self.threshold,
            "sparse_top_terms": self.sparse_top_terms,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StandConfig:
        if not isinstance(data, Mapping):
            raise ConfigurationError("config must be a mapping")
        return cls(
            dense_model_id=str(data.get("dense_model_id", "")),
            sparse_model_id=str(data.get("sparse_model_id", "")),
            rerank_model_id=(
                None
                if data.get("rerank_model_id") in (None, "")
                else str(data.get("rerank_model_id"))
            ),
            chunking_strategy=str(data.get("chunking_strategy", "recursive")),
            chunk_size=int(data.get("chunk_size", 200)),
            overlap=int(data.get("overlap", 50)),
            threshold=(
                None if data.get("threshold") is None else float(data["threshold"])
            ),
            sparse_top_terms=int(data.get("sparse_top_terms", 256)),
        )

    def merge(self, **changes: Any) -> StandConfig:
        """Возвращает новую конфигурацию с заменёнными полями."""

        return replace(self, **changes)


@dataclass(frozen=True, slots=True)
class StandDocument:
    """Локальная копия загруженного документа (без записи в MinIO/PG)."""

    document_id: UUID
    filename: str
    mime_type: str = "application/octet-stream"
    size: int = 0
    checksum: str = ""
    version: int = 1
    markdown: str = ""
    parsed_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_id": str(self.document_id),
            "filename": self.filename,
            "mime_type": self.mime_type,
            "size": self.size,
            "checksum": self.checksum,
            "version": self.version,
            "parsed_at": self.parsed_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StandDocument:
        try:
            document_id = UUID(str(data["document_id"]))
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise ConfigurationError("document.document_id must be a UUID") from exc
        return cls(
            document_id=document_id,
            filename=str(data.get("filename", "")),
            mime_type=str(data.get("mime_type", "application/octet-stream")),
            size=int(data.get("size", 0) or 0),
            checksum=str(data.get("checksum", "")),
            version=int(data.get("version", 1) or 1),
            markdown=str(data.get("markdown", "")),
            parsed_at=(
                None if data.get("parsed_at") is None else str(data["parsed_at"])
            ),
        )


@dataclass(frozen=True, slots=True)
class SearchRecord:
    """Краткая запись поиска для истории в рамках сессии/прогона."""

    query: str
    top_k: int = 10
    prefetch: int = 50
    rerank_candidates: int = 20
    use_rerank: bool = True
    result_count: int = 0
    timings: Mapping[str, float] = field(default_factory=dict)
    top_chunk_ids: tuple[str, ...] = ()
    created_at: str = field(default_factory=_utcnow)

    def __post_init__(self) -> None:
        object.__setattr__(self, "timings", dict(self.timings))
        object.__setattr__(self, "top_chunk_ids", tuple(self.top_chunk_ids))

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "top_k": self.top_k,
            "prefetch": self.prefetch,
            "rerank_candidates": self.rerank_candidates,
            "use_rerank": self.use_rerank,
            "result_count": self.result_count,
            "timings": dict(self.timings),
            "top_chunk_ids": list(self.top_chunk_ids),
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SearchRecord:
        return cls(
            query=str(data.get("query", "")),
            top_k=int(data.get("top_k", 10)),
            prefetch=int(data.get("prefetch", 50)),
            rerank_candidates=int(data.get("rerank_candidates", 20)),
            use_rerank=bool(data.get("use_rerank", True)),
            result_count=int(data.get("result_count", 0)),
            timings={
                str(key): float(value)
                for key, value in dict(data.get("timings", {})).items()
            },
            top_chunk_ids=tuple(str(item) for item in data.get("top_chunk_ids", ())),
            created_at=str(data.get("created_at", _utcnow())),
        )


@dataclass(frozen=True, slots=True)
class StandState:
    """Активное состояние стенда; хранится в ``st.session_state``."""

    run_id: str
    config: StandConfig
    config_hash: str
    collection: str
    tenant_id: str = TENANT_ID
    document: StandDocument | None = None
    chunks: tuple[Chunk, ...] = ()
    index_stats: IndexStats | None = None
    history: tuple[SearchRecord, ...] = ()
    stale: bool = False
    created_at: str = field(default_factory=_utcnow)
    updated_at: str = field(default_factory=_utcnow)

    def __post_init__(self) -> None:
        object.__setattr__(self, "run_id", normalize_run_id(self.run_id))
        if self.tenant_id != TENANT_ID:
            raise ConfigurationError(
                f"tenant_id must be {TENANT_ID!r} for the stand, got {self.tenant_id!r}"
            )
        if not isinstance(self.config_hash, str) or not self.config_hash.strip():
            raise ConfigurationError("config_hash must be a non-empty string")
        if not isinstance(self.collection, str) or not self.collection.strip():
            raise ConfigurationError("collection must be a non-empty string")
        object.__setattr__(self, "chunks", tuple(self.chunks))
        object.__setattr__(self, "history", tuple(self.history))

    @property
    def indexed(self) -> bool:
        return self.index_stats is not None

    @property
    def config_changed(self) -> bool:
        return self.stale


def _resolution(config: StandConfig, manifest: Any) -> Any:
    # Локальный импорт: models зависит от StandConfig, обратной зависимости нет.
    from stand.models import resolve_config

    return resolve_config(config, manifest)


def create_state(
    config: StandConfig,
    manifest: Any | None = None,
    *,
    run_id: str | None = None,
    tenant_id: str = TENANT_ID,
) -> StandState:
    """Создаёт состояние по конфигурации; по умолчанию run_id выводится из hash."""

    if manifest is None:
        from stand.models import load_manifest

        manifest = load_manifest()
    resolution = _resolution(config, manifest)
    return StandState(
        run_id=run_id or resolution.run_id,
        config=config,
        config_hash=resolution.config_hash,
        collection=resolution.collection,
        tenant_id=tenant_id,
    )


def with_config(
    state: StandState,
    config: StandConfig,
    manifest: Any | None = None,
    *,
    run_id: str | None = None,
) -> StandState:
    """Применяет конфигурацию; при смене hash инвалидирует индекс.

    Старый ``StandState`` не изменяется. Если hash тот же, возвращается
    эквивалентное состояние с новой меткой времени.
    """

    if manifest is None:
        from stand.models import load_manifest

        manifest = load_manifest()
    resolution = _resolution(config, manifest)
    if resolution.config_hash == state.config_hash:
        return replace(
            state,
            config=config,
            updated_at=_utcnow(),
        )
    return replace(
        state,
        run_id=run_id or resolution.run_id,
        config=config,
        config_hash=resolution.config_hash,
        collection=resolution.collection,
        index_stats=None,
        history=(),
        stale=True,
        updated_at=_utcnow(),
    )


def with_run_id(state: StandState, run_id: str) -> StandState:
    """Меняет space_id стенда; индекс старого space больше не применим."""

    target = normalize_run_id(run_id)
    if target == state.run_id:
        return state
    return replace(
        state,
        run_id=target,
        index_stats=None,
        history=(),
        stale=True,
        updated_at=_utcnow(),
    )


def with_document(state: StandState, document: StandDocument) -> StandState:
    """Прикрепляет документ и сбрасывает чанки/индекс текущего прогона.

    Флаг ``stale`` сохраняется: если конфигурация уже менялась, сообщение
    «требуется переиндексация» не исчезает до фактического ``mark_indexed``.
    """

    if not isinstance(document, StandDocument):
        raise ConfigurationError("document must be a StandDocument")
    return replace(
        state,
        document=document,
        chunks=(),
        index_stats=None,
        updated_at=_utcnow(),
    )


def with_chunks(state: StandState, chunks: Sequence[Chunk]) -> StandState:
    return replace(
        state,
        chunks=tuple(chunks),
        index_stats=None,
        updated_at=_utcnow(),
    )


def mark_indexed(state: StandState, stats: IndexStats) -> StandState:
    if not isinstance(stats, IndexStats):
        raise ConfigurationError("stats must be an IndexStats instance")
    return replace(
        state,
        index_stats=stats,
        stale=False,
        updated_at=_utcnow(),
    )


def mark_stale(state: StandState) -> StandState:
    return replace(state, index_stats=None, stale=True, updated_at=_utcnow())


def mark_not_indexed(state: StandState) -> StandState:
    """Индекс удалён вручную: статистики нет, но конфигурация не менялась."""

    return replace(state, index_stats=None, stale=False, updated_at=_utcnow())


def append_history(
    state: StandState,
    record: SearchRecord,
    *,
    limit: int = 50,
) -> StandState:
    """Добавляет запись истории, не мутируя исходный кортеж."""

    if limit < 1:
        raise ConfigurationError("history limit must be >= 1")
    history = (*state.history, record)
    return replace(state, history=history[-limit:], updated_at=_utcnow())


def state_to_record(state: StandState) -> dict[str, Any]:
    """Новый JSON-совместимый ``run.json`` (секреты не добавляются)."""

    return {
        "run_id": state.run_id,
        "tenant_id": state.tenant_id,
        "config": state.config.to_dict(),
        "config_hash": state.config_hash,
        "collection": state.collection,
        "stale": state.stale,
        "created_at": state.created_at,
        "updated_at": state.updated_at,
        "document": None if state.document is None else state.document.to_dict(),
        "chunks_count": len(state.chunks),
        "index": None if state.index_stats is None else _stats_to_dict(state.index_stats),
        "history": [record.to_dict() for record in state.history],
    }


def state_from_record(
    record: Mapping[str, Any],
    *,
    chunks: Sequence[Chunk] = (),
) -> StandState:
    """Восстанавливает состояние из ``run.json`` (для страницы Runs)."""

    if not isinstance(record, Mapping):
        raise ConfigurationError("run record must be a mapping")
    config = StandConfig.from_dict(record.get("config", {}))
    document_data = record.get("document")
    document = (
        None if document_data is None else StandDocument.from_dict(document_data)
    )
    index_data = record.get("index")
    stats = None if index_data is None else _stats_from_dict(index_data)
    history_data = record.get("history", ())
    if not isinstance(history_data, (list, tuple)):
        raise ConfigurationError("run history must be a list")
    history = tuple(SearchRecord.from_dict(item) for item in history_data)
    return StandState(
        run_id=str(record.get("run_id", "")),
        config=config,
        config_hash=str(record.get("config_hash", "")),
        collection=str(record.get("collection", "")),
        tenant_id=str(record.get("tenant_id", TENANT_ID)),
        document=document,
        chunks=tuple(chunks),
        index_stats=stats,
        history=history,
        stale=bool(record.get("stale", False)),
        created_at=str(record.get("created_at", _utcnow())),
        updated_at=str(record.get("updated_at", _utcnow())),
    )


def _stats_to_dict(stats: IndexStats) -> dict[str, Any]:
    return {
        "collection": stats.collection,
        "points": stats.points,
        "dimension": stats.dimension,
        "sparse": stats.sparse,
        "distance": stats.distance,
        "config_hash": stats.config_hash,
    }


def _stats_from_dict(data: Mapping[str, Any]) -> IndexStats:
    if not isinstance(data, Mapping):
        raise ConfigurationError("run index must be a mapping")
    return IndexStats(
        collection=str(data.get("collection", "")),
        points=int(data.get("points", 0)),
        dimension=int(data.get("dimension", 0)),
        sparse=bool(data.get("sparse", False)),
        distance=str(data.get("distance", "Cosine")),
        config_hash=(
            None if data.get("config_hash") is None else str(data["config_hash"])
        ),
    )


# ----------------------------------------------------------------------
# Хранилище сессии (без импорта Streamlit)
# ----------------------------------------------------------------------


def store_session_state(
    session_state: MutableMapping[str, Any],
    state: StandState,
) -> StandState:
    """Кладёт состояние в session_state и возвращает его же."""

    session_state[SESSION_KEY] = state
    return state


def load_session_state(
    session_state: Mapping[str, Any],
) -> StandState | None:
    value = session_state.get(SESSION_KEY)
    return value if isinstance(value, StandState) else None


def clear_session_state(session_state: MutableMapping[str, Any]) -> None:
    session_state.pop(SESSION_KEY, None)
