from enum import Enum
from typing import Any, Dict, Final, List, Optional
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from rag_parser.application.dto import IndexResult, SearchResult, SearchTimings
from rag_parser.core.config import settings as default_settings
from rag_parser.core.ports import SearchHit

#: Жёсткий лимит длины поискового запроса на транспорте (A.8, REQ-13).
#: ``SearchService`` допускает 10 000 символов; HTTP-контракт ограничивает
#: строже — более длинный запрос отвергается валидацией до провайдеров.
INDEX_QUERY_MAX_CHARS: Final[int] = 2000

#: Лимит длины ``session_id``: значение входит в скоуп payload и логов.
SESSION_ID_MAX_CHARS: Final[int] = 128


class ChunkingType(str, Enum):
    NONE = "none"
    FIXED = "fixed"
    SENTENCE = "sentence"
    SEMANTIC = "semantic"
    RECURSIVE = "recursive"


class ParseRequest(BaseModel):
    chunking_type: ChunkingType = ChunkingType.NONE
    chunk_size: int = Field(default=500, ge=100, le=2000)
    overlap: int = Field(default=50, ge=0, le=500)
    threshold: float = Field(default=0.5, gt=0.0, lt=1.0)


class ChunkResponse(BaseModel):
    index: int
    text: str
    tokens: int
    source: str
    metadata: Dict[str, Any] = Field(default_factory=dict)
    text_for_embedding: Optional[str] = None
    breadcrumb: Optional[str] = None
    parent_id: Optional[str] = None
    chunk_order: int = 0


class ArchitecturalChunkResponse(BaseModel):
    """Архитектурный чанк BEAR (для Parent-Child retrieval в SearchService).

    НОВАЯ схема — НЕ заменяет ``ChunkResponse`` (старое поле ``chunks``
    в ``ParseResponse`` остаётся нетронутым для совместимости с фронтом).
    Новое опциональное поле ``architectural_chunks`` содержит чанки в
    формате, готовом к эмбеддингу и сохранению в PostgreSQL/Qdrant.

    ADR-003: два текстовых представления. ``text`` — исходное (абзац /
    Markdown-таблица), ``text_for_embedding`` — обогащённое (breadcrumb +
    natural language для таблиц; ``None``, если обогащения нет — отката на
    ``text`` на уровне схемы НЕТ, правило потребителя:
    ``text_for_embedding or text``). ``metadata`` несёт ``parent_id``,
    ``block_type``, ``breadcrumb``, ``chunk_order`` для Parent-Child
    retrieval (см. ``docs/parent_child_retrieval_contract.md``).
    """

    id: str
    document_id: str
    document_version: int
    sequence: int
    text: str
    token_count: int
    text_for_embedding: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class TreeNode(BaseModel):
    type: str
    level: int
    text: str
    children: List["TreeNode"] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)


TreeNode.model_rebuild()


class ParseResponse(BaseModel):
    document_id: str
    filename: str
    format: str
    pages: Optional[int] = None
    markdown: str
    chunks: Optional[List[ChunkResponse]] = None
    architectural_chunks: Optional[List[ArchitecturalChunkResponse]] = None
    tree: Optional[TreeNode] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    status: str = "ok"
    version: str = "1.0.0"


def _optional_str(value: Any) -> Optional[str]:
    """Значение payload как ``str`` или ``None`` (произвольный тип не отдаётся)."""
    return value if isinstance(value, str) else None


def _require_not_blank_session_id(value: str) -> str:
    """``session_id`` непустой после ``strip()`` (D-03, REQ-17).

    ``min_length=1`` пропускает ``"   "``; такой скоуп невалиден и раньше
    доходил до ``RetrievalFilters.scoped`` → 500. Транспорт отвергает его
    как клиентскую ошибку (400 ``invalid_params``).
    """
    if not value.strip():
        raise ValueError("session_id must not be blank")
    return value


class IndexRequest(BaseModel):
    """Тело ``POST /api/index/{document_id}`` (A.8, REQ-13).

    Скоуп тенанта/пространства в теле отсутствует: он берётся только из
    авторизованного контекста/ENV (R-5). Лишние поля запрещены, чтобы
    клиент не мог подмешать payload-ключи в запись индекса.
    """

    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(
        default=default_settings.DEFAULT_SESSION_ID,
        min_length=1,
        max_length=SESSION_ID_MAX_CHARS,
    )
    document_version: int = Field(default=1, ge=1)

    @field_validator("session_id")
    @classmethod
    def _session_id_not_blank(cls, value: str) -> str:
        return _require_not_blank_session_id(value)


class IndexResponse(BaseModel):
    """Итог индексации документа (A.8); поля 1:1 из ``application.dto.IndexResult``."""

    model_config = ConfigDict(extra="forbid")

    document_id: str
    session_id: str
    collection: str
    indexed: int
    deleted: int
    embedded_batches: int
    sparse_batches: int
    duration_ms: float

    @classmethod
    def from_result(cls, result: IndexResult) -> "IndexResponse":
        """Строит ответ из DTO use case-а без ручного перекладывания полей."""
        return cls(
            document_id=result.document_id,
            session_id=result.session_id,
            collection=result.collection,
            indexed=result.indexed,
            deleted=result.deleted,
            embedded_batches=result.embedded_batches,
            sparse_batches=result.sparse_batches,
            duration_ms=result.duration_ms,
        )


class SearchRequest(BaseModel):
    """Тело ``POST /api/search`` (A.8, REQ-13).

    Границы лимитов жёстче, чем clamp в ``SearchService`` (R-4): транспорт
    отвергает значения вне диапазона, а не подрезает их молча. ``rerank``
    по умолчанию включён (REQ-25: при ``False`` реранкер не вызывается).
    """

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=INDEX_QUERY_MAX_CHARS)
    session_id: str = Field(
        default=default_settings.DEFAULT_SESSION_ID,
        min_length=1,
        max_length=SESSION_ID_MAX_CHARS,
    )
    document_id: Optional[UUID] = None
    top_k: int = Field(default=10, ge=1, le=100)
    prefetch: int = Field(default=50, ge=1, le=200)
    rerank: bool = True

    @field_validator("session_id")
    @classmethod
    def _session_id_not_blank(cls, value: str) -> str:
        return _require_not_blank_session_id(value)


class SearchHitResponse(BaseModel):
    """Один хит поиска (A.8); ``payload`` целиком в ответ не попадает."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    score: float
    dense_score: Optional[float] = None
    sparse_score: Optional[float] = None
    rrf_score: Optional[float] = None
    rerank_score: Optional[float] = None
    document_id: Optional[str] = None
    block_type: Optional[str] = None
    breadcrumb: Optional[str] = None
    text: str

    @classmethod
    def from_hit(
        cls,
        hit: SearchHit,
        *,
        max_chars: Optional[int] = None,
    ) -> "SearchHitResponse":
        """Строит ответ из :class:`SearchHit`, усекая ``text`` (A.8).

        ``text`` — ``payload["text"]``, усечённый до ``max_chars``
        (по умолчанию ``settings.TREE_TEXT_PREVIEW_LEN``): полный текст
        документа и остальной payload на транспорт не уходят. Служебные поля
        payload отдаются только если они строки; иначе ``None``.
        """
        limit = (
            default_settings.TREE_TEXT_PREVIEW_LEN
            if max_chars is None
            else max_chars
        )
        limit = max(0, int(limit))
        payload = hit.payload
        text = payload.get("text")
        return cls(
            chunk_id=hit.chunk_id,
            score=hit.score,
            dense_score=hit.dense_score,
            sparse_score=hit.sparse_score,
            rrf_score=hit.rrf_score,
            rerank_score=hit.rerank_score,
            document_id=_optional_str(payload.get("document_id")),
            block_type=_optional_str(payload.get("block_type")),
            breadcrumb=_optional_str(payload.get("breadcrumb")),
            text=(text if isinstance(text, str) else "")[:limit],
        )


class SearchTimingsResponse(BaseModel):
    """Покомпонентные тайминги поиска, миллисекунды (REQ-12)."""

    model_config = ConfigDict(extra="forbid")

    embedding_ms: float
    sparse_ms: float
    search_ms: float
    rerank_ms: float
    total_ms: float

    @classmethod
    def from_timings(cls, timings: SearchTimings) -> "SearchTimingsResponse":
        """Строит схему из DTO ``SearchTimings`` (роут не перекладывает поля)."""
        return cls(
            embedding_ms=timings.embedding_ms,
            sparse_ms=timings.sparse_ms,
            search_ms=timings.search_ms,
            rerank_ms=timings.rerank_ms,
            total_ms=timings.total_ms,
        )


class SearchResponse(BaseModel):
    """Ответ ``POST /api/search`` (A.8): хиты, тайминги и фактические лимиты."""

    model_config = ConfigDict(extra="forbid")

    query: str
    hits: List[SearchHitResponse]
    timings: SearchTimingsResponse
    top_k: int
    prefetch: int
    rerank_candidates: int
    use_rerank: bool

    @classmethod
    def from_result(
        cls,
        result: SearchResult,
        *,
        max_chars: Optional[int] = None,
    ) -> "SearchResponse":
        """Строит ответ из DTO ``SearchResult``, усекая текст хитов (A.8).

        Лимиты берутся из результата (фактические, после clamp в
        ``SearchService``), а не из аргументов вызывающего (R-4).
        """
        return cls(
            query=result.query,
            hits=[
                SearchHitResponse.from_hit(hit, max_chars=max_chars)
                for hit in result.hits
            ],
            timings=SearchTimingsResponse.from_timings(result.timings),
            top_k=result.top_k,
            prefetch=result.prefetch,
            rerank_candidates=result.rerank_candidates,
            use_rerank=result.use_rerank,
        )


class ModelInfoResponse(BaseModel):
    """Метаданные модели (REQ-16); ``loaded=False`` — веса ещё не загружены."""

    model_config = ConfigDict(extra="forbid")

    role: str
    provider: str
    model_name: str
    revision: Optional[str] = None
    dimension: Optional[int] = None
    device: str
    dtype: str
    max_tokens: Optional[int] = None
    loaded: bool


class VectorStoreStatus(BaseModel):
    """Статус хранилища (REQ-16): отказ хранилища — это статус, а не 5xx."""

    model_config = ConfigDict(extra="forbid")

    collection: str
    connected: bool
    points: int
    dimension: Optional[int] = None
    sparse: Optional[bool] = None
    distance: Optional[str] = None
    error: Optional[str] = None


class ModelsResponse(BaseModel):
    """Ответ ``GET /api/models`` (A.8, REQ-16)."""

    model_config = ConfigDict(extra="forbid")

    embedding: ModelInfoResponse
    sparse: ModelInfoResponse
    rerank: Optional[ModelInfoResponse] = None
    vector_store: VectorStoreStatus
    index: VectorStoreStatus


class DeleteResponse(BaseModel):
    """Ответ ``DELETE /api/index[/{document_id}]`` (A.8): сколько точек удалено."""

    model_config = ConfigDict(extra="forbid")

    deleted: int


class ErrorResponse(BaseModel):
    """Тело ошибки (A.8/REQ-17): безопасный ``detail`` и машиночитаемый ``error``."""

    detail: str
    error: str

