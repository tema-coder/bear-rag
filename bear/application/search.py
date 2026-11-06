"""SearchService: гибридный поиск, RRF, реранк и parent-child (REQ-R1…R13).

Одна реализация ядра поиска для стенда и прод-среза. Порядок этапов
(Приложение H):

validate → authorize → resolve providers → embed/encode (параллельно) →
dense/sparse ANN (параллельно) → RRF → top-``rerank_candidates`` → rerank →
top-``top_k`` детей → parent expansion → dedupe родителей.

Сервис зависит только от портов ``bear.domain.ports``: инфраструктура
(Qdrant, PostgreSQL, модели) либо передана готовой (стенд), либо собирается
``resolver``-ом по ``SpaceRetrievalConfig`` (прод). Входные DTO, payload и
списки чанков не мутируются.
"""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Awaitable, Mapping, Sequence
from typing import Any
from uuid import UUID

from bear.domain.dto import (
    BranchHit,
    FusedHit,
    MatchedChild,
    ParentResult,
    RerankHit,
    RetrievalScope,
    SearchResponse,
    SearchTrace,
)
from bear.domain.entities import Chunk, SpaceRetrievalConfig, User
from bear.domain.enums import ParentKind
from bear.domain.errors import (
    ConfigurationError,
    DiagnosticsForbiddenError,
    PermissionDeniedError,
    ValidationError,
)
from bear.domain.ports import (
    AuthorizationProvider,
    ChunkRepository,
    EmbeddingProvider,
    Reranker,
    SpaceRetrievalConfigRepository,
    SparseEncoder,
    VectorIndex,
)
from bear.domain.retrieval import (
    PARENT_MAX_CHARS,
    RRF_K,
    dedupe_parents,
    fuse_rrf,
    sanitize_score,
)

__all__ = ["SearchService"]

DEFAULT_TOP_K = 10
DEFAULT_PREFETCH = 50
DEFAULT_RERANK_CANDIDATES = 20
MIN_TOP_K = 1
MAX_TOP_K = 1000
MIN_PREFETCH = 1
MAX_PREFETCH = 10_000
MIN_RERANK_CANDIDATES = 1
MAX_RERANK_CANDIDATES = 10_000
MAX_RRF_K = 10_000


class SearchService:
    """Поиск с гибридной фузией, реранком, parent expansion и trace."""

    def __init__(
        self,
        embedding: EmbeddingProvider | None = None,
        sparse: SparseEncoder | None = None,
        reranker: Reranker | None = None,
        index: VectorIndex | None = None,
        chunks: ChunkRepository | None = None,
        auth: AuthorizationProvider | None = None,
        config_repo: SpaceRetrievalConfigRepository | None = None,
        resolver: Any = None,
        settings: Any = None,
    ) -> None:
        if index is None:
            raise ConfigurationError("search requires a vector index")
        if auth is None:
            raise ConfigurationError("search requires an authorization provider")
        self._embedding = embedding
        self._sparse = sparse
        self._reranker = reranker
        self._index = index
        self._chunks = chunks
        self._auth = auth
        self._config_repo = config_repo
        self._resolver = resolver
        self._settings = settings

    async def search(
        self,
        user: User,
        query: str,
        scope: RetrievalScope,
        *,
        top_k: int | None = None,
        prefetch: int | None = None,
        rerank_candidates: int | None = None,
        use_rerank: bool = True,
        include_diagnostics: bool = False,
    ) -> SearchResponse:
        """Выполняет поиск и возвращает уникальных родителей + опциональный trace."""

        started = time.perf_counter()
        normalized_query = _normalize_query(query)
        if not isinstance(scope, RetrievalScope):
            raise ConfigurationError("search requires a complete retrieval scope")
        if not isinstance(use_rerank, bool):
            raise ValidationError("use_rerank must be a boolean")
        if not isinstance(include_diagnostics, bool):
            raise ValidationError("include_diagnostics must be a boolean")
        space_id = _as_uuid(scope.space_id, "space_id")
        limits = self._limits(top_k, prefetch, rerank_candidates)

        # ACL проверяется до чтения конфигурации, моделей и хранилищ (REQ-R10).
        if not await self._auth.can_search(user, space_id):
            raise PermissionDeniedError("search is forbidden")
        if include_diagnostics and not await self._can_view_diagnostics(
            user, space_id
        ):
            raise DiagnosticsForbiddenError("search diagnostics are forbidden")

        embedding, sparse, config = await self._encoders(scope)

        (dense_vector, embedding_ms), (sparse_vector, sparse_ms) = await asyncio.gather(
            _measure(embedding.embed_query(normalized_query)),
            _measure(sparse.encode_query(normalized_query)),
        )

        # Ветки независимы: dense и sparse ANN запускаются параллельно (REQ-R12).
        (dense_raw, dense_search_ms), (sparse_raw, sparse_search_ms) = (
            await asyncio.gather(
                _measure(
                    self._index.search_dense(
                        dense_vector, scope, limits["prefetch"]
                    )
                ),
                _measure(
                    self._index.search_sparse(
                        sparse_vector, scope, limits["prefetch"]
                    )
                ),
            )
        )
        dense_hits = tuple(dense_raw)
        sparse_hits = tuple(sparse_raw)

        fusion_started = time.perf_counter()
        payloads = _payloads(dense_hits, sparse_hits)
        fused = fuse_rrf(dense_hits, sparse_hits, k=limits["rrf_k"])[
            : limits["prefetch"]
        ]
        candidates = fused[: limits["rerank_candidates"]]
        fusion_ms = _elapsed_ms(fusion_started)

        rerank_started = time.perf_counter()
        if use_rerank and candidates:
            reranker = await self._get_reranker(scope, config)
            passages = [_passage(candidate, payloads) for candidate in candidates]
            scores = await reranker.rerank(normalized_query, passages)
            rerank_hits = _reranked_hits(candidates, scores)
            rerank_ms = _elapsed_ms(rerank_started)
        else:
            rerank_hits = tuple(
                _rerank_hit(candidate, None, fused_rank, fused_rank)
                for fused_rank, candidate in enumerate(candidates, start=1)
            )
            # REQ-R3: при use_rerank=false реранкер не вызывается.
            rerank_ms = 0.0

        final_children = rerank_hits[: limits["top_k"]]

        parent_started = time.perf_counter()
        results = await self._expand_parents(
            final_children,
            scope=scope,
            payloads=payloads,
            use_rerank=use_rerank,
            limit=limits["top_k"],
        )
        parent_ms = _elapsed_ms(parent_started)

        timings = {
            "embedding_ms": _finite_ms(embedding_ms),
            "sparse_ms": _finite_ms(sparse_ms),
            "dense_search_ms": _finite_ms(dense_search_ms),
            "sparse_search_ms": _finite_ms(sparse_search_ms),
            "fusion_ms": _finite_ms(fusion_ms),
            "rerank_ms": _finite_ms(rerank_ms),
            "parent_ms": _finite_ms(parent_ms),
        }
        total_ms = _finite_ms(_elapsed_ms(started))
        timings["total_ms"] = max(total_ms, max(timings.values(), default=0.0))

        trace = None
        if include_diagnostics:
            trace = SearchTrace(
                limits=limits,
                timings=timings,
                dense_branch=_sanitize_hits(dense_hits),
                sparse_branch=_sanitize_hits(sparse_hits),
                fused=fused,
                rerank_candidates=rerank_hits,
                final_children=final_children,
                final_parents=results,
            )

        return SearchResponse(
            query=normalized_query,
            results=results,
            diagnostics=trace,
            timings=timings,
            limits=limits,
        )

    # ------------------------------------------------------------------
    # Провайдеры и конфигурация
    # ------------------------------------------------------------------

    async def _encoders(
        self,
        scope: RetrievalScope,
    ) -> tuple[EmbeddingProvider, SparseEncoder, SpaceRetrievalConfig | None]:
        config: SpaceRetrievalConfig | None = None
        embedding = self._embedding
        sparse = self._sparse
        if embedding is None or sparse is None:
            config = await self._load_config(scope)
        if embedding is None:
            embedding = self._resolve(
                self._model_id(config, "dense_model_id"),
                "resolve_dense",
                "dense embedding provider is not configured",
            )
        if sparse is None:
            sparse = self._resolve(
                self._model_id(config, "sparse_model_id"),
                "resolve_sparse",
                "sparse provider is not configured",
            )
        return embedding, sparse, config

    async def _get_reranker(
        self,
        scope: RetrievalScope,
        config: SpaceRetrievalConfig | None,
    ) -> Reranker:
        if self._reranker is not None:
            return self._reranker
        if config is None:
            config = await self._load_config(scope)
        return self._resolve(
            self._model_id(config, "rerank_model_id"),
            "resolve_reranker",
            "rerank provider is not configured",
        )

    async def _load_config(
        self,
        scope: RetrievalScope,
    ) -> SpaceRetrievalConfig | None:
        if self._config_repo is None:
            return None
        space_id = _as_uuid(scope.space_id, "space_id")
        config = await self._config_repo.get(space_id)
        if config is None:
            raise ConfigurationError("space retrieval config is not configured")
        return config

    def _resolve(self, model_id: str, method: str, message: str) -> Any:
        resolver = self._resolver
        if resolver is None:
            raise ConfigurationError(message)
        resolve = getattr(resolver, method, None)
        if not callable(resolve):
            raise ConfigurationError(message)
        provider = resolve(model_id)
        if provider is None:
            raise ConfigurationError(message)
        return provider

    def _model_id(
        self,
        config: SpaceRetrievalConfig | None,
        field: str,
    ) -> str:
        if config is not None:
            value = getattr(config, field, None)
        else:
            value = getattr(self._settings, field, None)
        if not isinstance(value, str) or not value.strip():
            raise ConfigurationError(f"{field} is not configured")
        return value

    async def _can_view_diagnostics(self, user: User, space_id: UUID) -> bool:
        if await self._auth.can_admin_space(user, space_id):
            return True
        return bool(await self._auth.can_admin_system(user))

    # ------------------------------------------------------------------
    # Parent expansion и dedupe
    # ------------------------------------------------------------------

    async def _expand_parents(
        self,
        children: Sequence[RerankHit],
        *,
        scope: RetrievalScope,
        payloads: Mapping[str, Mapping[str, Any]],
        use_rerank: bool,
        limit: int,
    ) -> tuple[ParentResult, ...]:
        cache: dict[tuple[Any, Any, str], list[Chunk]] = {}
        results: list[ParentResult] = []
        for child in children:
            text, truncated, parent_missing, parent_id = await self._parent_body(
                child, scope=scope, payloads=payloads, cache=cache
            )
            score = sanitize_score(
                child.rerank_score if use_rerank else child.rrf_score
            )
            rrf_score = sanitize_score(child.rrf_score) or 0.0
            results.append(
                ParentResult(
                    parent_id=parent_id,
                    parent_kind=child.parent_kind,
                    score=score or 0.0,
                    rrf_score=rrf_score,
                    breadcrumb=_breadcrumb(child.chunk_id, payloads),
                    text=text,
                    truncated=truncated,
                    parent_missing=parent_missing,
                    matched_children=(
                        MatchedChild(
                            chunk_id=child.chunk_id,
                            rerank_score=sanitize_score(child.rerank_score),
                            rrf_score=rrf_score,
                        ),
                    ),
                    document_id=child.document_id,
                    document_version=child.document_version,
                    chunk_id=child.chunk_id,
                )
            )
        return dedupe_parents(results)[:limit]

    async def _parent_body(
        self,
        child: RerankHit,
        *,
        scope: RetrievalScope,
        payloads: Mapping[str, Mapping[str, Any]],
        cache: dict[tuple[Any, Any, str], list[Chunk]],
    ) -> tuple[str, bool, bool, str | None]:
        if child.parent_kind is ParentKind.SECTION and child.parent_id:
            chunks = await self._parent_chunks(child, scope=scope, cache=cache)
            if chunks:
                ordered = sorted(
                    chunks,
                    key=lambda item: (
                        int(item.chunk_order),
                        int(item.sequence),
                        str(item.id),
                    ),
                )
                text, truncated = _truncate("\n\n".join(item.text for item in ordered))
                return text, truncated, False, child.parent_id
            text, truncated = _truncate(_child_text(child, payloads))
            return text, truncated, True, child.parent_id
        text, truncated = _truncate(_child_text(child, payloads))
        return text, truncated, False, child.chunk_id

    async def _parent_chunks(
        self,
        child: RerankHit,
        *,
        scope: RetrievalScope,
        cache: dict[tuple[Any, Any, str], list[Chunk]],
    ) -> list[Chunk]:
        parent_id = child.parent_id or ""
        key = (child.document_id, child.document_version, parent_id)
        cached = cache.get(key)
        if cached is not None:
            return cached
        document_id = child.document_id
        version = child.document_version
        if document_id is None or version is None:
            return []
        if self._chunks is not None:
            chunks = await self._chunks.list_by_parent(document_id, version, parent_id)
        else:
            chunks = await self._index.scroll_by_parent(
                scope, document_id, version, parent_id
            )
        materialized = list(chunks)
        cache[key] = materialized
        return materialized

    # ------------------------------------------------------------------
    # Лимиты
    # ------------------------------------------------------------------

    def _limits(
        self,
        top_k: int | None,
        prefetch: int | None,
        rerank_candidates: int | None,
    ) -> dict[str, int]:
        return {
            "top_k": _clamp_limit(
                "top_k",
                top_k,
                _setting_int(self._settings, "top_k", DEFAULT_TOP_K),
                MIN_TOP_K,
                MAX_TOP_K,
            ),
            "prefetch": _clamp_limit(
                "prefetch",
                prefetch,
                _setting_int(self._settings, "prefetch", DEFAULT_PREFETCH),
                MIN_PREFETCH,
                MAX_PREFETCH,
            ),
            "rerank_candidates": _clamp_limit(
                "rerank_candidates",
                rerank_candidates,
                _setting_int(
                    self._settings, "rerank_candidates", DEFAULT_RERANK_CANDIDATES
                ),
                MIN_RERANK_CANDIDATES,
                MAX_RERANK_CANDIDATES,
            ),
            "rrf_k": _clamp_limit(
                "rrf_k",
                None,
                _setting_int(self._settings, "rrf_k", RRF_K),
                0,
                MAX_RRF_K,
            ),
        }


# ----------------------------------------------------------------------
# Чистые помощники
# ----------------------------------------------------------------------


async def _measure(awaitable: Awaitable[Any]) -> tuple[Any, float]:
    started = time.perf_counter()
    result = await awaitable
    return result, _elapsed_ms(started)


def _elapsed_ms(started: float) -> float:
    return max(0.0, (time.perf_counter() - started) * 1000.0)


def _finite_ms(value: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return number if math.isfinite(number) else 0.0


def _normalize_query(query: str) -> str:
    if not isinstance(query, str) or not query.strip():
        raise ValidationError("search query must be a non-empty string")
    return query.strip()


def _as_uuid(value: str, field: str) -> UUID:
    try:
        return UUID(str(value))
    except (TypeError, ValueError, AttributeError) as exc:
        raise ConfigurationError(f"retrieval scope {field} must be a UUID") from exc


def _setting_int(settings: Any, name: str, default: int) -> int:
    value = getattr(settings, name, default)
    if isinstance(value, bool) or not isinstance(value, int):
        return default
    return value


def _clamp_limit(
    name: str,
    value: int | None,
    default: int,
    minimum: int,
    maximum: int,
) -> int:
    if value is None:
        value = default
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationError(f"{name} must be an integer")
    return max(minimum, min(maximum, value))


def _payloads(
    *branches: Sequence[BranchHit],
) -> dict[str, dict[str, Any]]:
    """Объединяет payload-ы веток по chunk_id, не изменяя исходные словари."""

    merged: dict[str, dict[str, Any]] = {}
    for hits in branches:
        for hit in hits:
            target = merged.setdefault(hit.chunk_id, {})
            for key, value in hit.payload.items():
                if key not in target or target[key] in (None, ""):
                    target[key] = value
    return merged


def _passage(
    hit: FusedHit,
    payloads: Mapping[str, Mapping[str, Any]],
) -> str:
    payload = payloads.get(hit.chunk_id, {})
    text = payload.get("text_for_embedding")
    if isinstance(text, str) and text:
        return text
    return hit.text or str(payload.get("text") or "")


def _child_text(
    hit: RerankHit,
    payloads: Mapping[str, Mapping[str, Any]],
) -> str:
    payload = payloads.get(hit.chunk_id, {})
    text = payload.get("text")
    if isinstance(text, str) and text:
        return text
    return hit.text or hit.text_preview


def _breadcrumb(
    chunk_id: str,
    payloads: Mapping[str, Mapping[str, Any]],
) -> str | None:
    value = payloads.get(chunk_id, {}).get("breadcrumb")
    return value if isinstance(value, str) and value else None


def _truncate(text: str) -> tuple[str, bool]:
    if len(text) <= PARENT_MAX_CHARS:
        return text, False
    return text[:PARENT_MAX_CHARS], True


def _sanitize_hits(hits: Sequence[BranchHit]) -> tuple[BranchHit, ...]:
    return tuple(
        BranchHit(
            chunk_id=hit.chunk_id,
            rank=hit.rank,
            score=sanitize_score(hit.score) or 0.0,
            payload=hit.payload,
        )
        for hit in hits
    )


def _rerank_hit(
    candidate: FusedHit,
    score: float | None,
    fused_rank: int,
    rerank_rank: int,
) -> RerankHit:
    return RerankHit(
        chunk_id=candidate.chunk_id,
        fused_rank=fused_rank,
        rerank_rank=rerank_rank,
        rrf_score=sanitize_score(candidate.rrf_score) or 0.0,
        rerank_score=sanitize_score(score),
        dense_score=candidate.dense_score,
        sparse_score=candidate.sparse_score,
        parent_id=candidate.parent_id,
        parent_kind=candidate.parent_kind,
        text_preview=candidate.text_preview,
        delta=fused_rank - rerank_rank,
        document_id=candidate.document_id,
        document_version=candidate.document_version,
        chunk_order=candidate.chunk_order,
        text=candidate.text,
    )


def _reranked_hits(
    candidates: Sequence[FusedHit],
    scores: Sequence[float],
) -> tuple[RerankHit, ...]:
    if len(scores) != len(candidates):
        raise ValidationError("reranker returned a different number of scores")
    indexed = [
        (fused_rank, candidate, score)
        for fused_rank, (candidate, score) in enumerate(
            zip(candidates, scores, strict=True), start=1
        )
    ]
    ordered = sorted(
        indexed,
        key=lambda item: (-(sanitize_score(item[2]) or 0.0), item[1].chunk_id),
    )
    return tuple(
        _rerank_hit(candidate, score, fused_rank, rerank_rank)
        for rerank_rank, (fused_rank, candidate, score) in enumerate(
            ordered, start=1
        )
    )
