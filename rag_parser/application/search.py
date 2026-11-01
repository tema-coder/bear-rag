"""Use case гибридного поиска: dense + sparse → RRF → (опционально) реранк.

Сервис связывает только порты :mod:`rag_parser.core.ports` и ``Settings``:
он не знает ни про Qdrant, ни про Qwen3/SPLADE (REQ-10). Поэтому одинаково
работает с ``InMemoryVectorStore`` в тестах и с ``QdrantVectorStore`` в проде.

Порядок шагов зафиксирован (REQ-12, A.5.1):

1. валидация запроса (``InvalidQueryError``) — **до** любых провайдеров;
2. проверка полного скоупа фильтров (``ConfigurationError``);
3. clamp ``top_k``/``prefetch``/``rerank_candidates`` (R-4) с фактическими
   значениями в результате; нефинитные лимиты (``inf``/``nan``) не роняют
   запрос, а приводятся к безопасному значению;
4. query-векторы: ``embed_query`` (dense) и ``encode_query`` (sparse) —
   **не** документные ``embed``/``encode`` (асимметричный поиск);
5. ``search_hybrid`` с ``top_k=prefetch`` и клиентским RRF;
6. отсечение первых ``rerank_candidates`` кандидатов;
7. реранк — только при ``use_rerank and hits and reranker is not None``
   (REQ-25: при ``use_rerank=False`` модель не грузится и не вызывается);
   нефинитный скор реранкера (``nan``/``inf``) приводится к ``0.0``;
8. санитизация **всех** компонентных скоров (``nan``/``inf`` → ``0.0``,
   ``None`` остаётся ``None``) и сортировка по ``score`` по убыванию,
   тай-брейк ``chunk_id`` по возрастанию;
9. результат с фактическими лимитами и пятью таймингами.

Публичный вход use case-а — :meth:`SearchService.search` (REQ-12);
:meth:`SearchService.execute` оставлен алиасом для совместимости.

``score`` хита — ``rerank_score`` после реранка и ``rrf_score`` без него;
``score`` всегда конечен (нефинитные значения схлопываются в ``0.0``).
Компоненты ``dense_score``/``sparse_score``/``rrf_score``/``rerank_score``
тоже санируются, поэтому ``json.dumps(..., allow_nan=False)`` на сериализованном
результате не падает (задел для I4).
Payload и фильтры не мутируются (REQ-22), хиты — frozen tuple.

Модуль зависит только от stdlib и ``core``: импорт не тянет ``torch``,
``transformers``, ``numpy``, ``qdrant_client`` (TECH-9, REQ-24).
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import replace
from typing import Any, Final, List, Mapping

from rag_parser.application.dto import SearchResult, SearchTimings
from rag_parser.core.config import Settings
from rag_parser.core.errors import ConfigurationError, InvalidQueryError
from rag_parser.core.ports import (
    EmbeddingProvider,
    Reranker,
    RetrievalFilters,
    SearchHit,
    SparseEncoder,
    SparseVector,
    VectorStore,
)

__all__ = [
    "MAX_QUERY_CHARS",
    "RERANK_CANDIDATES_MAX",
    "SEARCH_PREFETCH_MAX",
    "SEARCH_TOP_K_MAX",
    "SearchService",
]

logger = logging.getLogger(__name__)

#: Верхняя граница длины запроса: защита от неограниченного входа. Провайдеры
#: всё равно усекают по токенам, но валидация должна случиться до них.
MAX_QUERY_CHARS: Final[int] = 10_000

#: Потолок ``top_k`` после clamp (R-4): ограничивает размер ответа и цену
#: реранка одним запросом.
SEARCH_TOP_K_MAX: Final[int] = 100

#: Потолок ``prefetch`` после clamp (R-4): сколько кандидатов берётся из
#: каждой ветки до слияния RRF.
SEARCH_PREFETCH_MAX: Final[int] = 200

#: Потолок ``rerank_candidates`` после clamp (R-4). Дополнительно ограничен
#: ``SEARCH_TOP_K_MAX * 2``: реранк дороже поиска, запас не нужен.
RERANK_CANDIDATES_MAX: Final[int] = 200

#: Поля обязательного скоупа: без них выдача может стать межтенантной.
_SCOPE_FIELDS: Final[tuple[str, ...]] = ("session_id", "tenant_id", "space_id")

#: Компонентные скоры хита: каждый обязан быть конечным или ``None``.
_SCORE_FIELDS: Final[tuple[str, ...]] = (
    "dense_score",
    "sparse_score",
    "rrf_score",
    "rerank_score",
)


def _check_query(query: Any) -> None:
    """Проверяет запрос до обращения к провайдерам (REQ-12).

    Args:
        query: запрос как пришёл из транспорта.

    Raises:
        InvalidQueryError: не строка, пустая/whitespace или длиннее
            :data:`MAX_QUERY_CHARS`. Сообщение содержит только длину/причину,
            не текст запроса (REQ-19).
    """
    if not isinstance(query, str):
        raise InvalidQueryError(
            f"query must be a string; got {type(query).__name__}"
        )
    if not query.strip():
        raise InvalidQueryError("query must not be empty or whitespace-only")
    if len(query) > MAX_QUERY_CHARS:
        raise InvalidQueryError(
            f"query is too long: {len(query)} characters, "
            f"max {MAX_QUERY_CHARS}"
        )


def _check_scope(filters: Any) -> None:
    """Валидирует обязательный скоуп фильтров (M-01, fail-closed).

    Локальная копия правила ``infrastructure.vector_store.filters.check_filters``:
    application-слой не должен зависеть от инфраструктуры, а правило обязано
    срабатывать до чтения данных.

    Raises:
        ConfigurationError: фильтр не ``RetrievalFilters`` или
            ``session_id``/``tenant_id``/``space_id`` пусты. Сообщение содержит
            только имя поля и значение (не payload и не текст документа).
    """
    if not isinstance(filters, RetrievalFilters):
        raise ConfigurationError(
            "filters must be RetrievalFilters; got "
            f"{type(filters).__name__}"
        )
    for name in _SCOPE_FIELDS:
        value = getattr(filters, name)
        if not isinstance(value, str) or not value.strip():
            raise ConfigurationError(
                f"RetrievalFilters.{name} is required and must be a non-empty "
                f"string; got {value!r}"
            )


def _clamp(
    value: Any,
    *,
    default: int,
    minimum: int,
    maximum: int,
    name: str,
) -> int:
    """Приводит лимит к ``int`` и зажимает в ``[minimum, maximum]`` (R-4).

    ``None`` означает «значение из ``Settings``». Нечисловой тип — это не повод
    молча взять дефолт: ``ConfigurationError``, иначе вызывающий не узнает, что
    его лимит проигнорирован.

    Нефинитные значения не роняют запрос (иначе ``int()`` даёт
    ``OverflowError``/``ValueError`` и 500 на транспорте):

    * ``inf`` — «сколько угодно» → ``maximum``;
    * ``-inf`` — «ничего» → ``minimum``;
    * ``nan`` — сигнала нет → значение из ``Settings`` (``default``).

    Возвращаемое значение всегда лежит в ``[minimum, maximum]``.
    """
    if value is None:
        value = default
    if isinstance(value, float) and not math.isfinite(value):
        if math.isnan(value):
            value = default
        else:
            return maximum if value > 0.0 else minimum
    try:
        number = int(value)
    except OverflowError:
        # Нефинитные non-float (например ``Decimal("Infinity")``): int() не может
        # их представить, поэтому работает то же правило, что для ``±inf``.
        return maximum if value > 0 else minimum
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(f"{name} must be an integer; got {value!r}") from exc
    return max(minimum, min(maximum, number))


def _finite_score(score: Any, *, role: str) -> float:
    """Приводит скор к конечному ``float``; ``nan``/``inf`` → ``0.0``.

    Нефинитный скор (битая модель, числовой сбой) сделал бы сортировку
    недетерминированной и утёк бы в ответ API, поэтому схлопывается в ``0.0``:
    такие хиты уходят в конец выдачи и разрешаются тай-брейком ``chunk_id``.

    Raises:
        ConfigurationError: скор не приводится к ``float`` (нарушен контракт
            порта, а не числовой сбой).
    """
    try:
        number = float(score)
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(
            f"port returned a non-numeric {role}: {score!r}"
        ) from exc
    if not math.isfinite(number):
        logger.warning("non-finite %s collapsed to 0.0: %r", role, score)
        return 0.0
    return number


def _hit_score(hit: SearchHit) -> float:
    """Итоговый ``score`` хита без реранка (REQ-12).

    Источник истины — ``rrf_score``: адаптер вправе вернуть собственный
    ``score`` (нативная фузия, ветка dense), и он не должен протечь в ответ.
    Если RRF-скоринга нет (``rrf_score is None``) или хит уже несёт
    ``rerank_score``, берётся ``score`` как есть — но всё равно через
    :func:`_finite_score`, чтобы ``nan``/``inf`` не утекли.
    """
    source = (
        hit.rrf_score
        if hit.rrf_score is not None and hit.rerank_score is None
        else hit.score
    )
    return _finite_score(source, role="score")


#: Сентинел: «поле не переопределяется» (``None`` — валидное значение скора).
_KEEP: Final[object] = object()


def _sanitize_hit(
    hit: SearchHit,
    *,
    score: float,
    rerank_score: Any = _KEEP,
) -> SearchHit:
    """Новый хит, у которого все компонентные скоры конечны (REQ-12).

    ``nan``/``inf``/``-inf`` в ``dense_score``/``sparse_score``/``rrf_score``/
    ``rerank_score`` схлопываются в ``0.0``: иначе они утекли бы в ответ API и
    уронили бы ``json.dumps(..., allow_nan=False)`` на транспорте (I4).
    ``None`` сохраняется — «компоненты нет» это сигнал для API, а не «ноль».

    Входной хит не мутируется (REQ-22): возвращается копия через
    :func:`dataclasses.replace`; ``payload`` переиспользуется по ссылке.

    Args:
        hit: хит из хранилища (или уже переранжированный).
        score: итоговый скор хита; вычислен вызывающим и конечен.
        rerank_score: скор реранкера для этого хита (переопределяет поле
            ``hit.rerank_score``); :data:`_KEEP` — не переопределять
            (ветка без реранка).

    Returns:
        Новый :class:`SearchHit` с конечными компонентами.
    """
    overrides: Mapping[str, Any] = (
        {} if rerank_score is _KEEP else {"rerank_score": rerank_score}
    )
    components = {}
    for field in _SCORE_FIELDS:
        value = overrides.get(field, getattr(hit, field))
        components[field] = (
            None if value is None else _finite_score(value, role=field)
        )
    return replace(hit, score=score, **components)


def _passage(payload: Mapping[str, Any]) -> str:
    """Текст пассажа для реранка: ``text_for_embedding or text`` (A.5.1).

    ``text_for_embedding = None`` означает «обогащения нет» — только тогда
    берётся raw ``text``. Payload только читается (REQ-22).
    """
    text = payload.get("text_for_embedding") or payload.get("text")
    return text if isinstance(text, str) else ""


def _as_sparse_vector(vector: SparseVector) -> SparseVector:
    """Копия sparse-вектора в собственные tuple (не алиасит вход провайдера)."""
    return SparseVector(
        indices=tuple(int(index) for index in vector.indices),
        values=tuple(float(value) for value in vector.values),
    )


class SearchService:
    """Гибридный поиск с RRF, необязательным реранком и таймингами (REQ-12).

    Зависимости — только порты и ``Settings``: смена провайдера/бэкенда не
    требует правок use case. ``reranker`` может быть ``None`` — тогда поиск
    работает без реранка, даже если ``use_rerank=True``.

    Публичный вход по ТЗ (REQ-12) — :meth:`search`; :meth:`execute` — тонкий
    алиас для совместимости (новый код использует ``search``).
    """

    def __init__(
        self,
        embedding: EmbeddingProvider,
        sparse: SparseEncoder,
        reranker: Reranker | None,
        store: VectorStore,
        settings: Settings,
    ) -> None:
        self._embedding = embedding
        self._sparse = sparse
        self._reranker = reranker
        self._store = store
        self._settings = settings

    # ------------------------------------------------------------------ #
    # Публичный API
    # ------------------------------------------------------------------ #
    def search(
        self,
        query: str,
        filters: RetrievalFilters,
        *,
        top_k: int | None = None,
        prefetch: int | None = None,
        rerank_candidates: int | None = None,
        use_rerank: bool = True,
    ) -> SearchResult:
        """Ищет хиты по запросу в скоупе ``filters`` (REQ-12).

        Args:
            query: поисковый запрос; пустой/whitespace или длиннее
                :data:`MAX_QUERY_CHARS` отвергается до провайдеров.
            filters: скоуп поиска; ``session_id``/``tenant_id``/``space_id``
                обязательны.
            top_k: лимит выдачи; ``None`` — ``Settings.SEARCH_TOP_K``,
                clamp в ``[1, SEARCH_TOP_K_MAX]``. ``inf``/``nan`` не роняют
                запрос (см. :func:`_clamp`).
            prefetch: кандидатов из каждой ветки; ``None`` —
                ``Settings.SEARCH_PREFETCH_LIMIT``, clamp в
                ``[1, SEARCH_PREFETCH_MAX]``.
            rerank_candidates: сколько лучших хитов отдать реранкеру;
                ``None`` — ``Settings.RERANK_CANDIDATES``, clamp в
                ``[1, min(RERANK_CANDIDATES_MAX, SEARCH_TOP_K_MAX * 2)]``.
            use_rerank: ``False`` — реранкер не вызывается, ``score`` =
                ``rrf_score`` (REQ-25).

        Returns:
            :class:`SearchResult` с хитами и фактическими лимитами.
            ``score`` каждого хита конечен; ``nan``/``inf`` в любом из
            компонентов (``dense_score``/``sparse_score``/``rrf_score``/
            ``rerank_score``) приведены к ``0.0``, ``None`` сохранён.

        Raises:
            InvalidQueryError: запрос пуст/не строка/длиннее лимита.
            ConfigurationError: неполный скоуп фильтров, нечисловой лимит,
                реранкер вернул не по одному скору на пассаж или нечисловой
                скор.
        """
        started = time.perf_counter()
        _check_query(query)
        _check_scope(filters)

        actual_top_k = _clamp(
            top_k,
            default=self._settings.SEARCH_TOP_K,
            minimum=1,
            maximum=SEARCH_TOP_K_MAX,
            name="top_k",
        )
        actual_prefetch = _clamp(
            prefetch,
            default=self._settings.SEARCH_PREFETCH_LIMIT,
            minimum=1,
            maximum=SEARCH_PREFETCH_MAX,
            name="prefetch",
        )
        actual_candidates = _clamp(
            rerank_candidates,
            default=self._settings.RERANK_CANDIDATES,
            minimum=1,
            maximum=min(RERANK_CANDIDATES_MAX, SEARCH_TOP_K_MAX * 2),
            name="rerank_candidates",
        )

        # --- 4. query-векторы: только асимметричные методы (A.5.1) ------- #
        mark = time.perf_counter()
        dense = tuple(float(value) for value in self._embedding.embed_query(query))
        after_embedding = time.perf_counter()
        sparse = _as_sparse_vector(self._sparse.encode_query(query))
        after_sparse = time.perf_counter()

        # --- 5. гибридный поиск + клиентский RRF ------------------------- #
        found = tuple(
            self._store.search_hybrid(
                dense,
                sparse,
                filters,
                top_k=actual_prefetch,
                prefetch=actual_prefetch,
                rrf_k=self._settings.RRF_K,
            )
        )
        after_search = time.perf_counter()

        # --- 6-8. отсечение кандидатов, реранк, итоговая сортировка ------ #
        rerank_ms = 0.0
        if use_rerank and found and self._reranker is not None:
            candidates = found[:actual_candidates]
            passages = [_passage(hit.payload) for hit in candidates]
            rerank_started = time.perf_counter()
            scores = self._reranker.rerank(query, passages)
            rerank_ms = (time.perf_counter() - rerank_started) * 1000.0
            if len(scores) != len(passages):
                raise ConfigurationError(
                    f"reranker returned {len(scores)} scores for "
                    f"{len(passages)} passages"
                )
            validated = [
                _finite_score(score, role="rerank_score") for score in scores
            ]
            hits: List[SearchHit] = [
                _sanitize_hit(hit, score=rerank_score, rerank_score=rerank_score)
                for hit, rerank_score in zip(candidates, validated)
            ]
        else:
            hits = [_sanitize_hit(hit, score=_hit_score(hit)) for hit in found]

        hits.sort(key=lambda hit: (-hit.score, hit.chunk_id))
        selected = tuple(hits[:actual_top_k])
        total_ms = (time.perf_counter() - started) * 1000.0

        timings = SearchTimings(
            embedding_ms=(after_embedding - mark) * 1000.0,
            sparse_ms=(after_sparse - after_embedding) * 1000.0,
            search_ms=(after_search - after_sparse) * 1000.0,
            rerank_ms=rerank_ms,
            total_ms=total_ms,
        )
        logger.info(
            "search hits=%d top_k=%d prefetch=%d rerank=%s "
            "query_len=%d total_ms=%.1f",
            len(selected),
            actual_top_k,
            actual_prefetch,
            "on" if use_rerank else "off",
            len(query),
            total_ms,
        )
        return SearchResult(
            query=query,
            hits=selected,
            timings=timings,
            top_k=actual_top_k,
            prefetch=actual_prefetch,
            rerank_candidates=actual_candidates,
            use_rerank=use_rerank,
        )

    def execute(
        self,
        query: str,
        filters: RetrievalFilters,
        *,
        top_k: int | None = None,
        prefetch: int | None = None,
        rerank_candidates: int | None = None,
        use_rerank: bool = True,
    ) -> SearchResult:
        """Алиас :meth:`search` (совместимость с I3-T4-стилем).

        Поведение и контракт полностью совпадают: метод только переадресует
        вызов. Новый код использует :meth:`search` — имя зафиксировано в ТЗ
        (REQ-12).
        """
        return self.search(
            query,
            filters,
            top_k=top_k,
            prefetch=prefetch,
            rerank_candidates=rerank_candidates,
            use_rerank=use_rerank,
        )

