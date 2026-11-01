"""Streamlit-вкладка «Индекс / Поиск» (REQ-14, REQ-16, AC-7).

Вкладка работает **без запущенного API**: логика берётся из composition root
(:func:`rag_parser.api.composition.get_services`) и application-сервисов,
Streamlit — только транспорт отображения.

Слой разделён намеренно:

* **чистые функции** (:func:`list_documents`, :func:`models_rows`,
  :func:`index_document`, :func:`delete_index`, :func:`run_search`) — не
  трогают ``streamlit`` и тестируются без Streamlit-сервера;
* :func:`render_tab` — только виджеты и маппинг доменных ошибок в
  человекочитаемый текст.

Инварианты:

* **иммутабельность (REQ-22):** входные документы/``ModelInfo``/payload не
  мутируются: наружу уходят новые dict-строки, тексты усекаются копией среза;
* **REQ-19:** в UI не выводятся traceback, ``str(exc)`` и текст документа;
  в лог уходят только имя события, класс исключения и роль модели;
* **секреты:** ``HF_TOKEN``/``QDRANT_API_KEY`` (и прочие ENV) в UI не
  отображаются — таблица моделей собирается из ``ModelInfo``/``IndexStats``;
* **отказоустойчивость:** мёртвый Qdrant — это ``connected=False`` в блоке
  моделей, а не падение страницы; ошибки операций показываются по нажатию.

Тяжёлые зависимости (``torch``/``transformers``/``dedoc``) не импортируются
на уровне модуля: маппинг чанков и ``DocumentStore`` подтягиваются лениво
внутри функций (TECH-9, REQ-24).
"""

from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Mapping, Protocol, Sequence
from uuid import UUID

import streamlit as st

from rag_parser.api.composition import PipelineServices, get_services
from rag_parser.core.config import settings as default_settings
from rag_parser.core.errors import (
    InvalidQueryError,
    ModelUnavailableError,
    NoChunksError,
    VectorStoreUnavailableError,
)
from rag_parser.core.ids import canonical_document_id
from rag_parser.core.ports import RetrievalFilters

if TYPE_CHECKING:  # pragma: no cover - только для аннотаций
    from rag_parser.application.dto import IndexResult, SearchResult

__all__ = [
    "IndexTabState",
    "delete_index",
    "index_document",
    "list_documents",
    "models_rows",
    "render_tab",
    "run_search",
    "safe_session_id",
]

logger = logging.getLogger(__name__)

#: Максимальная длина текста хита в таблице выдачи (символы).
HIT_TEXT_PREVIEW: int = 200

#: L-03: предел длины ``session_id`` в текстовом логе и разрешённые символы.
SESSION_LOG_MAX_CHARS: int = 64
_UNSAFE_SESSION_CHARS = re.compile(r"[^A-Za-z0-9_.:@-]")


def safe_session_id(value: Any) -> str:
    """Санитизирует ``session_id`` перед текстовым логированием (L-03).

    ``session_id`` — свободный текст из ``st.text_input``; переводы строк и
    управляющие символы позволяли подделать строку лога (CWE-117). Всё, что
    не входит в безопасный allowlist ``[A-Za-z0-9_.:@-]``, заменяется на
    ``_``, результат обрезается до :data:`SESSION_LOG_MAX_CHARS`. В ACL,
    фильтры и возвращаемые значения уходит исходное значение — функция
    используется только для логов.
    """
    text = value if isinstance(value, str) else str(value)
    return _UNSAFE_SESSION_CHARS.sub("_", text)[:SESSION_LOG_MAX_CHARS]


#: Человекочитаемые тексты ошибок: наружу не уходит ни ``str(exc)``,
#: ни traceback (REQ-19).
_MESSAGES = {
    "no_chunks": "У документа нет чанков",
    "invalid_query": "Некорректный запрос",
    "vector_store": "Qdrant недоступен",
    "not_found": "Документ не найден",
    "services": "Сервисы векторного контура недоступны",
    "unexpected": "Не удалось выполнить операцию",
}


class DocumentSource(Protocol):
    """Минимум ``DocumentStore``, нужный вкладке (только чтение).

    ``snapshot`` — публичный снимок документов (S-1): вкладка не читает
    приватные ``_items``/``_lock`` хранилища.
    """

    def get(self, document_id: str) -> Mapping[str, Any] | None:
        """Документ по id или ``None``."""

    def snapshot(self) -> Sequence[Mapping[str, Any]]:
        """Копия документов в порядке добавления."""


@dataclass(frozen=True)
class IndexTabState:
    """Снимок ввода вкладки (значения виджетов на момент нажатия).

    Отдельный frozen-DTO: рендер не передаёт «сырые» значения Streamlit в
    use case-ы, а фиксирует их в неизменяемом объекте — так состояние можно
    провалидировать и протестировать без Streamlit.
    """

    document_id: str
    filename: str
    session_id: str
    document_version: int
    query: str
    top_k: int
    use_rerank: bool


# --------------------------------------------------------------------------- #
# Источники данных
# --------------------------------------------------------------------------- #
def _default_document_store() -> Any:
    """In-memory ``DocumentStore`` API — лениво, чтобы не тянуть ``dedoc``."""
    from rag_parser.api.dependencies import document_store

    return document_store


def _documents(store: Any) -> tuple[Mapping[str, Any], ...]:
    """Публичный снимок документов хранилища (только чтение, без мутации).

    Используется :meth:`DocumentStore.snapshot` (S-1): приватные ``_items``/
    ``_lock`` не читаются. Тестовые фейки предоставляют тот же метод
    (:class:`DocumentSource`); хранилище без ``snapshot`` даёт пустой список.
    Каждый элемент копируется в новый dict — вызывающий не может изменить
    состояние хранилища.
    """
    snapshot = getattr(store, "snapshot", None)
    if not callable(snapshot):
        return ()
    return tuple(dict(item) for item in snapshot())


def _tenant_scope(services: PipelineServices) -> tuple[str, str]:
    """Tenant/space MVP: единственный источник — ``Settings`` (R-5)."""
    settings = services.settings
    return settings.DEFAULT_TENANT_ID, settings.DEFAULT_SPACE_ID


def _filters(
    services: PipelineServices,
    *,
    session_id: str,
    document_id: str | None = None,
) -> RetrievalFilters:
    """Полный скоуп запроса: session из UI, tenant/space — только ENV.

    L-01: ``document_id`` приводится к канонической dashed-форме — в
    ``DocumentStore`` id лежит как ``uuid4().hex``, а payload/фильтры
    хранилища сравниваются в одной форме. Иначе удаление выбранного
    документа находило 0 точек.
    """
    tenant_id, space_id = _tenant_scope(services)
    return RetrievalFilters.scoped(
        session_id,
        tenant_id,
        space_id,
        document_id=(
            canonical_document_id(document_id)
            if document_id is not None
            else None
        ),
    )


# --------------------------------------------------------------------------- #
# Чистые функции (тестируются без Streamlit-сервера)
# --------------------------------------------------------------------------- #
def list_documents(document_store: Any | None = None) -> list[dict]:
    """Список документов для селекта: ``id``/``filename``/``chunks``.

    Args:
        document_store: хранилище документов; ``None`` — глобальный
            ``DocumentStore`` API.

    Returns:
        Новые dict-строки (по одной на документ) в порядке добавления.
        Документы без ``document_id`` пропускаются: без него индексация
        невозможна.
    """
    store = document_store if document_store is not None else _default_document_store()
    rows: list[dict] = []
    for document in _documents(store):
        document_id = document.get("document_id")
        if not isinstance(document_id, str) or not document_id:
            continue
        chunks = document.get("chunks") or ()
        filename = document.get("filename")
        rows.append(
            {
                "document_id": document_id,
                "filename": str(filename) if filename else "",
                "chunks": len(tuple(chunks)),
            }
        )
    return rows


def _safe_info(role: str, provider: Any) -> Mapping[str, Any]:
    """``ModelInfo`` провайдера без падения вкладки (REQ-16).

    Отказ ``info()`` не должен ронять страницу: строка модели остаётся в
    таблице с ``loaded=False``, а в лог уходит только класс исключения.
    """
    try:
        info = provider.info()
    except Exception as exc:  # noqa: BLE001 - UI boundary, без traceback
        _log_failure("model_info_unavailable", exc, role=role)
        return {
            "role": role,
            "provider": None,
            "model_name": None,
            "revision": None,
            "dimension": None,
            "device": None,
            "dtype": None,
            "max_tokens": None,
            "loaded": False,
        }
    return {
        "role": info.role,
        "provider": info.provider,
        "model_name": info.model_name,
        "revision": info.revision,
        "dimension": info.dimension,
        "device": info.device,
        "dtype": info.dtype,
        "max_tokens": info.max_tokens,
        "loaded": info.loaded,
    }


def _store_status(services: PipelineServices) -> tuple[bool, int | None]:
    """``(connected, points)`` хранилища; отказ — ``(False, 0)``, не исключение.

    Мёртвый Qdrant — статус, а не 5xx (REQ-16): вкладка обязана открыться и
    показать ``connected=False``, оставив кнопки работоспособными.
    """
    try:
        stats = services.store.stats(
            _filters(
                services,
                session_id=services.settings.DEFAULT_SESSION_ID,
            )
        )
    except Exception as exc:  # noqa: BLE001 - отказ хранилища это статус
        _log_failure("vector_store_unavailable", exc)
        return False, 0
    return True, int(stats.points)


def models_rows(services: PipelineServices) -> list[dict]:
    """Таблица блока «Модели» (REQ-16): dense/sparse/rerank + Qdrant.

    Args:
        services: собранный граф сервисов.

    Returns:
        Три новые dict-строки (``dense``/``sparse``/``rerank``) с полями
        ``role``/``provider``/``model_name``/``revision``/``dimension``/
        ``device``/``dtype``/``max_tokens``/``loaded`` и общими для коллекции
        ``points``/``connected``. Входные объекты не мутируются.
    """
    connected, points = _store_status(services)
    providers: Sequence[tuple[str, Any]] = (
        ("dense", services.embedding),
        ("sparse", services.sparse),
        ("rerank", services.reranker),
    )
    rows: list[dict] = []
    for role, provider in providers:
        row = (
            _safe_info(role, provider)
            if provider is not None
            else {
                "role": role,
                "provider": None,
                "model_name": None,
                "revision": None,
                "dimension": None,
                "device": None,
                "dtype": None,
                "max_tokens": None,
                "loaded": False,
            }
        )
        rows.append({**dict(row), "points": points, "connected": connected})
    return rows


def _document_uuid(document_id: str) -> UUID:
    """Приводит id документа к ``UUID`` (маппер и хранилище сравнивают UUID).

    Raises:
        LookupError: строка не является UUID — документ не может быть
            проиндексирован (в UI это предупреждение, а не traceback).
    """
    try:
        return UUID(str(document_id))
    except (AttributeError, TypeError, ValueError) as exc:
        raise LookupError(f"document_id {document_id!r} is not a UUID") from exc


def _architectural_chunks(
    document: Mapping[str, Any],
    *,
    document_uuid: UUID,
    document_version: int,
) -> list[Any]:
    """Чанки документа из ``DocumentStore`` -> архитектурные ``Chunk``.

    Импорты локальные: ``chunk_mapper`` тянет чанкеры (``tiktoken``), а
    вкладка должна импортироваться без них (TECH-9, REQ-24).
    """
    from rag_parser.chunkers.chunk_mapper import map_internal_to_architectural_chunk
    from rag_parser.core.retrieval import chunks_from_dicts

    internal_chunks = chunks_from_dicts(document.get("chunks") or ())
    return [
        map_internal_to_architectural_chunk(
            chunk,
            document_id=document_uuid,
            document_version=document_version,
            sequence=chunk.index,
        )
        for chunk in internal_chunks
    ]


def index_document(
    services: PipelineServices,
    *,
    document_id: str,
    session_id: str,
    document_version: int,
    document_store: Any | None = None,
) -> dict:
    """Индексирует документ из ``DocumentStore`` (REQ-11, REQ-14).

    Args:
        services: граф сервисов (``indexer`` уже собран).
        document_id: id документа в хранилище документов.
        session_id: сессия индексации (скоуп payload и удаления).
        document_version: версия документа; вытесняет прошлые версии в
            этой сессии (REQ-8).
        document_store: хранилище документов; ``None`` — глобальное.

    Returns:
        ``IndexResult`` как dict (``indexed``/``deleted``/``duration_ms``/…).

    Raises:
        LookupError: документ не найден или его id не UUID.
        NoChunksError: у документа нет чанков (UI: ``st.warning``).
        ConfigurationError: неполный скоуп или чанк чужого документа.
        ModelUnavailableError: провайдер не смог посчитать векторы.
        VectorStoreUnavailableError: Qdrant недоступен.
    """
    store = document_store if document_store is not None else _default_document_store()
    document = store.get(document_id)
    if document is None:
        raise LookupError(f"document {document_id!r} not found")
    document_uuid = _document_uuid(document_id)
    chunks = _architectural_chunks(
        document,
        document_uuid=document_uuid,
        document_version=document_version,
    )
    if not chunks:
        raise NoChunksError(f"document {document_id!r} has no chunks")
    result: IndexResult = services.indexer.execute(
        document_id=canonical_document_id(document_uuid),
        chunks=chunks,
        session_id=session_id,
        filename=str(document.get("filename") or ""),
        mime_type=document.get("mime_type"),
        document_version=document_version,
    )
    # REQ-19: только счётчики и идентификаторы — ни текста, ни имени файла.
    # L-03: session_id в логе санитизирован (без переводов строк).
    logger.info(
        "index_tab_indexed document_id=%s session_id=%s version=%s "
        "indexed=%d deleted=%d duration_ms=%.1f",
        document_id,
        safe_session_id(session_id),
        document_version,
        result.indexed,
        result.deleted,
        result.duration_ms,
    )
    return asdict(result)


def delete_index(
    services: PipelineServices,
    *,
    session_id: str,
    document_id: str | None,
) -> dict:
    """Удаляет точки документа или всей сессии (REQ-14).

    Args:
        services: граф сервисов.
        session_id: сессия; обязательна и входит в скоуп фильтра.
        document_id: ``None`` — очистить всю сессию, иначе только точки
            этого документа (все версии).

    Returns:
        dict с ``deleted`` (сколько удалено) и ``points`` (сколько осталось
        в сессии после удаления).
    """
    filters = _filters(services, session_id=session_id, document_id=document_id)
    deleted = services.store.delete(filters)
    remaining = services.store.stats(
        _filters(services, session_id=session_id)
    ).points
    logger.info(
        "index_tab_delete session_id=%s document_id=%s deleted=%d points=%d",
        safe_session_id(session_id),
        document_id if document_id is not None else "*",
        deleted,
        remaining,
    )
    return {
        "session_id": session_id,
        "document_id": document_id,
        "deleted": int(deleted),
        "points": int(remaining),
    }


def _hit_row(hit: Any) -> dict:
    """Строка выдачи: компонентные скоры + усечённый текст (REQ-14).

    Текст — новый срез (``HIT_TEXT_PREVIEW``), payload не мутируется.
    """
    text = hit.payload.get("text")
    preview = text[:HIT_TEXT_PREVIEW] if isinstance(text, str) else ""
    return {
        "chunk_id": hit.chunk_id,
        "score": hit.score,
        "dense": hit.dense_score,
        "sparse": hit.sparse_score,
        "rrf": hit.rrf_score,
        "rerank": hit.rerank_score,
        "text": preview,
    }


def run_search(
    services: PipelineServices,
    *,
    query: str,
    session_id: str,
    document_id: str | None,
    top_k: int,
    use_rerank: bool,
) -> dict:
    """Гибридный поиск через ``SearchService`` (REQ-12, REQ-14).

    Args:
        services: граф сервисов (``searcher`` уже собран).
        query: запрос; пустой отвергается до провайдеров.
        session_id: сессия поиска.
        document_id: ограничить выдачу документом или ``None``.
        top_k: лимит выдачи (clamp в use case, R-4).
        use_rerank: вызывать ли реранкер (REQ-25).

    Returns:
        dict с ``query``/``hits``/``timings`` и фактическими лимитами.
        ``hits`` отсортированы по ``score`` по убыванию (инвариант use case).

    Raises:
        InvalidQueryError: запрос пуст/не строка/длиннее лимита.
        ConfigurationError: неполный скоуп или неверный лимит.
        ModelUnavailableError: провайдер недоступен.
        VectorStoreUnavailableError: Qdrant недоступен.
    """
    result: SearchResult = services.searcher.search(
        query,
        _filters(services, session_id=session_id, document_id=document_id),
        top_k=top_k,
        use_rerank=use_rerank,
    )
    payload = asdict(result)
    payload["hits"] = [_hit_row(hit) for hit in result.hits]
    # REQ-19: ни текст запроса, ни текст документа в лог не попадают.
    logger.info(
        "index_tab_search session_id=%s document_id=%s hits=%d top_k=%d "
        "rerank=%s query_len=%d total_ms=%.1f",
        safe_session_id(session_id),
        document_id if document_id is not None else "*",
        len(result.hits),
        result.top_k,
        "on" if result.use_rerank else "off",
        len(result.query),
        result.timings.total_ms,
    )
    return payload


# --------------------------------------------------------------------------- #
# Рендер (только Streamlit-виджеты)
# --------------------------------------------------------------------------- #
def _log_failure(event: str, exc: BaseException, **fields: Any) -> None:
    """Пишет отказ в лог без ``str(exc)`` и без текста документа (REQ-19)."""
    details = " ".join(f"{name}={value}" for name, value in fields.items())
    suffix = f" {details}" if details else ""
    logger.warning("%s error_class=%s%s", event, type(exc).__name__, suffix)


def _report_error(exc: BaseException) -> None:
    """Маппинг доменной ошибки в человекочитаемый виджет (без traceback)."""
    if isinstance(exc, NoChunksError):
        _log_failure("index_tab_no_chunks", exc)
        st.warning(_MESSAGES["no_chunks"])
    elif isinstance(exc, InvalidQueryError):
        _log_failure("index_tab_invalid_query", exc)
        st.warning(_MESSAGES["invalid_query"])
    elif isinstance(exc, ModelUnavailableError):
        role = getattr(exc, "role", None) or "unknown"
        _log_failure("index_tab_model_unavailable", exc, role=role)
        st.error(f"Модель недоступна: {role}")
    elif isinstance(exc, VectorStoreUnavailableError):
        _log_failure("index_tab_vector_store_unavailable", exc)
        st.error(_MESSAGES["vector_store"])
    elif isinstance(exc, LookupError):
        _log_failure("index_tab_document_not_found", exc)
        st.warning(_MESSAGES["not_found"])
    else:
        _log_failure("index_tab_unexpected", exc)
        st.error(_MESSAGES["unexpected"])


def _resolve_services(services: PipelineServices | None) -> PipelineServices | None:
    """Граф сервисов для вкладки; сборка без API, отказ — ``None``."""
    if services is not None:
        return services
    try:
        return get_services()
    except Exception as exc:  # noqa: BLE001 - UI boundary, без traceback
        _log_failure("index_tab_services_unavailable", exc)
        return None


def _render_models(services: PipelineServices) -> None:
    """Блок 1: таблица моделей и статус хранилища (REQ-16)."""
    rows = models_rows(services)
    st.markdown("**Модели и хранилище**")
    st.dataframe(rows, use_container_width=True)
    if not rows or not rows[0]["connected"]:
        st.warning("Qdrant недоступен: индексация и поиск вернут ошибку")


def _document_labels(documents: Sequence[Mapping[str, Any]]) -> list[str]:
    """Подписи селекта: имя файла, короткий id и число чанков."""
    return [
        f"{document['filename'] or 'без имени'} · "
        f"{document['document_id'][:8]} · чанков: {document['chunks']}"
        for document in documents
    ]


def _render_index(
    services: PipelineServices,
    *,
    documents: Sequence[Mapping[str, Any]],
    session_id: str,
) -> None:
    """Блок 2: индексация и очистка индекса."""
    st.markdown("**Индекс**")
    selected_id: str | None = None
    if documents:
        labels = _document_labels(documents)
        choice = st.selectbox(
            "Документ",
            options=list(range(len(labels))),
            format_func=lambda index: labels[index],
            key="index_document_select",
        )
        selected_id = str(documents[choice]["document_id"])
    else:
        st.info(
            "Нет загруженных документов: разберите файл через API "
            "(POST /api/parse) или на этой странице"
        )
    document_version = int(
        st.number_input(
            "document_version",
            min_value=1,
            max_value=10_000,
            value=1,
            step=1,
            key="index_document_version",
        )
    )
    if st.button(
        "Индексировать",
        type="primary",
        disabled=selected_id is None,
        key="index_run",
    ):
        try:
            result = index_document(
                services,
                document_id=str(selected_id),
                session_id=session_id,
                document_version=document_version,
            )
        except Exception as exc:  # noqa: BLE001 - UI boundary
            _report_error(exc)
        else:
            st.success(
                f"Индексировано: {result['indexed']}, "
                f"удалено: {result['deleted']}, "
                f"{result['duration_ms']:.0f} мс"
            )

    st.markdown("**Очистка индекса**")
    confirm = st.checkbox(
        "Подтверждаю удаление точек",
        key="index_delete_confirm",
    )
    only_document = st.checkbox(
        "Только выбранный документ",
        value=True,
        disabled=selected_id is None,
        key="index_delete_only_document",
    )
    if st.button("Очистить индекс", disabled=not confirm, key="index_delete"):
        target = selected_id if only_document else None
        try:
            result = delete_index(
                services,
                session_id=session_id,
                document_id=target,
            )
        except Exception as exc:  # noqa: BLE001 - UI boundary
            _report_error(exc)
        else:
            st.success(
                f"Удалено точек: {result['deleted']}, "
                f"осталось в сессии: {result['points']}"
            )


def _render_search(
    services: PipelineServices,
    *,
    documents: Sequence[Mapping[str, Any]],
    session_id: str,
) -> None:
    """Блок 3: поиск с реранком и таблицей выдачи."""
    st.markdown("**Поиск**")
    query = st.text_input("Запрос", key="search_query")
    top_k = int(
        st.number_input(
            "top_k",
            min_value=1,
            max_value=100,
            value=int(default_settings.SEARCH_TOP_K),
            step=1,
            key="search_top_k",
        )
    )
    use_rerank = st.checkbox("Реранк", value=True, key="search_use_rerank")
    only_document = st.checkbox(
        "Только выбранный документ",
        value=False,
        disabled=not documents,
        key="search_only_document",
    )
    document_id: str | None = None
    if only_document and documents:
        labels = _document_labels(documents)
        choice = st.selectbox(
            "Документ для поиска",
            options=list(range(len(labels))),
            format_func=lambda index: labels[index],
            key="search_document_select",
        )
        document_id = str(documents[choice]["document_id"])
    if st.button("Искать", type="primary", key="search_run"):
        try:
            result = run_search(
                services,
                query=query,
                session_id=session_id,
                document_id=document_id,
                top_k=top_k,
                use_rerank=use_rerank,
            )
        except Exception as exc:  # noqa: BLE001 - UI boundary
            _report_error(exc)
        else:
            hits = result["hits"]
            if hits:
                st.dataframe(hits, use_container_width=True)
            else:
                st.info("Ничего не найдено")
            timings = result["timings"]
            st.caption(
                f"embedding {timings['embedding_ms']:.1f} / "
                f"sparse {timings['sparse_ms']:.1f} / "
                f"search {timings['search_ms']:.1f} / "
                f"rerank {timings['rerank_ms']:.1f} / "
                f"total {timings['total_ms']:.1f} мс"
            )


def render_tab(services: PipelineServices | None = None) -> None:
    """Рендерит вкладку «Индекс / Поиск» (REQ-14).

    Args:
        services: готовый граф сервисов (тесты/встраивание); ``None`` —
        собирается ``get_services()`` из composition root, без запущенного
        API. Отказ сборки — ``st.error`` без traceback.
    """
    st.subheader("Индекс / Поиск")
    active = _resolve_services(services)
    if active is None:
        st.error(_MESSAGES["services"])
        return
    _render_models(active)
    st.divider()
    session_id = st.text_input(
        "session_id",
        value=str(default_settings.DEFAULT_SESSION_ID),
        key="index_session_id",
    )
    if not session_id.strip():
        st.warning("Укажите session_id: он определяет скоуп индекса и поиска")
        return
    documents = list_documents()
    _render_index(active, documents=documents, session_id=session_id)
    st.divider()
    _render_search(active, documents=documents, session_id=session_id)
