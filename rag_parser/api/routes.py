import logging
import time
from dataclasses import replace
from typing import List, Optional
from urllib.parse import quote
from uuid import UUID

import orjson
from fastapi import (
    APIRouter,
    Body,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
)
from fastapi.responses import Response
from pydantic import ValidationError

from rag_parser.api.composition import PipelineServices, get_services
from rag_parser.api.dependencies import (
    document_store,
    get_chunker,
    get_parser,
    save_upload,
    supported_extensions,
    validate_upload,
)
from rag_parser.api.errors import (
    _INVALID_PARAMS_DETAIL,
    api_error,
    vector_store_errors,
)
from rag_parser.api.observability import (
    STARTED_KEY,
    elapsed_ms,
    log_event,
    remember,
    request_fields,
)
from rag_parser.api.schemas import (
    ArchitecturalChunkResponse,
    ChunkingType,
    ChunkResponse,
    DeleteResponse,
    ErrorResponse,
    HealthResponse,
    INDEX_QUERY_MAX_CHARS,
    IndexRequest,
    IndexResponse,
    ModelInfoResponse,
    ModelsResponse,
    ParseResponse,
    SESSION_ID_MAX_CHARS,
    SearchRequest,
    SearchResponse,
    TreeNode,
    VectorStoreStatus,
)
from rag_parser.core.config import settings
from rag_parser.core.errors import (
    InvalidQueryError,
    NoChunksError,
    VectorStoreUnavailableError,
)
from rag_parser.core.ids import canonical_document_id
from rag_parser.core.interfaces import (
    DocumentError,
    DocumentParseError,
    FileTooLargeError,
    ParseResult,
    UnsupportedFormatError,
)
from rag_parser.core.ports import ModelInfo, RetrievalFilters

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["documents"])


def _error(status_code: int, message: str, error: str) -> HTTPException:
    return HTTPException(
        status_code=status_code,
        detail=message,
        headers={"X-Error-Type": error},
    )


def _chunking_params(
    chunk_size: Optional[int],
    overlap: Optional[int],
    threshold: Optional[float],
) -> dict:
    """Resolves and validates the chunking parameters of /api/parse.

    Параметров заголовков здесь нет намеренно: с версии 2.1 распознавание
    заголовков детерминированное (7 жёстких правил в
    ``parsers.header_promoter``), настраивать его порогом нельзя и не нужно.
    """
    chunk_size = settings.DEFAULT_CHUNK_SIZE if chunk_size is None else chunk_size
    overlap = settings.DEFAULT_OVERLAP if overlap is None else overlap
    threshold = settings.SEMANTIC_THRESHOLD if threshold is None else threshold

    if overlap >= chunk_size:
        raise _error(400, "overlap must be smaller than chunk_size", "invalid_params")
    if chunk_size < 100 or chunk_size > 2000:
        raise _error(
            400, "chunk_size must be between 100 and 2000", "invalid_params"
        )
    if overlap < 0 or overlap > 500:
        raise _error(400, "overlap must be between 0 and 500", "invalid_params")
    if not 0.0 < threshold < 1.0:
        raise _error(
            400, "threshold must be strictly between 0 and 1", "invalid_params"
        )
    return {
        "chunk_size": chunk_size,
        "overlap": overlap,
        "threshold": threshold,
    }


def _result_to_response(
    result: ParseResult,
    architectural_chunks: Optional[list] = None,
) -> ParseResponse:
    chunks = None
    if result.chunks is not None:
        chunks = [
            ChunkResponse(
                index=chunk.index,
                text=chunk.text,
                tokens=chunk.tokens,
                source=chunk.source,
                metadata=chunk.metadata,
                text_for_embedding=chunk.text_for_embedding,
                breadcrumb=chunk.breadcrumb,
                parent_id=chunk.parent_id,
                chunk_order=chunk.chunk_order,
            )
            for chunk in result.chunks
        ]
    # Архитектурные чанки BEAR (опционально). ``architectural_chunks`` —
    # список ``entities.Chunk`` (dataclass), построенный в ``parse_document``
    # через ``chunker.chunk_architectural``. Старое поле ``chunks`` не
    # трогается — фронтенд, читающий его, продолжает работать.
    arch_response: Optional[List[ArchitecturalChunkResponse]] = None
    if architectural_chunks:
        arch_response = [
            ArchitecturalChunkResponse(
                id=str(chunk.id),
                document_id=str(chunk.document_id),
                document_version=chunk.document_version,
                sequence=chunk.sequence,
                text=chunk.text,
                token_count=chunk.token_count,
                text_for_embedding=chunk.text_for_embedding,
                metadata=chunk.metadata,
            )
            for chunk in architectural_chunks
        ]
    metadata = dict(result.metadata)
    tree = None
    if result.tree is not None:
        from rag_parser.parsers.dedoc_tree import truncate

        tree = TreeNode(**truncate(result.tree, settings.TREE_TEXT_PREVIEW_LEN).to_dict())
    return ParseResponse(
        document_id=result.document_id,
        filename=result.filename,
        format=result.format,
        pages=metadata.get("pages"),
        markdown=result.markdown,
        chunks=chunks,
        architectural_chunks=arch_response,
        tree=tree,
        metadata=metadata,
    )


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(status="ok")


@router.get("/formats")
async def formats() -> dict:
    return {
        "supported_extensions": supported_extensions(),
        "max_file_size_mb": settings.MAX_FILE_SIZE_MB,
        "chunking_types": [item.value for item in ChunkingType],
    }


@router.post(
    "/parse",
    response_model=ParseResponse,
    responses={
        400: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    },
)
async def parse_document(
    file: UploadFile = File(...),
    chunking_type: ChunkingType = Form(ChunkingType.NONE),
    chunk_size: Optional[int] = Form(None),
    overlap: Optional[int] = Form(None),
    threshold: Optional[float] = Form(None),
) -> ParseResponse:
    started = time.perf_counter()
    filename = file.filename or ""

    chunking = _chunking_params(chunk_size, overlap, threshold)
    chunk_size = chunking["chunk_size"]
    overlap = chunking["overlap"]
    threshold = chunking["threshold"]

    data = await file.read()
    if len(data) > settings.max_file_size_bytes:
        raise _error(
            413,
            f"File exceeds limit of {settings.MAX_FILE_SIZE_MB} MB",
            "file_too_large",
        )

    try:
        validate_upload(filename, data)
        parser = get_parser(filename)
    except UnsupportedFormatError as exc:
        raise _error(422, exc.message, "unsupported_format") from exc
    except FileTooLargeError as exc:
        raise _error(413, exc.message, "file_too_large") from exc
    except DocumentError as exc:
        raise _error(400, exc.message, "invalid_file") from exc

    temp_path = save_upload(filename, data)
    try:
        result = parser.parse(temp_path)
        result.filename = filename
        chunker = get_chunker(
            ChunkingType(chunking_type),
            chunk_size,
            overlap,
            source=filename,
            threshold=threshold,
        )
        if chunker is not None:
            from rag_parser.chunkers.hybrid import HybridRagChunker

            if isinstance(chunker, HybridRagChunker) and result.tree is not None:
                result.chunks = chunker.chunk(
                    result.markdown,
                    {"source": filename, "format": result.format},
                    tree=result.tree,
                )
            else:
                result.chunks = chunker.chunk(
                    result.markdown, {"source": filename, "format": result.format}
                )
    except UnsupportedFormatError as exc:
        raise _error(422, exc.message, "unsupported_format") from exc
    except DocumentParseError as exc:
        raise _error(400, exc.message, "parse_error") from exc
    except ValueError as exc:
        raise _error(400, str(exc), "invalid_params") from exc
    except Exception as exc:  # noqa: BLE001 - last resort guard
        # L-04: тело без str(exc) — текст исключения парсера может содержать
        # пути и фрагменты документа. В лог уходит только класс ошибки.
        logger.error("parse_failed error_class=%s", type(exc).__name__)
        raise _error(500, "Parsing failed", "internal_error") from exc
    finally:
        temp_path.unlink(missing_ok=True)

    # Архитектурные чанки BEAR: маппим ParseResult -> ParsedDocument и
    # прогоняем через chunk_architectural (новый метод, не ломает старый
    # .chunk()). document_version=1 — версионирования в репозитории пока
    # нет. Ошибки маппинга НЕ роняют endpoint: architectural_chunks —
    # опциональное обогащение, старое поле chunks уже построено выше.
    architectural_chunks = None
    if chunker is not None:
        try:
            from rag_parser.parsers.result_mapper import (
                map_parse_result_to_parsed_document,
            )

            parsed_document = map_parse_result_to_parsed_document(result)
            architectural_chunks = chunker.chunk_architectural(
                parsed_document, document_version=1
            )
        except Exception as exc:  # noqa: BLE001 - enrichment is optional
            logger.warning(
                "architectural_chunks_failed file=%s err=%s", filename, exc
            )

    response = _result_to_response(result, architectural_chunks)
    from rag_parser.parsers.dedoc_tree import truncate as _truncate

    stored_tree = (
        _truncate(result.tree, settings.TREE_TEXT_PREVIEW_LEN).to_dict()
        if result.tree is not None
        else None
    )
    document_store.add(
        {
            "document_id": result.document_id,
            "filename": result.filename,
            "format": result.format,
            "markdown": result.markdown,
            "metadata": result.metadata,
            "chunks": [chunk.to_dict() for chunk in result.chunks or []],
            "tree": stored_tree,
        }
    )
    logger.info(
        "parsed %s format=%s chunks=%d chars=%d elapsed=%.3fs",
        filename,
        result.format,
        len(result.chunks or []),
        len(result.markdown),
        time.perf_counter() - started,
    )
    return response


@router.get(
    "/parse/{document_id}/parents",
    response_model=List[ChunkResponse],
    responses={400: {"model": ErrorResponse}, 404: {"model": ErrorResponse}},
)
async def get_parent_group(
    document_id: str,
    index: int = Query(..., ge=0, description="Индекс найденного чанка"),
) -> List[ChunkResponse]:
    """Child-Parent выдача: разворачивает найденный чанк в его раздел.

    ТЗ 3.4: если у чанка есть ``parent_id``, возвращаются ВСЕ чанки этого
    родителя по возрастанию ``chunk_order``; если ``parent_id is None`` —
    только сам найденный чанк.
    """
    from rag_parser.core.retrieval import chunks_from_dicts, expand_to_parents

    document = document_store.get(document_id)
    if document is None:
        raise _error(404, f"Document {document_id} not found", "not_found")

    chunks = chunks_from_dicts(document.get("chunks") or [])
    if index >= len(chunks):
        raise _error(
            400,
            f"index {index} out of range: document has {len(chunks)} chunks",
            "index_out_of_range",
        )

    group = expand_to_parents(chunks, index)
    return [
        ChunkResponse(
            index=chunk.index,
            text=chunk.text,
            tokens=chunk.tokens,
            source=chunk.source,
            metadata=chunk.metadata,
            text_for_embedding=chunk.text_for_embedding,
            breadcrumb=chunk.breadcrumb,
            parent_id=chunk.parent_id,
            chunk_order=chunk.chunk_order,
        )
        for chunk in group
    ]


@router.get(
    "/parse/{document_id}/download",
    responses={200: {"content": {"application/octet-stream": {}}}, 404: {}},
)
async def download_document(
    document_id: str,
    format: str = Query("md", pattern="^(md|json|tree)$"),
) -> Response:
    document = document_store.get(document_id)
    if document is None:
        raise _error(404, f"Document {document_id} not found", "not_found")

    if format == "json":
        payload = orjson.dumps(
            {
                "document_id": document["document_id"],
                "filename": document["filename"],
                "format": document["format"],
                "markdown": document["markdown"],
                "metadata": document["metadata"],
                "chunks": document["chunks"],
                "tree": document.get("tree"),
            },
            option=orjson.OPT_INDENT_2,
        )
        return Response(
            content=payload,
            media_type="application/json",
            headers={
                "Content-Disposition": (
                    f"attachment; filename*=UTF-8''{quote(document['filename'])}.json"
                )
            },
        )

    if format == "tree":
        payload = orjson.dumps(
            document.get("tree") or {},
            option=orjson.OPT_INDENT_2,
        )
        return Response(
            content=payload,
            media_type="application/json",
            headers={
                "Content-Disposition": (
                    f"attachment; filename*=UTF-8''{quote(document['filename'])}.tree.json"
                )
            },
        )

    return Response(
        content=document["markdown"],
        media_type="text/markdown; charset=utf-8",
        headers={
            "Content-Disposition": (
                f"attachment; filename*=UTF-8''{quote(document['filename'])}.md"
            )
        },
    )


# --------------------------------------------------------------------------- #
# Векторный контур: index / search / models / delete (A.8, REQ-13/16/17)
# --------------------------------------------------------------------------- #

#: Query-параметр сессии для роутов векторного контура. Значение входит в
#: скоуп payload и не может быть пустым/длиннее лимита схемы.
_SESSION_QUERY = Query(
    default=settings.DEFAULT_SESSION_ID,
    min_length=1,
    max_length=SESSION_ID_MAX_CHARS,
    pattern=r"\S",
    description="Сессия пользователя (скоуп выдачи/записи, R-5)",
)


def _document_uuid(document_id: str) -> UUID:
    """Приводит id документа из пути к ``UUID`` (A.8).

    Raises:
        ApiError: строка не является UUID — 400 ``invalid_document_id``.
            Проверка стоит до обращения к ``document_store``/хранилищу,
            поэтому мусорный путь не даёт 500.
    """
    try:
        return UUID(document_id)
    except (AttributeError, TypeError, ValueError) as exc:
        raise api_error(
            400,
            "invalid_document_id",
            "document_id must be a valid UUID",
        ) from exc


def _find_document(document_id: str, document_uuid: UUID) -> Optional[dict]:
    """Документ из ``document_store`` по hex и dashed-форме UUID (D-07).

    ``POST /api/parse`` кладёт документ под ``uuid4().hex`` (32 hex), а путь
    ``/api/index/{document_id}`` принимает канонический dashed-UUID. Поэтому
    сначала ищется точное совпадение с путём, затем — hex-форма (и наоборот
    для клиента, передавшего hex). Сторидж не мутируется.
    """
    document = document_store.get(document_id)
    if document is None:
        document = document_store.get(document_uuid.hex)
    if document is None:
        document = document_store.get(str(document_uuid))
    return document


def _scope(session_id: str, *, document_id: Optional[str] = None) -> RetrievalFilters:
    """Полный скоуп запроса: session из запроса, tenant/space — только ENV.

    R-5/L-04: значения tenant/space не читаются из тела и payload чанка —
    их единственный источник здесь ``settings.DEFAULT_TENANT_ID`` /
    ``settings.DEFAULT_SPACE_ID``.
    """
    return RetrievalFilters.scoped(
        session_id,
        settings.DEFAULT_TENANT_ID,
        settings.DEFAULT_SPACE_ID,
        document_id=document_id,
    )


def _parse_search_request(
    http_request: Request, body: dict = Body(...)
) -> SearchRequest:
    """Разбирает тело ``POST /api/search`` с кодами ошибок A.8.

    Pydantic-валидация сама по себе даёт ``invalid_params``. Для ошибок
    именно поля ``query`` (пусто/длиннее ``INDEX_QUERY_MAX_CHARS``) контракт
    A.8 требует ``invalid_query``; прочие ошибки тела (лишнее поле, границы
    ``top_k``) остаются ``invalid_params``. Роут получает уже готовую схему,
    поэтому не содержит ``try/except`` вокруг доменных ошибок.

    Для REQ-19 в ``request.state`` сохраняются только безопасные поля
    (``session_id``/``document_id`` и метка времени): текст запроса в
    контекст ошибки не попадает, но ``search_failed`` получает сессию и
    ``duration_ms``.
    """
    safe_fields = {STARTED_KEY: time.perf_counter()}
    if isinstance(body, dict):
        raw_session = body.get("session_id")
        raw_document = body.get("document_id")
        if isinstance(raw_session, str) and raw_session:
            safe_fields["session_id"] = raw_session
        if isinstance(raw_document, str) and raw_document:
            safe_fields["document_id"] = raw_document
    remember(http_request, **safe_fields)
    try:
        return SearchRequest.model_validate(body)
    except ValidationError as exc:
        errors = exc.errors()
        only_query = bool(errors) and all(
            isinstance(error.get("loc"), tuple)
            and error["loc"]
            and error["loc"][0] == "query"
            for error in errors
        )
        if only_query:
            raise InvalidQueryError(
                f"query must be between 1 and {INDEX_QUERY_MAX_CHARS} characters"
            ) from exc
        raise api_error(
            400, "invalid_params", _INVALID_PARAMS_DETAIL
        ) from exc


def _model_info_response(info: ModelInfo) -> ModelInfoResponse:
    """``ModelInfo`` (ports) -> схема A.8 без ручного перекладывания в роуте."""
    return ModelInfoResponse(
        role=info.role,
        provider=info.provider,
        model_name=info.model_name,
        revision=info.revision,
        dimension=info.dimension,
        device=info.device,
        dtype=info.dtype,
        max_tokens=info.max_tokens,
        loaded=info.loaded,
    )


def _store_status(stats) -> VectorStoreStatus:
    """``IndexStats`` -> статус подключённого хранилища (REQ-16)."""
    return VectorStoreStatus(
        collection=stats.collection,
        connected=True,
        points=stats.points,
        dimension=stats.dimension,
        sparse=stats.sparse,
        distance=stats.distance,
        error=None,
    )


def _disconnected_status(error: str) -> VectorStoreStatus:
    """Статус недоступного хранилища: это статус, а не 5xx (REQ-16)."""
    return VectorStoreStatus(
        collection=settings.QDRANT_COLLECTION,
        connected=False,
        points=0,
        dimension=None,
        sparse=None,
        distance=None,
        error=error,
    )


@router.post(
    "/index/{document_id}",
    response_model=IndexResponse,
    responses={
        400: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
)
async def index_document(
    document_id: str,
    http_request: Request,
    body: Optional[IndexRequest] = Body(default=None),
    services: PipelineServices = Depends(get_services),
) -> IndexResponse:
    """Индексирует ранее загруженный документ (A.8, REQ-13).

    Документ берётся из ``document_store`` (его наполняет ``POST /api/parse``),
    чанки восстанавливаются из ``chunk.to_dict()`` и маппятся в архитектурные
    ``Chunk`` с сохранением порядка. Скоуп записи — только ``session_id`` из
    тела + tenant/space из ENV (R-5).

    События REQ-19: ``index_started`` — после проверки 404 и до сервиса,
    ``index_finished`` — после ответа. Текст чанков и имя файла в лог не
    попадают: событие получает только количество чанков.
    """
    from rag_parser.chunkers.chunk_mapper import (
        map_internal_to_architectural_chunk,
    )
    from rag_parser.core.retrieval import chunks_from_dicts

    started = time.perf_counter()
    request = body if body is not None else IndexRequest()
    document_uuid = _document_uuid(document_id)
    document = _find_document(document_id, document_uuid)
    if document is None:
        raise api_error(
            404,
            "not_found",
            f"Document {document_id} not found",
        )
    # Контекст ошибок (index_failed) — только безопасные поля; метка времени
    # нужна обработчику для duration_ms. 404 выше сюда не доходит.
    remember(
        http_request,
        document_id=document_id,
        session_id=request.session_id,
        **{STARTED_KEY: started},
    )

    internal_chunks = chunks_from_dicts(document.get("chunks") or [])
    if not internal_chunks:
        raise NoChunksError(f"document {document_id!r} has no chunks")

    architectural_chunks = [
        map_internal_to_architectural_chunk(
            chunk,
            document_id=document_uuid,
            document_version=request.document_version,
            sequence=chunk.index,
        )
        for chunk in internal_chunks
    ]
    log_event(
        "index_started",
        **request_fields(http_request, chunks=len(architectural_chunks)),
    )
    # Строка документа в payload/сравнении — каноническая dashed-форма UUID
    # (L-01): путь может прийти как 32-hex (BaseParser), а маппер, payload и
    # фильтры хранилища сравнивают одну форму.
    with vector_store_errors():
        result = services.indexer.execute(
            document_id=canonical_document_id(document_uuid),
            chunks=architectural_chunks,
            session_id=request.session_id,
            filename=document.get("filename") or "",
            mime_type=document.get("mime_type"),
            document_version=request.document_version,
        )
    # A.8: в ответе document_id — строка ровно как в пути.
    response = IndexResponse.from_result(replace(result, document_id=document_id))
    log_event(
        "index_finished",
        **request_fields(
            http_request,
            indexed=result.indexed,
            deleted=result.deleted,
            embedded_batches=result.embedded_batches,
            sparse_batches=result.sparse_batches,
            duration_ms=elapsed_ms(http_request),
        ),
    )
    return response


@router.post(
    "/search",
    response_model=SearchResponse,
    responses={
        400: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
)
async def search_documents(
    request: SearchRequest = Depends(_parse_search_request),
    services: PipelineServices = Depends(get_services),
) -> SearchResponse:
    """Гибридный поиск в скоупе сессии (A.8, REQ-13).

    Скоуп: ``session_id`` из тела запроса, tenant/space — из ENV (R-5).
    Доменные ошибки (``InvalidQueryError``/``VectorStoreUnavailableError``/
    ``ModelUnavailableError``) не ловятся здесь — их мапит
    :mod:`rag_parser.api.errors`.

    События REQ-19: ``search_started`` до сервиса и ``search_finished`` с
    покомпонентными таймингами после успеха. Текст запроса в лог не идёт.
    """
    # Тело валидирует document_id как UUID (D-05), хранилище сравнивает строки:
    # в фильтр и событие идёт каноническая dashed-форма (L-01).
    document_id = (
        canonical_document_id(request.document_id)
        if request.document_id is not None
        else None
    )
    log_event(
        "search_started",
        session_id=request.session_id,
        document_id=document_id,
        top_k=request.top_k,
        prefetch=request.prefetch,
        use_rerank=request.rerank,
    )
    filters = _scope(
        request.session_id,
        document_id=document_id,
    )
    with vector_store_errors():
        result = services.searcher.execute(
            request.query,
            filters,
            top_k=request.top_k,
            prefetch=request.prefetch,
            use_rerank=request.rerank,
        )
    timings = result.timings
    log_event(
        "search_finished",
        session_id=request.session_id,
        hits=len(result.hits),
        embedding_ms=timings.embedding_ms,
        sparse_ms=timings.sparse_ms,
        search_ms=timings.search_ms,
        rerank_ms=timings.rerank_ms,
        total_ms=timings.total_ms,
    )
    # Текст хитов усекается до TREE_TEXT_PREVIEW_LEN внутри схемы (A.8).
    return SearchResponse.from_result(result)


@router.get("/models", response_model=ModelsResponse)
async def models(
    session_id: str = _SESSION_QUERY,
    services: PipelineServices = Depends(get_services),
) -> ModelsResponse:
    """Метаданные моделей и статус хранилища (A.8, REQ-16).

    Веса не загружаются: вызывается только ``info()`` провайдеров. Отказ
    хранилища — это статус (``connected=false``, HTTP 200), а не 5xx.
    """
    filters = _scope(session_id)
    try:
        stats = services.store.stats(filters)
    except (VectorStoreUnavailableError, RuntimeError) as exc:
        # REQ-19: недоступность хранилища — событие, а не 5xx. В поля идут
        # только имя коллекции и класс исключения (ни URL, ни ключа).
        log_event(
            "qdrant_unavailable",
            collection=settings.QDRANT_COLLECTION,
            error_class=type(exc).__name__,
        )
        # В тело уходит только класс исключения: URL/ключ/str(exc) — нет.
        failed = _disconnected_status(type(exc).__name__)
        vector_store_status = failed
        index_status = failed
    else:
        connected = _store_status(stats)
        vector_store_status = connected
        index_status = connected

    rerank_info = (
        _model_info_response(services.reranker.info())
        if services.reranker is not None
        else None
    )
    return ModelsResponse(
        embedding=_model_info_response(services.embedding.info()),
        sparse=_model_info_response(services.sparse.info()),
        rerank=rerank_info,
        vector_store=vector_store_status,
        index=index_status,
    )


@router.delete("/index/{document_id}", response_model=DeleteResponse)
async def delete_document(
    document_id: str,
    session_id: str = _SESSION_QUERY,
    services: PipelineServices = Depends(get_services),
) -> DeleteResponse:
    """Удаляет точки документа в скоупе сессии (A.8).

    ``document_id`` берётся **только** из пути; ``session_id`` — из запроса,
    tenant/space — из ENV (R-5). Чужая сессия не затрагивает точки исходной.
    Неизвестный в этом скоупе документ (0 точек) → 404 ``not_found`` (REQ-13):
    идемпотентным остаётся только ``DELETE /api/index`` (вся сессия).
    """
    document_uuid = _document_uuid(document_id)
    filters = _scope(
        session_id, document_id=canonical_document_id(document_uuid)
    )
    with vector_store_errors():
        points = services.store.stats(filters).points
        if points == 0:
            raise api_error(
                404,
                "not_found",
                f"Document {document_id} not found",
            )
        deleted = services.store.delete(filters)
    return DeleteResponse(deleted=deleted)


@router.delete("/index", response_model=DeleteResponse)
async def delete_session(
    session_id: str = _SESSION_QUERY,
    services: PipelineServices = Depends(get_services),
) -> DeleteResponse:
    """Удаляет все точки сессии (A.8); скоуп — только из запроса/ENV (R-5).

    Операция остаётся идемпотентной: пустая сессия отвечает ``200 {"deleted": 0}``.
    """
    with vector_store_errors():
        deleted = services.store.delete(_scope(session_id))
    return DeleteResponse(deleted=deleted)
