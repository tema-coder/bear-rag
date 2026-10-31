import logging
import time
from typing import List, Optional
from urllib.parse import quote

import orjson
from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import Response

from rag_parser.api.dependencies import (
    document_store,
    get_chunker,
    get_parser,
    save_upload,
    supported_extensions,
    validate_upload,
)
from rag_parser.api.schemas import (
    ArchitecturalChunkResponse,
    ChunkingType,
    ChunkResponse,
    ErrorResponse,
    HealthResponse,
    ParseResponse,
    TreeNode,
)
from rag_parser.core.config import settings
from rag_parser.core.interfaces import (
    DocumentError,
    DocumentParseError,
    FileTooLargeError,
    ParseResult,
    UnsupportedFormatError,
)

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
        logger.exception("Failed to parse %s", filename)
        raise _error(500, f"Parsing failed: {exc}", "internal_error") from exc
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
