# ruff: noqa: B008 - Depends()/File() в аргументах — идиома FastAPI
"""Эндпоинты API BEAR (REQ-B13, Приложение G).

Маршруты только валидируют транспорт, вызывают application-сервисы и
преобразуют результат в Pydantic-схемы. Доменные ошибки уходят в единый
конверт через ``bear.presentation.errors``.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn
from urllib.parse import quote
from uuid import UUID

from fastapi import APIRouter, Depends, File, Header, Query, Request, UploadFile
from fastapi.responses import (
    JSONResponse,
    RedirectResponse,
    Response,
    StreamingResponse,
)

from bear.application.get_document import GetDocumentService
from bear.application.get_original import GetOriginalDocumentService
from bear.application.upload_document import UploadDocumentService
from bear.domain.dto import RetrievalScope, UploadRequest
from bear.domain.entities import User
from bear.domain.errors import (
    NotFoundError,
    PermissionDeniedError,
)
from bear.infrastructure.config import BearSettings
from bear.presentation import deps
from bear.presentation.errors import PayloadTooLargeError
from bear.presentation.schemas import (
    DocumentListResponse,
    DocumentResponse,
    ErrorResponse,
    HealthResponse,
    ModelDescriptorResponse,
    ParentResultResponse,
    ReadinessResponse,
    SearchDiagnosticsResponse,
    SearchRequest,
    SearchResponseSchema,
    UploadResponse,
)

if TYPE_CHECKING:  # pragma: no cover - только для типов
    from bear.composition import Services

__all__ = ["router"]

router = APIRouter()

_ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    400: {"model": ErrorResponse, "description": "Bad request"},
    401: {"model": ErrorResponse, "description": "Unauthorized"},
    403: {"model": ErrorResponse, "description": "Forbidden"},
    404: {"model": ErrorResponse, "description": "Not found"},
    409: {"model": ErrorResponse, "description": "Conflict"},
    413: {"model": ErrorResponse, "description": "Payload too large"},
    422: {"model": ErrorResponse, "description": "Validation error"},
    503: {"model": ErrorResponse, "description": "Service unavailable"},
}


async def _raise_if_hidden(
    services: Services,
    user: User,
    document_id: UUID,
    exc: PermissionDeniedError,
) -> NoReturn:
    """Чужой документ отдаёт 404, не раскрывая его существование (Приложение G)."""

    document = await services.repositories.document.get(document_id)
    if document is None:
        raise NotFoundError("document not found")
    if not await services.authorization.can_access_space(user, document.space_id):
        raise NotFoundError("document not found")
    raise exc


# ---------------------------------------------------------------------------
# Документы
# ---------------------------------------------------------------------------


@router.post(
    "/v1/spaces/{space_id}/documents",
    status_code=202,
    response_model=UploadResponse,
    responses=_ERROR_RESPONSES,
    tags=["documents"],
)
async def upload_document(
    space_id: UUID,
    file: UploadFile = File(...),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    user: User = Depends(deps.require_space_access),
    services: Services = Depends(deps.get_services),
    settings: BearSettings = Depends(deps.get_settings),
) -> UploadResponse:
    data = await file.read()
    max_bytes = int(getattr(settings, "max_upload_bytes", 0) or 0)
    if max_bytes > 0 and len(data) > max_bytes:
        raise PayloadTooLargeError("document exceeds the maximum upload size")

    request = UploadRequest(
        space_id=space_id,
        filename=file.filename or "",
        mime_type=file.content_type,
        size=len(data),
    )
    service: UploadDocumentService = deps.build_upload_service(services)
    result = await service.execute(
        user,
        request,
        data,
        idempotency_key=idempotency_key,
    )
    return UploadResponse.model_validate(result)


@router.get(
    "/v1/spaces/{space_id}/documents",
    response_model=DocumentListResponse,
    responses=_ERROR_RESPONSES,
    tags=["documents"],
)
async def list_documents(
    space_id: UUID,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    user: User = Depends(deps.require_space_access),
    services: Services = Depends(deps.get_services),
) -> DocumentListResponse:
    space = await services.repositories.space.get(space_id)
    if space is None:
        raise NotFoundError("space not found")
    documents = await services.repositories.document.list_by_space(
        space.tenant_id,
        space.id,
        limit=limit,
        offset=offset,
    )
    return DocumentListResponse(
        items=[DocumentResponse.model_validate(item) for item in documents],
        limit=limit,
        offset=offset,
    )


@router.get(
    "/v1/documents/{document_id}",
    response_model=DocumentResponse,
    responses=_ERROR_RESPONSES,
    tags=["documents"],
)
async def get_document(
    document_id: UUID,
    user: User = Depends(deps.get_current_user),
    services: Services = Depends(deps.get_services),
) -> DocumentResponse:
    service: GetDocumentService = deps.build_get_document_service(services)
    try:
        document = await service.execute(user, document_id)
    except PermissionDeniedError as exc:
        await _raise_if_hidden(services, user, document_id, exc)
    return DocumentResponse.model_validate(document)


@router.delete(
    "/v1/documents/{document_id}",
    status_code=204,
    responses=_ERROR_RESPONSES,
    tags=["documents"],
)
async def delete_document(
    document_id: UUID,
    user: User = Depends(deps.get_current_user),
    services: Services = Depends(deps.get_services),
) -> Response:
    service = deps.build_delete_service(services)
    try:
        await service.execute(user, document_id)
    except PermissionDeniedError as exc:
        await _raise_if_hidden(services, user, document_id, exc)
    return Response(status_code=204)


@router.get(
    "/v1/documents/{document_id}/original",
    status_code=302,
    response_class=RedirectResponse,
    responses={
        **_ERROR_RESPONSES,
        200: {"description": "Original document stream"},
        302: {"description": "Presigned URL redirect"},
    },
    tags=["documents"],
)
async def get_original_document(
    document_id: UUID,
    user: User = Depends(deps.get_current_user),
    services: Services = Depends(deps.get_services),
) -> Response:
    service: GetOriginalDocumentService = deps.build_get_original_service(services)
    try:
        original = await service.execute(user, document_id)
    except PermissionDeniedError as exc:
        await _raise_if_hidden(services, user, document_id, exc)

    if original.url:
        return RedirectResponse(original.url, status_code=302)

    async def _body():
        async for chunk in service.open_stream(user, document_id):
            yield chunk

    headers = {}
    if original.filename:
        safe_name = Path(original.filename).name or "document"
        headers["Content-Disposition"] = (
            "attachment; filename*=UTF-8''" + quote(safe_name)
        )
    return StreamingResponse(
        _body(),
        media_type=original.mime_type or "application/octet-stream",
        headers=headers,
    )


# ---------------------------------------------------------------------------
# Поиск
# ---------------------------------------------------------------------------


@router.post(
    "/v1/spaces/{space_id}/search",
    response_model=SearchResponseSchema,
    responses=_ERROR_RESPONSES,
    tags=["search"],
)
async def search(
    space_id: UUID,
    payload: SearchRequest,
    user: User = Depends(deps.require_space_access),
    services: Services = Depends(deps.get_services),
) -> SearchResponseSchema:
    space = await services.repositories.space.get(space_id)
    if space is None:
        raise NotFoundError("space not found")

    scope = RetrievalScope(
        tenant_id=str(space.tenant_id),
        space_id=str(space.id),
        block_types=tuple(item.value for item in payload.block_types),
    )
    service = deps.build_search_service(services)
    response = await service.search(
        user,
        payload.query,
        scope,
        top_k=payload.top_k,
        prefetch=payload.prefetch,
        rerank_candidates=payload.rerank_candidates,
        use_rerank=payload.use_rerank,
        include_diagnostics=payload.include_diagnostics,
    )
    diagnostics = (
        SearchDiagnosticsResponse.model_validate(response.diagnostics)
        if response.diagnostics is not None
        else None
    )
    return SearchResponseSchema(
        query=response.query,
        results=[
            ParentResultResponse.model_validate(item) for item in response.results
        ],
        diagnostics=diagnostics,
        timings=dict(response.timings),
        limits=dict(response.limits),
    )


# ---------------------------------------------------------------------------
# Модели и служебные эндпоинты
# ---------------------------------------------------------------------------


@router.get(
    "/v1/models",
    response_model=list[ModelDescriptorResponse],
    responses=_ERROR_RESPONSES,
    tags=["models"],
)
async def list_models(
    _: User = Depends(deps.require_admin),
    services: Services = Depends(deps.get_services),
) -> list[ModelDescriptorResponse]:
    return [
        ModelDescriptorResponse.model_validate(item)
        for item in services.resolver.descriptors()
    ]


@router.get(
    "/healthz",
    response_model=HealthResponse,
    tags=["ops"],
)
async def healthz() -> HealthResponse:
    return HealthResponse(status="ok")


@router.get(
    "/readyz",
    response_model=ReadinessResponse,
    responses={503: {"model": ReadinessResponse, "description": "Not ready"}},
    tags=["ops"],
)
async def readyz(
    request: Request,
    services: Services = Depends(deps.get_services),
) -> Response:
    checker = getattr(request.app.state, "readiness_check", None) or deps.check_readiness
    try:
        checks = await checker(services)
        if not isinstance(checks, dict):
            raise TypeError("readiness check must return a mapping")
        checks = {str(key): str(value) for key, value in checks.items()}
    except Exception:  # noqa: BLE001 - readiness не должна падать на проверке
        checks = {name: "unavailable" for name in deps.READINESS_KEYS}

    ready = bool(checks) and all(value == "ok" for value in checks.values())
    body = ReadinessResponse(
        status="ok" if ready else "unavailable",
        checks=checks,
    )
    return JSONResponse(
        status_code=200 if ready else 503,
        content=body.model_dump(mode="json"),
    )
