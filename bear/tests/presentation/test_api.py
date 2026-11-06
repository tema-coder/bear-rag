"""API-тесты FastAPI BEAR на dev-профиле с in-memory заглушками.

Проверяются коды Приложения G, единый конверт ошибок, ACL (401/403/404),
diagnostics_forbidden, readiness 503, OpenAPI и отсутствие traceback/секретов.
"""

from __future__ import annotations

from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from bear.domain.errors import ModelUnavailableError, ObjectStorageUnavailableError
from bear.presentation.api import LOOPBACK_ORIGIN_REGEX, create_app
from bear.presentation.errors import TRACE_HEADER
from bear.tests.presentation.helpers import ApiContext, build_context

UPLOAD_PATH = "/v1/spaces/{space_id}/documents"


def _auth(context: ApiContext, *, outsider: bool = False) -> dict[str, str]:
    user = context.outsider if outsider else context.user
    return {"X-User-Id": str(user.id)}


def _client(context: ApiContext, **kwargs) -> TestClient:
    app = create_app(services=context.services, settings=context.settings, **kwargs)
    return TestClient(app)


def _upload(
    client: TestClient,
    context: ApiContext,
    *,
    data: bytes = b"hello world",
    filename: str = "doc.txt",
    user=None,
):
    headers = {"X-User-Id": str((user or context.user).id)}
    return client.post(
        UPLOAD_PATH.format(space_id=context.space.id),
        headers=headers,
        files={"file": (filename, data, "text/plain")},
    )


def _create_document(context: ApiContext):
    import asyncio

    from bear.tests.presentation.helpers import create_document

    return asyncio.run(
        create_document(context.services, space=context.space, owner=context.user)
    )


# ---------------------------------------------------------------------------
# OpenAPI и служебные эндпоинты
# ---------------------------------------------------------------------------


def test_openapi_describes_appendix_g() -> None:
    context = build_context()
    with _client(context) as client:
        response = client.get("/openapi.json")

    assert response.status_code == 200
    schema = response.json()
    paths = set(schema["paths"])
    assert paths == {
        "/v1/spaces/{space_id}/documents",
        "/v1/documents/{document_id}",
        "/v1/documents/{document_id}/original",
        "/v1/spaces/{space_id}/search",
        "/v1/models",
        "/healthz",
        "/readyz",
    }
    components = schema["components"]["schemas"]
    for name in (
        "ErrorResponse",
        "UploadResponse",
        "DocumentResponse",
        "DocumentListResponse",
        "SearchRequest",
        "SearchResponseSchema",
        "ModelDescriptorResponse",
        "ReadinessResponse",
    ):
        assert name in components


def test_healthz_without_auth_and_trace_header() -> None:
    context = build_context()
    with _client(context) as client:
        response = client.get("/healthz", headers={TRACE_HEADER: "trace-123"})

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert response.headers[TRACE_HEADER] == "trace-123"


def test_trace_id_is_generated_when_invalid() -> None:
    context = build_context()
    with _client(context) as client:
        response = client.get("/healthz", headers={TRACE_HEADER: "bad id!"})

    assert response.status_code == 200
    assert response.headers[TRACE_HEADER] != "bad id!"
    assert response.headers[TRACE_HEADER]


def test_unknown_route_uses_error_envelope() -> None:
    context = build_context()
    with _client(context) as client:
        response = client.get("/nope")

    assert response.status_code == 404
    body = response.json()
    assert body["error"]["code"] == "not_found"
    assert TRACE_HEADER in response.headers


# ---------------------------------------------------------------------------
# Документы: 202 / 200 / 204 / 302
# ---------------------------------------------------------------------------


def test_upload_get_list_original_delete() -> None:
    context = build_context()
    with _client(context) as client:
        upload = _upload(client, context)
        assert upload.status_code == 202
        created = upload.json()
        assert created["status"] == "UPLOADED"
        document_id = created["document_id"]
        assert created["job_id"]

        metadata = client.get(
            f"/v1/documents/{document_id}", headers=_auth(context)
        )
        assert metadata.status_code == 200
        assert metadata.json()["filename"] == "doc.txt"
        assert metadata.json()["status"] == "UPLOADED"

        listing = client.get(
            UPLOAD_PATH.format(space_id=context.space.id), headers=_auth(context)
        )
        assert listing.status_code == 200
        assert [item["id"] for item in listing.json()["items"]] == [document_id]

        original = client.get(
            f"/v1/documents/{document_id}/original",
            headers=_auth(context),
            follow_redirects=False,
        )
        assert original.status_code == 302
        assert original.headers["location"].startswith("memory://")

        deleted = client.delete(
            f"/v1/documents/{document_id}", headers=_auth(context)
        )
        assert deleted.status_code == 204
        assert deleted.content == b""

        missing = client.get(
            f"/v1/documents/{document_id}", headers=_auth(context)
        )
        assert missing.status_code == 404
        assert missing.json()["error"]["code"] == "not_found"


def test_upload_validation_errors() -> None:
    context = build_context()
    with _client(context) as client:
        unsupported = _upload(client, context, filename="payload.exe")
        assert unsupported.status_code == 400
        assert unsupported.json()["error"]["code"] == "validation_error"

        empty = _upload(client, context, data=b"")
        assert empty.status_code == 400

        missing_file = client.post(
            UPLOAD_PATH.format(space_id=context.space.id),
            headers=_auth(context),
        )
        assert missing_file.status_code == 422
        assert missing_file.json()["error"]["code"] == "validation_error"


def test_upload_too_large_is_413() -> None:
    context = build_context(max_upload_bytes=4)
    with _client(context) as client:
        response = _upload(client, context, data=b"toolarge")

    assert response.status_code == 413
    body = response.json()
    assert body["error"]["code"] == "payload_too_large"
    assert TRACE_HEADER in response.headers


# ---------------------------------------------------------------------------
# ACL: 401 / 403 / 404 / diagnostics_forbidden
# ---------------------------------------------------------------------------


def test_missing_or_invalid_token_is_401() -> None:
    context = build_context()
    with _client(context) as client:
        no_token = client.get(f"/v1/spaces/{context.space.id}/documents")
        assert no_token.status_code == 401
        assert no_token.json()["error"]["code"] == "unauthorized"
        assert no_token.headers["www-authenticate"] == "Bearer"

        invalid = client.get(
            f"/v1/spaces/{context.space.id}/documents",
            headers={"Authorization": "Bearer not-a-uuid"},
        )
        assert invalid.status_code == 401


def test_non_member_gets_403() -> None:
    context = build_context()
    with _client(context) as client:
        listing = client.get(
            f"/v1/spaces/{context.space.id}/documents",
            headers=_auth(context, outsider=True),
        )
        assert listing.status_code == 403
        assert listing.json()["error"]["code"] == "forbidden"

        upload = _upload(client, context, user=context.outsider)
        assert upload.status_code == 403

        search = client.post(
            f"/v1/spaces/{context.space.id}/search",
            headers=_auth(context, outsider=True),
            json={"query": "hello"},
        )
        assert search.status_code == 403


def test_foreign_or_missing_document_is_404() -> None:
    context = build_context()
    created = _create_document(context)
    with _client(context) as client:
        foreign = client.get(
            f"/v1/documents/{created.document_id}",
            headers=_auth(context, outsider=True),
        )
        assert foreign.status_code == 404

        foreign_original = client.get(
            f"/v1/documents/{created.document_id}/original",
            headers=_auth(context, outsider=True),
            follow_redirects=False,
        )
        assert foreign_original.status_code == 404

        foreign_delete = client.delete(
            f"/v1/documents/{created.document_id}",
            headers=_auth(context, outsider=True),
        )
        assert foreign_delete.status_code == 404

        missing = client.get(
            "/v1/documents/00000000-0000-0000-0000-000000000000",
            headers=_auth(context),
        )
        assert missing.status_code == 404


def test_search_diagnostics_require_admin() -> None:
    context = build_context()
    with _client(context) as client:
        user_response = client.post(
            f"/v1/spaces/{context.space.id}/search",
            headers=_auth(context),
            json={"query": "hello", "include_diagnostics": True},
        )
        assert user_response.status_code == 403
        assert user_response.json()["error"]["code"] == "diagnostics_forbidden"

        user_without_diagnostics = client.post(
            f"/v1/spaces/{context.space.id}/search",
            headers=_auth(context),
            json={"query": "hello"},
        )
        assert user_without_diagnostics.status_code == 200
        assert user_without_diagnostics.json()["diagnostics"] is None

        admin_headers = {"X-User-Id": str(context.admin.id)}
        admin_diagnostics = client.post(
            f"/v1/spaces/{context.space.id}/search",
            headers=admin_headers,
            json={"query": "hello", "include_diagnostics": True},
        )
        assert admin_diagnostics.status_code == 200
        assert admin_diagnostics.json()["diagnostics"] is not None


def test_search_returns_serialized_results_and_admin_trace() -> None:
    import asyncio
    from uuid import uuid4

    from bear.tests.contract.vector_index_contract import make_chunk, make_point

    context = build_context()

    async def seed() -> None:
        vector = await context.services.embedding.embed("hello")
        chunk = make_chunk(uuid4(), 0, "hello world", chunk_order=0)
        point = make_point(
            chunk,
            tenant_id=str(context.space.tenant_id),
            space_id=str(context.space.id),
            dense=tuple(vector),
        )
        await context.services.vector.upsert([point])

    asyncio.run(seed())
    with _client(context) as client:
        response = client.post(
            f"/v1/spaces/{context.space.id}/search",
            headers=_auth(context),
            json={"query": "hello", "top_k": 5, "use_rerank": False},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["diagnostics"] is None
        assert body["results"]
        result = body["results"][0]
        assert result["parent_kind"] == "section"
        assert result["matched_children"]
        assert result["text"]

        admin_response = client.post(
            f"/v1/spaces/{context.space.id}/search",
            headers={"X-User-Id": str(context.admin.id)},
            json={
                "query": "hello",
                "include_diagnostics": True,
                "use_rerank": False,
            },
        )
        assert admin_response.status_code == 200
        diagnostics = admin_response.json()["diagnostics"]
        assert diagnostics["final_children"]
        assert diagnostics["final_parents"]


def test_search_model_unavailable_is_503_without_details() -> None:
    context = build_context()

    class _BrokenEmbedding:
        async def embed_query(self, text):
            raise ModelUnavailableError(
                "infinity down at http://secret-host?token=TOPSECRET"
            )

    services = replace(context.services, embedding=_BrokenEmbedding())
    app = create_app(services=services, settings=context.settings)
    with TestClient(app) as client:
        response = client.post(
            f"/v1/spaces/{context.space.id}/search",
            headers=_auth(context),
            json={"query": "hello"},
        )

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "model_unavailable"
    assert "TOPSECRET" not in response.text
    assert "Traceback" not in response.text


def test_search_invalid_query_is_400() -> None:
    context = build_context()
    with _client(context) as client:
        response = client.post(
            f"/v1/spaces/{context.space.id}/search",
            headers=_auth(context),
            json={"query": "   "},
        )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "validation_error"


def test_models_require_system_admin() -> None:
    context = build_context()
    with _client(context) as client:
        forbidden = client.get("/v1/models", headers=_auth(context))
        assert forbidden.status_code == 403

        allowed = client.get(
            "/v1/models", headers={"X-User-Id": str(context.admin.id)}
        )
        assert allowed.status_code == 200
        descriptors = allowed.json()
        assert descriptors
        assert {"id", "role", "provider", "available"} <= set(descriptors[0])


# ---------------------------------------------------------------------------
# Readiness и защита от утечек
# ---------------------------------------------------------------------------


def test_readyz_ok_on_memory_profile() -> None:
    context = build_context()
    with _client(context) as client:
        response = client.get("/readyz")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert set(body["checks"]) == {"postgres", "qdrant", "redis", "s3"}


def test_readyz_returns_503_when_dependency_is_down() -> None:
    context = build_context()

    async def unavailable(_services):
        return {
            "postgres": "ok",
            "qdrant": "unavailable",
            "redis": "ok",
            "s3": "ok",
        }

    with _client(context, readiness_check=unavailable) as client:
        response = client.get("/readyz")

    assert response.status_code == 503
    assert response.json()["status"] == "unavailable"
    assert response.json()["checks"]["qdrant"] == "unavailable"


def test_readyz_detects_broken_dependency() -> None:
    context = build_context()

    class _BrokenCache:
        async def get(self, key):
            raise RuntimeError("redis connection lost")

    services = replace(context.services, cache=_BrokenCache())
    app = create_app(services=services, settings=context.settings)
    with TestClient(app) as client:
        response = client.get("/readyz")

    assert response.status_code == 503
    body = response.json()
    assert body["checks"]["redis"] == "unavailable"
    assert body["checks"]["postgres"] == "ok"


def test_error_response_has_no_secrets_or_traceback() -> None:
    context = build_context()

    class _FailingStorage:
        async def put(self, key, data, *, content_type):
            raise ObjectStorageUnavailableError(
                "s3 down at http://secret-host:9000?access_key=SECRET"
            )

        async def delete(self, key):
            return False

    services = replace(context.services, storage=_FailingStorage())
    app = create_app(services=services, settings=context.settings)
    with TestClient(app) as client:
        response = client.post(
            UPLOAD_PATH.format(space_id=context.space.id),
            headers={**_auth(context), TRACE_HEADER: "trace-safe"},
            files={"file": ("doc.txt", b"hello", "text/plain")},
        )

    assert response.status_code == 503
    text = response.text
    assert "Traceback" not in text
    assert "secret" not in text.lower()
    assert "http://" not in text
    assert response.json()["error"]["code"] == "object_storage_unavailable"
    assert response.headers[TRACE_HEADER] == "trace-safe"


def test_unexpected_error_is_sanitized_500() -> None:
    context = build_context()

    class _BoomAuth:
        async def authenticate(self, token):
            raise RuntimeError("secret=do-not-leak at http://secret-host")

    services = replace(context.services, authentication=_BoomAuth())
    app = create_app(services=services, settings=context.settings)
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.get(
            f"/v1/spaces/{context.space.id}/documents",
            headers={"X-User-Id": "whatever"},
        )

    assert response.status_code == 500
    body = response.json()
    assert body["error"]["code"] == "internal_error"
    assert body["error"]["message"] == "Internal server error"
    assert "secret" not in response.text.lower()
    assert "Traceback" not in response.text
    assert response.headers[TRACE_HEADER]


# ---------------------------------------------------------------------------
# CORS: только loopback
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_app_lifespan_and_ops_on_dev_profile() -> None:
    """Смоук полной фабрики без подстановки Services (composition root)."""

    from bear.tests.presentation.helpers import settings

    app = create_app(settings=settings())
    with TestClient(app) as client:
        assert client.get("/healthz").status_code == 200
        assert client.get("/readyz").status_code == 200
        assert client.get("/openapi.json").status_code == 200


def test_cors_allows_only_loopback() -> None:
    context = build_context()
    with _client(context) as client:
        allowed = client.options(
            "/healthz",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert allowed.status_code == 200
        assert allowed.headers["access-control-allow-origin"] == "http://localhost:3000"

        denied = client.options(
            "/healthz",
            headers={
                "Origin": "https://evil.example",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert "access-control-allow-origin" not in denied.headers

    import re

    assert re.match(LOOPBACK_ORIGIN_REGEX, "http://127.0.0.1:8000")
    assert not re.match(LOOPBACK_ORIGIN_REGEX, "https://evil.example")
