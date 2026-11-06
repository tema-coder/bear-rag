"""Контракт портов: все I/O-операции async, ``info`` — sync (REQ-B2)."""

from __future__ import annotations

import inspect

import pytest

from bear.domain import ports

ASYNC_METHODS: dict[type, set[str]] = {
    ports.TenantRepository: {"create", "get"},
    ports.UserRepository: {"create", "get", "find_by_external_subject"},
    ports.SpaceRepository: {"get", "list_for_user"},
    ports.SpaceMembershipRepository: {"get", "list_for_space", "upsert"},
    ports.DocumentRepository: {
        "create",
        "get",
        "update",
        "delete",
        "list_by_space",
        "find_by_checksum",
    },
    ports.StoredObjectRepository: {"create", "get", "list_by_document", "delete"},
    ports.IngestionJobRepository: {"create", "get", "update", "claim_next"},
    ports.ChunkRepository: {
        "create_many",
        "list_by_document_version",
        "list_by_parent",
        "delete_by_document",
    },
    ports.SpaceRetrievalConfigRepository: {"get", "upsert"},
    ports.VectorIndex: {
        "ensure_collection",
        "upsert",
        "delete_by_document",
        "search_dense",
        "search_sparse",
        "scroll_by_parent",
        "stats",
    },
    ports.EmbeddingProvider: {"embed", "embed_batch", "embed_query"},
    ports.SparseEncoder: {"encode", "encode_batch", "encode_query"},
    ports.Reranker: {"rerank"},
    ports.ObjectStorage: {"put", "get", "open_stream", "delete", "presigned_url"},
    ports.StreamsPublisher: {"publish"},
    ports.CacheStore: {"get", "set", "delete"},
    ports.AuthorizationProvider: {
        "can_access_space",
        "can_upload",
        "can_search",
        "can_read_document",
        "can_delete_document",
        "can_admin_space",
        "can_admin_system",
    },
    ports.AuthenticationProvider: {"authenticate"},
    ports.DocumentParser: {"parse"},
    ports.ChunkingStrategy: {"chunk"},
    ports.AttachmentExtractor: {"extract"},
}

INFO_PORTS = (ports.EmbeddingProvider, ports.SparseEncoder, ports.Reranker)


@pytest.mark.parametrize(("port", "methods"), list(ASYNC_METHODS.items()))
def test_port_methods_are_async(port: type, methods: set[str]) -> None:
    for name in methods:
        method = getattr(port, name)
        assert inspect.iscoroutinefunction(method), f"{port.__name__}.{name} must be async"


@pytest.mark.parametrize("port", list(ASYNC_METHODS))
def test_ports_declare_only_expected_public_methods(port: type) -> None:
    declared = {
        name
        for name, value in vars(port).items()
        if not name.startswith("_") and inspect.isfunction(value)
    }
    expected = ASYNC_METHODS[port]
    if port in INFO_PORTS:
        expected = expected | {"info"}
    assert declared == expected


@pytest.mark.parametrize("port", INFO_PORTS)
def test_model_info_is_synchronous(port: type) -> None:
    assert not inspect.iscoroutinefunction(port.info)  # type: ignore[attr-defined]


def test_all_ports_are_exported() -> None:
    expected = {
        "TenantRepository",
        "UserRepository",
        "SpaceRepository",
        "SpaceMembershipRepository",
        "DocumentRepository",
        "StoredObjectRepository",
        "IngestionJobRepository",
        "ChunkRepository",
        "SpaceRetrievalConfigRepository",
        "VectorIndex",
        "EmbeddingProvider",
        "SparseEncoder",
        "Reranker",
        "ObjectStorage",
        "StreamsPublisher",
        "CacheStore",
        "AuthorizationProvider",
        "AuthenticationProvider",
        "DocumentParser",
        "ChunkingStrategy",
        "AttachmentExtractor",
    }
    assert expected.issubset(set(ports.__all__))
