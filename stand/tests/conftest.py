"""Общие фикстуры offline-тестов стенда (без весов, Qdrant и Streamlit-сервера)."""

from __future__ import annotations

from uuid import uuid4

import pytest

from bear.domain.entities import Chunk
from bear.domain.enums import ContentBlockType, ParentKind
from bear.infrastructure.models.manifest import ModelEntry, ModelManifest
from stand.state import StandConfig


def pytest_configure(config: pytest.Config) -> None:
    """Регистрирует offline smoke-маркер стенда (веса/сеть не нужны)."""

    config.addinivalue_line(
        "markers",
        "stand_smoke: offline stand smoke on stub models and InMemoryVectorIndex",
    )


def _entry(model_id: str, role: str, provider: str, **overrides) -> ModelEntry:
    data = {
        "id": model_id,
        "role": role,
        "provider": provider,
        "source": "local_path",
        "path": None,
        "revision": None,
        "model_name": None,
        "dtype": "float32",
        "max_tokens": 512,
        "license": "internal",
        "sha256": "internal",
        "trust_remote_code": False,
        "remote_code_sha256": None,
        "idf": None,
        "enabled": True,
    }
    if role == "dense":
        data["dimension"] = 64
        data["pooling"] = "mean"
    else:
        data["dimension"] = None
        data["pooling"] = None
    data.update(overrides)
    return ModelEntry.model_validate(data)


@pytest.fixture()
def manifest() -> ModelManifest:
    return ModelManifest(
        schema_version=1,
        models=(
            _entry("dense-ok", "dense", "stub"),
            _entry("dense-alt", "dense", "stub", dimension=32),
            _entry(
                "dense-missing",
                "dense",
                "stub",
                path="definitely-missing-model-dir",
                dimension=32,
            ),
            _entry("dense-disabled", "dense", "stub", enabled=False),
            _entry("sparse-ok", "sparse", "stub"),
            _entry(
                "sparse-missing",
                "sparse",
                "stub",
                path="definitely-missing-sparse-dir",
            ),
            _entry("rerank-ok", "rerank", "stub"),
            _entry("rerank-disabled", "rerank", "stub", enabled=False),
        ),
    )


@pytest.fixture()
def config() -> StandConfig:
    return StandConfig(
        dense_model_id="dense-ok",
        sparse_model_id="sparse-ok",
        rerank_model_id="rerank-ok",
        chunking_strategy="recursive",
        chunk_size=200,
        overlap=50,
    )


@pytest.fixture()
def chunk_factory():
    def make(sequence: int = 1, text: str = "hello world", **overrides) -> Chunk:
        data = {
            "document_id": uuid4(),
            "sequence": sequence,
            "text": text,
            "token_count": 7,
            "text_for_embedding": f"breadcrumb > {text}",
            "parent_id": "h_1",
            "parent_kind": ParentKind.SECTION,
            "chunk_order": sequence,
            "breadcrumb": "Раздел > Подраздел",
            "block_type": ContentBlockType.TEXT,
        }
        data.update(overrides)
        return Chunk(**data)  # type: ignore[arg-type]

    return make
