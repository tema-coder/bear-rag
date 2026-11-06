"""Local-only загрузка: сеть запрещена (REQ-M3/E.4)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

from bear.infrastructure.models.dense_hf import HFDenseEmbedding
from bear.infrastructure.models.manifest import ModelManifest, entry_available
from bear.infrastructure.models.rerank_qwen3 import _load_kwargs as rerank_kwargs
from bear.infrastructure.models.sparse_opensearch import (
    _load_kwargs as sparse_kwargs,
)

SHA = "a" * 64


def _manifest(entry: dict[str, object]) -> ModelManifest:
    return ModelManifest.model_validate({"schema_version": 1, "models": [entry]})


def _dense_hf(**overrides: object) -> dict[str, object]:
    entry: dict[str, object] = {
        "id": "hf-dense",
        "role": "dense",
        "provider": "hf_transformers",
        "source": "hf",
        "model_name": "org/model",
        "revision": "0123456789abcdef",
        "dimension": 8,
        "pooling": "mean",
        "normalize": True,
        "dtype": "float32",
        "max_tokens": 128,
        "license": "Apache-2.0",
        "sha256": SHA,
        "trust_remote_code": False,
        "enabled": True,
    }
    entry.update(overrides)
    return entry


class _FakeCuda:
    @staticmethod
    def is_available() -> bool:
        return False


def _install_fakes(monkeypatch, captured: dict[str, object], hidden_size: int = 8) -> None:
    class FakeTokenizer:
        padding_side = "right"

        @classmethod
        def from_pretrained(cls, source: str, **kwargs: object) -> FakeTokenizer:
            captured["tokenizer"] = (source, kwargs)
            return cls()

    class FakeModel:
        def __init__(self) -> None:
            self.config = SimpleNamespace(hidden_size=hidden_size)

        @classmethod
        def from_pretrained(cls, source: str, **kwargs: object) -> FakeModel:
            captured["model"] = (source, kwargs)
            return cls()

        def to(self, device: str) -> FakeModel:
            captured["device"] = device
            return self

        def eval(self) -> FakeModel:
            return self

    fake_transformers = SimpleNamespace(
        AutoTokenizer=FakeTokenizer,
        AutoModel=FakeModel,
    )
    fake_torch = SimpleNamespace(
        float32="float32",
        float16="float16",
        cuda=_FakeCuda(),
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)


def test_dense_hf_loader_passes_local_files_only_and_revision(monkeypatch) -> None:
    captured: dict[str, object] = {}
    _install_fakes(monkeypatch, captured)
    entry = _manifest(_dense_hf()).models[0]

    adapter = HFDenseEmbedding(entry)
    adapter._load()

    tokenizer_source, tokenizer_kwargs = captured["tokenizer"]  # type: ignore[misc]
    model_source, model_kwargs = captured["model"]  # type: ignore[misc]
    assert tokenizer_source == "org/model"
    assert model_source == "org/model"
    assert tokenizer_kwargs["local_files_only"] is True
    assert model_kwargs["local_files_only"] is True
    assert tokenizer_kwargs["revision"] == "0123456789abcdef"
    assert model_kwargs["revision"] == "0123456789abcdef"
    assert captured["device"] == "cpu"


def test_local_path_dense_does_not_pass_revision(monkeypatch, tmp_path: Path) -> None:
    captured: dict[str, object] = {}
    _install_fakes(monkeypatch, captured)
    entry = _manifest(
        _dense_hf(
            source="local_path",
            model_name=None,
            revision=None,
            path=str(tmp_path),
        )
    ).models[0]

    adapter = HFDenseEmbedding(entry)
    adapter._load()

    _, tokenizer_kwargs = captured["tokenizer"]  # type: ignore[misc]
    _, model_kwargs = captured["model"]  # type: ignore[misc]
    assert tokenizer_kwargs["local_files_only"] is True
    assert "revision" not in tokenizer_kwargs
    assert "revision" not in model_kwargs


def test_dimension_mismatch_is_configuration_error(monkeypatch) -> None:
    captured: dict[str, object] = {}
    _install_fakes(monkeypatch, captured, hidden_size=12)
    entry = _manifest(_dense_hf(dimension=8)).models[0]

    adapter = HFDenseEmbedding(entry)
    import pytest

    with pytest.raises(Exception, match="dimension"):
        adapter._load()


def test_sparse_and_rerank_kwargs_are_local_only() -> None:
    sparse_entry = {
        "id": "sparse",
        "role": "sparse",
        "provider": "neural_sparse",
        "source": "hf",
        "model_name": "org/sparse",
        "revision": "rev",
        "dtype": "float32",
        "max_tokens": 128,
        "license": "Apache-2.0",
        "sha256": SHA,
        "idf": True,
        "trust_remote_code": False,
        "enabled": True,
    }
    rerank_entry = {
        "id": "rerank",
        "role": "rerank",
        "provider": "qwen3_reranker",
        "source": "hf",
        "model_name": "org/rerank",
        "revision": "rev",
        "dtype": "float32",
        "max_tokens": 128,
        "license": "Apache-2.0",
        "sha256": SHA,
        "trust_remote_code": False,
        "enabled": True,
    }
    manifest = ModelManifest.model_validate(
        {"schema_version": 1, "models": [sparse_entry, rerank_entry]}
    )
    assert sparse_kwargs(manifest.models[0])["local_files_only"] is True
    assert rerank_kwargs(manifest.models[1])["local_files_only"] is True


def test_availability_never_opens_a_socket(monkeypatch, tmp_path: Path) -> None:
    import socket

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket, "socket", forbidden)
    entry = _manifest(_dense_hf(model_name="org/absent")).models[0]
    assert entry_available(entry, hf_cache_dir=tmp_path) is False
