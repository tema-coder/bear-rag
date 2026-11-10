"""Батчинг dense-эмбеддингов: граница forward-батча (S1-T2b, REQ-M4/REQ-M7).

Offline: fake tokenizer/model считают forward-вызовы и размеры батчей.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from bear.infrastructure.models.config import ModelRuntimeSettings
from bear.infrastructure.models.dense_hf import HFDenseEmbedding
from bear.infrastructure.models.manifest import ModelManifest, load_manifest

SHA = "a" * 64


def _manifest(entry: dict[str, object]) -> ModelManifest:
    return ModelManifest.model_validate({"schema_version": 1, "models": [entry]})


def _dense_entry(**overrides: object) -> dict[str, object]:
    entry: dict[str, object] = {
        "id": "fake-dense",
        "role": "dense",
        "provider": "hf_transformers",
        "source": "hf",
        "model_name": "org/model",
        "revision": "0123456789abcdef",
        "dimension": 2,
        "pooling": "mean",
        "normalize": False,
        "dtype": "float32",
        "max_tokens": 128,
        "license": "Apache-2.0",
        "sha256": SHA,
        "trust_remote_code": False,
        "enabled": True,
    }
    entry.update(overrides)
    return entry


class FakeTokenizer:
    """Текст вида ``text-<n>`` → один токен со значением ``n``."""

    padding_side = "right"

    def __init__(self) -> None:
        self.batches: list[list[str]] = []

    def __call__(
        self,
        texts: list[str],
        *,
        padding: bool,
        truncation: bool,
        max_length: int,
        return_tensors: str,
    ) -> dict[str, Any]:
        assert padding is True
        assert truncation is True
        assert return_tensors == "pt"
        assert max_length == 128
        self.batches.append(list(texts))
        ids = [[int(text.rsplit("-", 1)[1]) + 1] for text in texts]
        input_ids = torch.tensor(ids, dtype=torch.long)
        attention = torch.ones_like(input_ids)
        return {"input_ids": input_ids, "attention_mask": attention}


class FakeModel:
    def __init__(self) -> None:
        self.shapes: list[tuple[int, ...]] = []
        self.config = SimpleNamespace(hidden_size=2)

    def __call__(self, *, input_ids: Any, attention_mask: Any) -> Any:
        assert input_ids.shape == attention_mask.shape
        self.shapes.append(tuple(input_ids.shape))
        ids = input_ids.float()
        hidden = torch.stack([ids, torch.zeros_like(ids)], dim=-1)
        return SimpleNamespace(last_hidden_state=hidden)


def _adapter(
    batch_size: int, **overrides: object
) -> tuple[HFDenseEmbedding, FakeTokenizer, FakeModel]:
    entry = _manifest(_dense_entry(**overrides)).models[0]
    settings = ModelRuntimeSettings(dense_batch_size=batch_size, device="cpu")
    adapter = HFDenseEmbedding(entry, settings)
    tokenizer = FakeTokenizer()
    model = FakeModel()
    adapter._tokenizer = tokenizer  # type: ignore[attr-defined]
    adapter._model = model  # type: ignore[attr-defined]
    adapter._device = "cpu"  # type: ignore[attr-defined]
    return adapter, tokenizer, model


def test_embed_batch_splits_into_dense_batch_size_chunks() -> None:
    adapter, tokenizer, model = _adapter(batch_size=8)
    texts = [f"text-{index}" for index in range(20)]

    vectors = asyncio.run(adapter.embed_batch(texts))

    assert [len(batch) for batch in tokenizer.batches] == [8, 8, 4]
    assert [shape[0] for shape in model.shapes] == [8, 8, 4]
    assert len(vectors) == 20


def test_embed_batch_preserves_input_order() -> None:
    adapter, _, _ = _adapter(batch_size=8)
    texts = [f"text-{index}" for index in range(20)]

    vectors = asyncio.run(adapter.embed_batch(texts))

    assert [vector[0] for vector in vectors] == [index + 1 for index in range(20)]


def test_embed_batch_never_exceeds_dense_batch_size() -> None:
    adapter, tokenizer, model = _adapter(batch_size=5)

    asyncio.run(adapter.embed_batch([f"text-{index}" for index in range(12)]))

    assert [len(batch) for batch in tokenizer.batches] == [5, 5, 2]
    assert all(shape[0] <= 5 for shape in model.shapes)


def test_embed_batch_single_chunk_when_batch_size_is_large() -> None:
    adapter, tokenizer, model = _adapter(batch_size=32)

    vectors = asyncio.run(adapter.embed_batch([f"text-{index}" for index in range(3)]))

    assert [len(batch) for batch in tokenizer.batches] == [3]
    assert [shape[0] for shape in model.shapes] == [3]
    assert [vector[0] for vector in vectors] == [1, 2, 3]


def test_empty_batch_returns_empty_and_does_not_load_model(monkeypatch) -> None:
    entry = _manifest(_dense_entry()).models[0]
    adapter = HFDenseEmbedding(entry, ModelRuntimeSettings(dense_batch_size=8))

    def forbidden_load() -> None:
        raise AssertionError("model must not be loaded for empty input")

    monkeypatch.setattr(adapter, "_load", forbidden_load)

    assert asyncio.run(adapter.embed_batch([])) == []
    assert adapter.info().loaded is False


def test_embed_query_applies_instruction_inside_each_batch() -> None:
    adapter, tokenizer, model = _adapter(
        batch_size=8, query_instruction="find passages", normalize=True
    )
    texts = [f"text-{index}" for index in range(10)]

    # embed_query — одиночный текст; проверяем батчевый путь через _encode_sync.
    vectors = adapter._encode_sync(texts, query=True)  # type: ignore[attr-defined]

    assert [len(batch) for batch in tokenizer.batches] == [8, 2]
    assert all(
        item.startswith("Instruct: find passages\nQuery:")
        for batch in tokenizer.batches
        for item in batch
    )
    assert [shape[0] for shape in model.shapes] == [8, 2]
    assert len(vectors) == 10
    assert all(
        abs(sum(value * value for value in vector) - 1.0) < 1e-6 for vector in vectors
    )


def test_manifest_qwen3_embedding_max_tokens_is_2048() -> None:
    manifest = load_manifest()

    qwen = manifest.get("qwen3-embedding-0.6b")
    minilm = manifest.get("minilm-l6-v2")
    assert qwen is not None and qwen.max_tokens == 2048
    assert minilm is not None and minilm.max_tokens == 256
