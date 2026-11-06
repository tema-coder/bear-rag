"""Тесты аддитивных правок S1-T0 (A-1…A-7).

Покрываем:

* A-1 — ``parent_kind`` в metadata маппера: ``"section"`` при непустом
  ``parent_id``, иначе ``"document"`` (сам ``parent_id`` не меняется);
* A-2/A-3 — инъекция dense-провайдера в semantic-чанкер через
  ``HybridRagChunker`` и ``get_chunker``; без инъекции — прежнее поведение;
* A-4…A-6 — локальный каталог модели не ходит в сеть: ``local_files_only``,
  ``revision`` не передаётся, ``idf.json`` читается с диска;
  ``hf_hub_download`` для локального пути не вызывается.

Ни один тест не грузит веса и не ходит в сеть: ``torch``/``transformers``
подменяются фейками, ``hf_hub_download`` — «бомбой».
"""

from __future__ import annotations

import hashlib
import math
import sys
import types
import uuid
from typing import List, Sequence

from rag_parser.api.dependencies import get_chunker
from rag_parser.api.schemas import ChunkingType
from rag_parser.chunkers.chunk_mapper import map_internal_to_architectural_chunk
from rag_parser.chunkers.hybrid import HybridRagChunker
from rag_parser.core.config import Settings
from rag_parser.core.entities import ParsedDocument
from rag_parser.core.interfaces import Chunk as InternalChunk
from rag_parser.core.ports import EmbeddingProvider, ModelInfo

TEXT = (
    "Кошки спят почти шестнадцать часов в сутки. "
    "Собаки тоже любят долгий отдых на диване. "
    "Квантовая физика описывает поведение частиц. "
    "Уравнение Шрёдингера содержит волновую функцию. "
)


# --------------------------------------------------------------------------- #
# Doubles
# --------------------------------------------------------------------------- #


class _FakeProvider(EmbeddingProvider):
    """Детерминированный провайдер без torch/HF."""

    def __init__(self, dimension: int = 8) -> None:
        self._dimension = dimension
        self.batch_calls: List[List[str]] = []

    @property
    def dimension(self) -> int:
        return self._dimension

    def _vector(self, text: str) -> List[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        values = [digest[i] / 127.5 - 1.0 for i in range(self._dimension)]
        norm = math.sqrt(sum(value * value for value in values)) or 1.0
        return [value / norm for value in values]

    def embed(self, text: str) -> List[float]:
        return self._vector(text)

    def embed_batch(self, texts: Sequence[str]) -> List[List[float]]:
        items = list(texts)
        self.batch_calls.append(items)
        return [self._vector(text) for text in items]

    def info(self) -> ModelInfo:
        return ModelInfo(
            role="dense",
            provider="qwen3",
            model_name="local/fake",
            revision=None,
            dimension=self._dimension,
            device="cpu",
            dtype="float32",
            max_tokens=None,
            loaded=True,
        )


def _internal_chunk(parent_id):
    return InternalChunk(
        index=0,
        text="Текст чанка",
        tokens=3,
        source="document",
        parent_id=parent_id,
    )


def _parsed_document(text: str) -> ParsedDocument:
    return ParsedDocument(
        document_id=uuid.uuid4(),
        text=text,
        blocks=[],
        attachments=[],
        metadata={},
    )


def _no_network(*args, **kwargs):  # noqa: ANN002, ANN003
    raise AssertionError("local model path must not touch HF Hub")


# --------------------------------------------------------------------------- #
# A-1: parent_kind
# --------------------------------------------------------------------------- #


def test_parent_kind_is_section_for_header_chunk() -> None:
    chunk = map_internal_to_architectural_chunk(
        internal_chunk=_internal_chunk("h_1"),
        document_id=uuid.uuid4(),
        document_version=1,
        sequence=0,
    )

    assert chunk.metadata["parent_kind"] == "section"
    assert chunk.metadata["parent_id"] == "h_1"


def test_parent_kind_is_document_without_header() -> None:
    document_id = uuid.uuid4()
    chunk = map_internal_to_architectural_chunk(
        internal_chunk=_internal_chunk(None),
        document_id=document_id,
        document_version=1,
        sequence=0,
    )

    assert chunk.metadata["parent_kind"] == "document"
    # A-1: fallback parent_id не изменился.
    assert chunk.metadata["parent_id"] == f"doc_{document_id}"


def test_parent_kind_in_architectural_chunking() -> None:
    document = _parsed_document(
        "# Раздел\n\nТекст под заголовком.\n\nБлок без заголовка всё ещё в разделе."
    )

    chunks = HybridRagChunker(text_strategy="token").chunk_architectural(document)

    assert chunks
    assert {chunk.metadata["parent_kind"] for chunk in chunks} == {"section"}
    assert all(chunk.metadata["parent_id"].startswith("h_") for chunk in chunks)


def test_parent_kind_document_for_text_without_headers() -> None:
    document = _parsed_document("Просто абзац без заголовков.")

    chunks = HybridRagChunker(text_strategy="token").chunk_architectural(document)

    assert chunks
    for chunk in chunks:
        assert chunk.metadata["parent_kind"] == "document"
        assert chunk.metadata["parent_id"] == f"doc_{document.document_id}"


# --------------------------------------------------------------------------- #
# A-2/A-3: инъекция dense-провайдера
# --------------------------------------------------------------------------- #


def test_hybrid_semantic_uses_injected_provider() -> None:
    provider = _FakeProvider()

    chunker = HybridRagChunker(
        text_strategy="semantic", chunk_size=200, embedding_provider=provider
    )
    chunks = chunker.chunk(TEXT)

    assert chunks
    assert provider.batch_calls, "semantic-чанкер обязан звать embed_batch провайдера"
    assert chunker.text_chunker._provider is provider


def test_hybrid_semantic_without_provider_keeps_default() -> None:
    """AC-2: без инъекции путь через кэш фабрики не изменился."""

    chunker = HybridRagChunker(text_strategy="semantic", chunk_size=200)

    assert chunker.text_chunker._provider is None


def test_get_chunker_passes_provider_to_semantic_chunker() -> None:
    provider = _FakeProvider()

    chunker = get_chunker(
        ChunkingType.SEMANTIC, chunk_size=200, overlap=20, provider=provider
    )

    assert isinstance(chunker, HybridRagChunker)
    assert chunker.text_chunker._provider is provider
    chunker.chunk(TEXT)
    assert provider.batch_calls


def test_get_chunker_without_provider_keeps_default() -> None:
    chunker = get_chunker(ChunkingType.SEMANTIC, chunk_size=200, overlap=20)

    assert isinstance(chunker, HybridRagChunker)
    assert chunker.text_chunker._provider is None


# --------------------------------------------------------------------------- #
# A-4: dense — локальный каталог
# --------------------------------------------------------------------------- #


def _install_dense_fakes(monkeypatch, captured: dict) -> None:
    class _Config:
        hidden_size = 4
        use_cache = True
        _commit_hash = None

    class _Model:
        config = _Config()

        @classmethod
        def from_pretrained(cls, model_name, **kwargs):  # noqa: ANN001, ANN003
            captured["model"] = {"model_name": model_name, **kwargs}
            return cls()

        def eval(self):  # noqa: ANN201
            return self

        def to(self, device):  # noqa: ANN001, ANN201
            return self

    class _Tokenizer:
        @staticmethod
        def from_pretrained(model_name, **kwargs):  # noqa: ANN001, ANN003
            captured["tokenizer"] = {"model_name": model_name, **kwargs}
            return object()

    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False),
        float32="float32",
        float16="float16",
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        types.SimpleNamespace(AutoModel=_Model, AutoTokenizer=_Tokenizer),
    )


def test_dense_local_path_does_not_pass_revision_or_use_hub(
    tmp_path, monkeypatch
) -> None:
    from rag_parser.infrastructure.embeddings.qwen3.provider import (
        Qwen3EmbeddingProvider,
    )

    model_dir = tmp_path / "dense-model"
    model_dir.mkdir()
    captured: dict = {}
    _install_dense_fakes(monkeypatch, captured)
    monkeypatch.setattr(
        "huggingface_hub.hf_hub_download", _no_network, raising=False
    )

    provider = Qwen3EmbeddingProvider(
        Settings(
            _env_file=None,
            EMBEDDING_MODEL_NAME=str(model_dir),
            EMBEDDING_DEVICE="cpu",
            EMBEDDING_DTYPE="float32",
        )
    )
    provider._load()

    for key in ("tokenizer", "model"):
        kwargs = captured[key]
        assert kwargs["local_files_only"] is True
        assert "revision" not in kwargs
    assert provider.info().revision is None
    assert provider.info().loaded is True


def test_dense_local_path_skips_pinned_revision_requirement(
    tmp_path, monkeypatch
) -> None:
    from rag_parser.infrastructure.embeddings.qwen3.provider import (
        Qwen3EmbeddingProvider,
    )

    model_dir = tmp_path / "dense-model"
    model_dir.mkdir()
    captured: dict = {}
    _install_dense_fakes(monkeypatch, captured)

    # Без локального пути этот флаг потребовал бы EMBEDDING_REVISION.
    provider = Qwen3EmbeddingProvider(
        Settings(
            _env_file=None,
            EMBEDDING_MODEL_NAME=str(model_dir),
            HF_REQUIRE_PINNED_REVISION=True,
        )
    )

    assert provider.info().revision is None


# --------------------------------------------------------------------------- #
# A-5: sparse — локальный каталог
# --------------------------------------------------------------------------- #


def test_sparse_local_path_reads_idf_from_directory(tmp_path, monkeypatch) -> None:
    from rag_parser.infrastructure.sparse import neural_sparse

    model_dir = tmp_path / "sparse-model"
    model_dir.mkdir()
    (model_dir / "idf.json").write_text('{"tok1": 1.5, "tok2": "2"}', encoding="utf-8")
    monkeypatch.setattr(
        "huggingface_hub.hf_hub_download", _no_network, raising=False
    )

    encoder = neural_sparse.NeuralSparseEncoder(
        Settings(_env_file=None, SPARSE_MODEL_NAME=str(model_dir)),
        provider="neural_sparse",
    )

    assert encoder._load_idf() == {"tok1": 1.5, "tok2": 2.0}
    assert encoder.info().revision is None


def test_sparse_local_tokenizer_has_no_revision(tmp_path, monkeypatch) -> None:
    from rag_parser.infrastructure.sparse import neural_sparse

    model_dir = tmp_path / "sparse-model"
    model_dir.mkdir()
    captured: dict = {}

    class _Tokenizer:
        @staticmethod
        def from_pretrained(model_name, **kwargs):  # noqa: ANN001, ANN003
            captured["model_name"] = model_name
            captured.update(kwargs)
            return object()

    monkeypatch.setattr(
        neural_sparse, "_import_transformers", lambda name, source: _Tokenizer
    )
    encoder = neural_sparse.NeuralSparseEncoder(
        Settings(_env_file=None, SPARSE_MODEL_NAME=str(model_dir)),
        provider="neural_sparse",
    )

    encoder._ensure_tokenizer()

    assert captured["model_name"] == str(model_dir)
    assert captured["local_files_only"] is True
    assert "revision" not in captured


def test_sparse_local_model_load_has_no_revision(tmp_path) -> None:
    from rag_parser.infrastructure.sparse.neural_sparse import NeuralSparseEncoder

    model_dir = tmp_path / "sparse-model"
    model_dir.mkdir()
    captured: dict = {}

    class _MaskedLM:
        @staticmethod
        def from_pretrained(model_name, **kwargs):  # noqa: ANN001, ANN003
            captured["model_name"] = model_name
            captured.update(kwargs)
            return object()

    torch = types.SimpleNamespace(float32="float32")

    NeuralSparseEncoder._from_pretrained(
        _MaskedLM,
        str(model_dir),
        torch,
        None,
        local_files_only=True,
    )

    assert captured["local_files_only"] is True
    assert "revision" not in captured


# --------------------------------------------------------------------------- #
# A-6: reranker — локальный каталог
# --------------------------------------------------------------------------- #


def test_reranker_local_path_does_not_pass_revision(tmp_path, monkeypatch) -> None:
    from rag_parser.infrastructure.rerank.qwen3.provider import Qwen3Reranker

    model_dir = tmp_path / "rerank-model"
    model_dir.mkdir()
    captured: dict = {}

    class _Config:
        use_cache = True
        _commit_hash = None

    class _Model:
        config = _Config()

        @classmethod
        def from_pretrained(cls, model_name, **kwargs):  # noqa: ANN001, ANN003
            captured["model"] = {"model_name": model_name, **kwargs}
            return cls()

        def eval(self):  # noqa: ANN201
            return self

        def to(self, device):  # noqa: ANN001, ANN201
            return self

    class _Tokenizer:
        unk_token_id = -1
        pad_token_id = 0

        @staticmethod
        def from_pretrained(model_name, **kwargs):  # noqa: ANN001, ANN003
            captured["tokenizer"] = {"model_name": model_name, **kwargs}
            return _Tokenizer()

        def convert_tokens_to_ids(self, token: str) -> int:
            return {"no": 1, "yes": 2}[token]

    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False),
        float32="float32",
        float16="float16",
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        types.SimpleNamespace(
            AutoModelForCausalLM=_Model, AutoTokenizer=_Tokenizer
        ),
    )

    reranker = Qwen3Reranker(
        Settings(_env_file=None, RERANKER_MODEL_NAME=str(model_dir))
    )
    reranker._load()

    for key in ("tokenizer", "model"):
        kwargs = captured[key]
        assert kwargs["local_files_only"] is True
        assert "revision" not in kwargs
    assert reranker.info().revision is None
    assert reranker.info().loaded is True


def test_local_paths_do_not_import_network_client(tmp_path) -> None:
    """Локальные пути не требуют ``huggingface_hub`` для idf.json."""
    from rag_parser.infrastructure.sparse import neural_sparse

    model_dir = tmp_path / "sparse-model"
    model_dir.mkdir()
    (model_dir / "idf.json").write_text('{"tok": 1.0}', encoding="utf-8")

    encoder = neural_sparse.NeuralSparseEncoder(
        Settings(_env_file=None, SPARSE_MODEL_NAME=str(model_dir)),
        provider="neural_sparse",
    )

    assert encoder._load_idf() == {"tok": 1.0}
