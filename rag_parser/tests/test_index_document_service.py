"""Тесты ``IndexDocumentService`` (REQ-8, REQ-11, REQ-20, REQ-22, A.3).

Все проверки offline: stub-провайдеры (записывают входы и считают вызовы)
+ ``InMemoryVectorStore``. Ни сети, ни весов, ни Qdrant, ни Docker.

Покрываемые группы (задача coder-I3-T4):

1. payload A.3 — все ключи, точные значения, ``text`` ≠ ``text_for_embedding``;
2. идемпотентность AC-2 (повторная индексация не растит ``points``);
3. переиндексация изменившегося контента (upsert, а не insert);
4. батчи REQ-20 (``embed_batch``/``encode_batch`` и их число);
5. вход эмбеддинга = ``text_for_embedding or text`` (A.5.1);
6. иммутабельность REQ-22 (чанки/metadata/payload);
7. ошибки: ``NoChunksError``, ``ConfigurationError``, ``ModelUnavailableError``
   без изменения хранилища;
8. изоляция сессий при ``delete`` и ``point.id`` (uuid5 от скоупа и чанка, L-02);
9. ``IndexResult`` — frozen, ``duration_ms >= 0``;
10. импорт ``rag_parser.application`` без тяжёлых зависимостей.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import List, Optional, Sequence
from uuid import UUID, uuid4, uuid5

import pytest

from rag_parser.application import IndexDocumentService, IndexResult
from rag_parser.application.index_document import POINT_NAMESPACE
from rag_parser.core.entities import Chunk
from rag_parser.core.errors import (
    ConfigurationError,
    ModelUnavailableError,
    NoChunksError,
)
from rag_parser.core.ports import (
    EmbeddingProvider,
    ModelInfo,
    RetrievalFilters,
    SparseEncoder,
    SparseVector,
    VectorPoint,
)
from rag_parser.infrastructure.vector_store import InMemoryVectorStore
from rag_parser.infrastructure.vector_store.schema import PAYLOAD_KEYS

REPO_ROOT = Path(__file__).resolve().parents[2]

DIMENSION = 8
TENANT_ID = "00000000-0000-0000-0000-000000000001"
SPACE_ID = "00000000-0000-0000-0000-000000000002"
SESSION_ID = "session-1"
OTHER_SESSION_ID = "session-2"
FILENAME = "report.docx"
MIME_TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


# --------------------------------------------------------------------------- #
# Stub-настройки и фейковые провайдеры
# --------------------------------------------------------------------------- #


def _settings(**overrides) -> SimpleNamespace:
    """Настройки как у ``Settings``, но без pydantic/``.env`` машины."""
    values = {
        "EMBEDDING_DIM": DIMENSION,
        "EMBEDDING_BATCH_SIZE": 32,
        "SPARSE_BATCH_SIZE": 8,
        "SPARSE_TOP_TERMS": 256,
        "DEFAULT_TENANT_ID": TENANT_ID,
        "DEFAULT_SPACE_ID": SPACE_ID,
        "DEFAULT_SESSION_ID": "default",
        "QDRANT_COLLECTION": "rag_test",
        "QDRANT_SPARSE_IDF": False,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _dense_vector(text: str, dimension: int = DIMENSION) -> List[float]:
    """Детерминированный конечный вектор из sha256 (не семантический)."""
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    values = [digest[index % len(digest)] / 255.0 for index in range(dimension)]
    if not any(values):  # pragma: no cover - практически недостижимо
        values[0] = 1.0
    return values


def _sparse_vector(text: str) -> SparseVector:
    """Детерминированный sparse-вектор: по одному терму на токен."""
    scores = {}
    for token in text.lower().split():
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        scores[int.from_bytes(digest[:4], "big") % 4096] = 1.0
    indices = tuple(sorted(scores))
    return SparseVector(indices=indices, values=tuple(scores[index] for index in indices))


class RecordingEmbeddingProvider(EmbeddingProvider):
    """Провайдер, записывающий входы и умеющий падать по команде."""

    def __init__(self, dimension: int = DIMENSION) -> None:
        self._dimension = dimension
        self.calls: List[List[str]] = []
        self.error: Optional[Exception] = None

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed(self, text: str) -> List[float]:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: Sequence[str]) -> List[List[float]]:
        batch = list(texts)
        self.calls.append(batch)
        if self.error is not None:
            raise self.error
        return [_dense_vector(text, self._dimension) for text in batch]

    def info(self) -> ModelInfo:
        return ModelInfo(
            role="dense",
            provider="stub",
            model_name="recording",
            revision=None,
            dimension=self._dimension,
            device="cpu",
            dtype="float32",
            max_tokens=None,
            loaded=True,
        )

    @property
    def inputs_seen(self) -> List[str]:
        return [text for batch in self.calls for text in batch]


class ShortEmbeddingProvider(RecordingEmbeddingProvider):
    """Провайдер, нарушающий контракт: векторов меньше, чем текстов."""

    def embed_batch(self, texts: Sequence[str]) -> List[List[float]]:
        self.calls.append(list(texts))
        return []


class RecordingSparseEncoder(SparseEncoder):
    """Sparse-энкодер, записывающий входы и умеющий падать по команде."""

    def __init__(self) -> None:
        self.calls: List[List[str]] = []
        self.error: Optional[Exception] = None

    def encode(self, text: str) -> SparseVector:
        return self.encode_batch([text])[0]

    def encode_batch(self, texts: Sequence[str]) -> List[SparseVector]:
        batch = list(texts)
        self.calls.append(batch)
        if self.error is not None:
            raise self.error
        return [_sparse_vector(text) for text in batch]

    def info(self) -> ModelInfo:
        return ModelInfo(
            role="sparse",
            provider="stub",
            model_name="recording",
            revision=None,
            dimension=None,
            device="cpu",
            dtype="float32",
            max_tokens=512,
            loaded=True,
        )

    @property
    def inputs_seen(self) -> List[str]:
        return [text for batch in self.calls for text in batch]


class RecordingStore(InMemoryVectorStore):
    """Хранилище, запоминающее переданные в ``upsert``/``delete`` вызовы."""

    def __init__(self, settings) -> None:  # noqa: D401 - тестовая обёртка
        super().__init__(settings)
        self.received: List[VectorPoint] = []
        self.upsert_calls: List[List[VectorPoint]] = []
        self.delete_calls: List[RetrievalFilters] = []
        self.events: List[str] = []

    def upsert(self, points: Sequence[VectorPoint]) -> int:
        self.received = list(points)
        self.upsert_calls.append(list(points))
        self.events.append("upsert")
        return super().upsert(points)

    def delete(self, filters: RetrievalFilters) -> int:
        self.delete_calls.append(filters)
        self.events.append("delete")
        return super().delete(filters)


# --------------------------------------------------------------------------- #
# Хелперы
# --------------------------------------------------------------------------- #


def _make_chunk(
    document_id: UUID,
    *,
    version: int = 1,
    sequence: int = 0,
    text: str = "текст чанка",
    text_for_embedding: Optional[str] = None,
    metadata: Optional[dict] = None,
    chunk_id: Optional[UUID] = None,
) -> Chunk:
    """Архитектурный ``Chunk`` с metadata-конвенцией BEAR."""
    if metadata is None:
        metadata = {
            "block_type": "text",
            "parent_id": "h_1",
            "breadcrumb": "Раздел 1",
            "chunk_order": sequence,
        }
    return Chunk(
        id=chunk_id if chunk_id is not None else uuid4(),
        document_id=document_id,
        document_version=version,
        sequence=sequence,
        text=text,
        token_count=len(text.split()),
        text_for_embedding=text_for_embedding,
        metadata=metadata,
    )


def _chunks(document_id: UUID, count: int, *, version: int = 1) -> List[Chunk]:
    return [
        _make_chunk(
            document_id,
            version=version,
            sequence=index,
            text=f"текст чанка номер {index}",
        )
        for index in range(count)
    ]


def _chunks_with_fixed_ids(document_id: UUID, count: int) -> List[Chunk]:
    """Чанки с предсказуемыми id: один и тот же набор для двух сессий (L-02)."""
    return [
        _make_chunk(
            document_id,
            sequence=index,
            text=f"общий текст чанка номер {index}",
            chunk_id=UUID(f"00000000-0000-0000-0000-{index + 1:012d}"),
        )
        for index in range(count)
    ]


def _expected_point_id(
    chunk: Chunk,
    *,
    session_id: str = SESSION_ID,
    tenant_id: str = TENANT_ID,
    space_id: str = SPACE_ID,
) -> UUID:
    """Эталонная схема id точки: ``uuid5`` от полного скоупа и ``chunk.id``."""
    return uuid5(
        POINT_NAMESPACE,
        f"{tenant_id}:{space_id}:{session_id}:{chunk.id}",
    )



class Harness:
    """Собранный сервис + доступ к фейкам и статистике хранилища."""

    def __init__(
        self,
        *,
        settings: Optional[SimpleNamespace] = None,
        embedding: Optional[EmbeddingProvider] = None,
        sparse: Optional[SparseEncoder] = None,
        store=None,
    ) -> None:
        self.settings = settings if settings is not None else _settings()
        self.embedding = (
            embedding if embedding is not None else RecordingEmbeddingProvider()
        )
        self.sparse = sparse if sparse is not None else RecordingSparseEncoder()
        self.store = store if store is not None else InMemoryVectorStore(self.settings)
        self.service = IndexDocumentService(
            self.embedding, self.sparse, self.store, self.settings
        )

    def index(
        self,
        document_id,
        chunks: Sequence[Chunk],
        *,
        session_id: str = SESSION_ID,
        filename: str = FILENAME,
        mime_type: Optional[str] = MIME_TYPE,
        document_version: int = 1,
    ) -> IndexResult:
        return self.service.execute(
            str(document_id),
            chunks,
            session_id,
            filename,
            mime_type,
            document_version,
        )

    def stats(self, session_id: str = SESSION_ID):
        return self.store.stats(RetrievalFilters.scoped(session_id, TENANT_ID, SPACE_ID))

    def payload_for(self, chunk: Chunk, *, session_id: str = SESSION_ID) -> dict:
        """Достаёт payload точки через публичный ``search`` (не приватные поля)."""
        query = _dense_vector(chunk.text_for_embedding or chunk.text)
        hits = self.store.search(
            query,
            RetrievalFilters.scoped(
                session_id,
                TENANT_ID,
                SPACE_ID,
                document_id=str(chunk.document_id),
            ),
            top_k=1000,
        )
        for hit in hits:
            if hit.payload.get("chunk_id") == str(chunk.id):
                return hit.payload
        raise AssertionError(f"point for chunk {chunk.id} not found in store")

    def payloads_for_document(
        self, document_id, *, session_id: str = SESSION_ID
    ) -> List[dict]:
        """Все payload точек документа в сессии — тоже через публичный ``search``.

        Запрос-вектор не влияет на состав выдачи (``top_k`` покрывает документ),
        поэтому берётся детерминированный вектор от id документа.
        """
        hits = self.store.search(
            _dense_vector(str(document_id)),
            RetrievalFilters.scoped(
                session_id,
                TENANT_ID,
                SPACE_ID,
                document_id=str(document_id),
            ),
            top_k=1000,
        )
        return [hit.payload for hit in hits]


# --------------------------------------------------------------------------- #
# 1. Payload A.3 и счётчики результата
# --------------------------------------------------------------------------- #


class TestPayload:
    """Payload точки — ровно таблица A.3, без перестановки текстов."""

    def test_indexed_matches_chunks_and_stats(self) -> None:
        document_id = uuid4()
        chunks = _chunks(document_id, 3)
        harness = Harness()

        result = harness.index(document_id, chunks)

        assert result.indexed == len(chunks)
        assert harness.stats().points == len(chunks)
        assert result.document_id == str(document_id)
        assert result.session_id == SESSION_ID
        assert result.collection == "rag_test"

    def test_payload_has_every_a3_key_with_exact_values(self) -> None:
        document_id = uuid4()
        enriched = _make_chunk(
            document_id,
            sequence=0,
            text="raw текст абзаца",
            text_for_embedding="Раздел 1 > raw текст абзаца",
        )
        plain = _make_chunk(
            document_id,
            sequence=1,
            text="| A | B |\n|---|---|\n| 1 | 2 |",
            metadata={
                "block_type": "table",
                "parent_id": "h_2",
                "breadcrumb": None,
                "chunk_order": 7,
            },
        )
        harness = Harness()

        harness.index(document_id, [enriched, plain])

        first = harness.payload_for(enriched)
        assert set(first) == set(PAYLOAD_KEYS)
        assert first == {
            "chunk_id": str(enriched.id),
            "document_id": str(document_id),
            "document_version": 1,
            "sequence": 0,
            "session_id": SESSION_ID,
            "tenant_id": TENANT_ID,
            "space_id": SPACE_ID,
            "block_type": "text",
            "parent_id": "h_1",
            "breadcrumb": "Раздел 1",
            "chunk_order": 0,
            "token_count": len(enriched.text.split()),
            "mime_type": MIME_TYPE,
            "filename": FILENAME,
            "text": "raw текст абзаца",
            "text_for_embedding": "Раздел 1 > raw текст абзаца",
        }
        # Тексты не перепутаны: raw лежит в text, обогащённый — в отдельном ключе.
        assert first["text"] != first["text_for_embedding"]

        second = harness.payload_for(plain)
        assert set(second) == set(PAYLOAD_KEYS)
        assert second["block_type"] == "table"
        assert second["parent_id"] == "h_2"
        assert second["breadcrumb"] is None
        assert second["chunk_order"] == 7
        assert second["text_for_embedding"] is None
        assert second["text"] == "| A | B |\n|---|---|\n| 1 | 2 |"

    def test_mime_type_none_is_preserved(self) -> None:
        document_id = uuid4()
        chunks = _chunks(document_id, 1)
        harness = Harness()

        harness.index(document_id, chunks, mime_type=None)

        assert harness.payload_for(chunks[0])["mime_type"] is None

    def test_payload_document_version_matches_argument(self) -> None:
        """A.3: ``document_version`` точки равен переданному аргументу."""
        document_id = uuid4()
        chunks = _chunks(document_id, 3, version=4)
        harness = Harness()

        harness.index(document_id, chunks, document_version=4)

        payloads = harness.payloads_for_document(document_id)
        assert len(payloads) == len(chunks)
        assert {payload["document_version"] for payload in payloads} == {4}

    def test_missing_metadata_keys_become_none(self) -> None:
        """A.3: нет ключа в ``metadata`` → ``None``, а не ``KeyError``/``"None"``."""
        document_id = uuid4()
        chunk = _make_chunk(document_id, metadata={})
        harness = Harness()

        harness.index(document_id, [chunk])

        payload = harness.payload_for(chunk)
        assert set(payload) == set(PAYLOAD_KEYS)
        for key in ("block_type", "parent_id", "breadcrumb", "chunk_order"):
            assert payload[key] is None, key
        assert chunk.metadata == {}


# --------------------------------------------------------------------------- #
# 2-3. Идемпотентность и переиндексация
# --------------------------------------------------------------------------- #


class TestIdempotency:
    """AC-2: повторная индексация того же документа не растит коллекцию."""

    def test_second_execute_reports_deleted_and_keeps_points(self) -> None:
        document_id = uuid4()
        chunks = _chunks(document_id, 4)
        harness = Harness()

        first = harness.index(document_id, chunks)
        second = harness.index(document_id, chunks)

        assert first.deleted == 0
        assert second.deleted == len(chunks)
        assert second.indexed == len(chunks)
        assert harness.stats().points == len(chunks)

    def test_reindex_changed_content_updates_payload(self) -> None:
        document_id = uuid4()
        original = _make_chunk(document_id, sequence=0, text="старый текст")
        harness = Harness()
        harness.index(document_id, [original])

        changed = dataclasses.replace(original, text="новый текст")
        harness.index(document_id, [changed])

        assert harness.stats().points == 1
        assert harness.payload_for(changed)["text"] == "новый текст"

    def test_reindex_new_chunk_ids_do_not_duplicate(self) -> None:
        """Переиндексация с новыми id (новая версия чанков) заменяет документ."""
        document_id = uuid4()
        harness = Harness()
        harness.index(document_id, _chunks(document_id, 3))
        fresh = _chunks(document_id, 5)

        result = harness.index(document_id, fresh)

        assert result.deleted == 3
        assert harness.stats().points == 5

    def test_new_version_removes_previous_version_points(self) -> None:
        """REQ-8/ADR-002: переиндексация документа вытесняет точки прошлой версии.

        Скоуп ``delete`` — ``session_id`` + ``document_id`` без версии, поэтому
        после индексации ``v2`` точек ``v1`` не остаётся (это ожидаемо, а не
        утечка): версия — атрибут точки в payload, а не ключ удаления.
        """
        document_id = uuid4()
        harness = Harness()
        harness.index(document_id, _chunks(document_id, 3), document_version=1)

        result = harness.index(
            document_id, _chunks(document_id, 3, version=2), document_version=2
        )

        assert result.deleted == 3
        assert harness.stats().points == 3
        payloads = harness.payloads_for_document(document_id)
        assert len(payloads) == 3
        assert {payload["document_version"] for payload in payloads} == {2}
        assert 1 not in {payload["document_version"] for payload in payloads}


# --------------------------------------------------------------------------- #
# 4-5. Батчи и вход эмбеддинга
# --------------------------------------------------------------------------- #


class TestBatching:
    """REQ-20: провайдеры вызываются батчами из настроек."""

    def test_batches_follow_settings(self) -> None:
        document_id = uuid4()
        chunks = _chunks(document_id, 100)
        harness = Harness(
            settings=_settings(EMBEDDING_BATCH_SIZE=32, SPARSE_BATCH_SIZE=8)
        )

        result = harness.index(document_id, chunks)

        assert [len(batch) for batch in harness.embedding.calls] == [32, 32, 32, 4]
        assert len(harness.sparse.calls) == 13
        assert result.embedded_batches == 4
        assert result.sparse_batches == 13
        assert result.indexed == 100
        assert harness.stats().points == 100

    def test_every_text_is_embedded_once_in_chunk_order(self) -> None:
        document_id = uuid4()
        chunks = _chunks(document_id, 100)
        harness = Harness(
            settings=_settings(EMBEDDING_BATCH_SIZE=32, SPARSE_BATCH_SIZE=8)
        )

        harness.index(document_id, chunks)

        expected = [chunk.text for chunk in chunks]
        assert harness.embedding.inputs_seen == expected
        assert harness.sparse.inputs_seen == expected
        assert len(harness.embedding.inputs_seen) == 100

    @pytest.mark.parametrize("field", ["EMBEDDING_BATCH_SIZE", "SPARSE_BATCH_SIZE"])
    def test_non_positive_batch_size_is_rejected(self, field: str) -> None:
        document_id = uuid4()
        harness = Harness(settings=_settings(**{field: 0}))

        with pytest.raises(ConfigurationError, match=field):
            harness.index(document_id, _chunks(document_id, 2))

        assert harness.stats().points == 0

    @pytest.mark.parametrize("field", ["EMBEDDING_BATCH_SIZE", "SPARSE_BATCH_SIZE"])
    def test_non_integer_batch_size_is_rejected(self, field: str) -> None:
        document_id = uuid4()
        harness = Harness(settings=_settings(**{field: "many"}))

        with pytest.raises(ConfigurationError, match=field):
            harness.index(document_id, _chunks(document_id, 2))

        assert harness.stats().points == 0


class TestEmbeddingInput:
    """A.5.1: вход эмбеддинга — ``text_for_embedding or text``."""

    def test_provider_receives_enriched_text_when_present(self) -> None:
        document_id = uuid4()
        enriched = _make_chunk(
            document_id,
            sequence=0,
            text="raw",
            text_for_embedding="Раздел 1 > raw",
        )
        plain = _make_chunk(document_id, sequence=1, text="только raw")
        harness = Harness()

        harness.index(document_id, [enriched, plain])

        assert harness.embedding.inputs_seen == ["Раздел 1 > raw", "только raw"]
        assert harness.sparse.inputs_seen == ["Раздел 1 > raw", "только raw"]

    def test_dense_vector_is_built_from_embedding_text(self) -> None:
        """В хранилище лежит вектор обогащённого текста, а не raw."""
        document_id = uuid4()
        chunk = _make_chunk(
            document_id, text="raw", text_for_embedding="Раздел 1 > raw"
        )
        harness = Harness()

        harness.index(document_id, [chunk])

        assert harness.payload_for(chunk)["text"] == "raw"
        hits = harness.store.search(
            _dense_vector("Раздел 1 > raw"),
            RetrievalFilters.scoped(SESSION_ID, TENANT_ID, SPACE_ID),
            top_k=1,
        )
        assert [hit.payload["chunk_id"] for hit in hits] == [str(chunk.id)]


# --------------------------------------------------------------------------- #
# 6. Иммутабельность (REQ-22)
# --------------------------------------------------------------------------- #


class TestImmutability:
    """Сервис не мутирует входные чанки и строит новый payload на точку."""

    def test_chunks_and_metadata_are_unchanged(self) -> None:
        document_id = uuid4()
        chunks = [_make_chunk(document_id, sequence=index) for index in range(3)]
        chunks[0].metadata["attachments"] = []
        before_chunks = list(chunks)
        before_metadata = [copy.deepcopy(chunk.metadata) for chunk in chunks]
        before_fields = [copy.deepcopy(chunk) for chunk in chunks]

        Harness().index(document_id, chunks)

        assert list(chunks) is not before_chunks
        assert list(chunks) == before_chunks
        assert all(
            chunk is original for chunk, original in zip(chunks, before_chunks)
        )
        for chunk, metadata, snapshot in zip(chunks, before_metadata, before_fields):
            assert chunk.metadata == metadata
            assert chunk.text == snapshot.text
            assert chunk.text_for_embedding == snapshot.text_for_embedding
            assert chunk.document_version == snapshot.document_version
            assert chunk.sequence == snapshot.sequence

    def test_payload_is_a_new_dict_per_point(self) -> None:
        document_id = uuid4()
        store = RecordingStore(_settings())
        harness = Harness(store=store)
        chunks = _chunks(document_id, 3)

        harness.index(document_id, chunks)

        payloads = [point.payload for point in store.received]
        assert len({id(payload) for payload in payloads}) == len(payloads)
        for point, chunk in zip(store.received, chunks):
            assert point.payload is not chunk.metadata
            assert set(point.payload) == set(PAYLOAD_KEYS)

    def test_mutating_one_payload_does_not_touch_neighbours(self) -> None:
        """REQ-22: payload-ы точек не разделяют состояние."""
        document_id = uuid4()
        store = RecordingStore(_settings())
        harness = Harness(store=store)
        chunks = _chunks(document_id, 3)

        harness.index(document_id, chunks)

        first, second = store.received[0], store.received[1]
        before_second = dict(second.payload)
        first.payload["text"] = "мутация"
        first.payload["block_type"] = "table"

        assert second.payload == before_second
        assert second.payload["text"] == chunks[1].text
        assert second.payload["block_type"] == "text"

    def test_mutating_payload_does_not_change_chunk(self) -> None:
        document_id = uuid4()
        chunk = _make_chunk(document_id, text="исходный текст")
        store = RecordingStore(_settings())
        harness = Harness(store=store)

        harness.index(document_id, [chunk])
        point = store.received[0]
        point.payload["text"] = "мутация payload"
        point.payload["breadcrumb"] = "мутация breadcrumb"

        assert chunk.text == "исходный текст"
        assert chunk.metadata["breadcrumb"] == "Раздел 1"
        assert "text" not in chunk.metadata
        # Хранилище тоже не пострадало: у него своя копия payload.
        assert harness.payload_for(chunk)["text"] == "исходный текст"


# --------------------------------------------------------------------------- #
# 7. Ошибки и атомарность
# --------------------------------------------------------------------------- #


class TestErrors:
    """Валидация до побочных эффектов; ошибка провайдера не трогает хранилище."""

    def test_empty_chunks_raises_no_chunks_error(self) -> None:
        store = RecordingStore(_settings())
        harness = Harness(store=store)

        with pytest.raises(NoChunksError):
            harness.index(uuid4(), [])

        assert harness.stats().points == 0
        assert harness.embedding.calls == []
        assert harness.sparse.calls == []
        # 0 обращений к хранилищу: delete/upsert не вызывались (spy, а не «пусто»).
        assert store.delete_calls == []
        assert store.upsert_calls == []

    @pytest.mark.parametrize("session_id", ["", "   ", "\t\n"])
    def test_blank_session_id_is_rejected(self, session_id: str) -> None:
        document_id = uuid4()
        store = RecordingStore(_settings())
        harness = Harness(store=store)

        with pytest.raises(ConfigurationError, match="session_id"):
            harness.index(document_id, _chunks(document_id, 2), session_id=session_id)

        assert harness.embedding.calls == []
        assert harness.stats().points == 0
        assert store.delete_calls == []
        assert store.upsert_calls == []

    def test_foreign_document_id_is_rejected(self) -> None:
        document_id = uuid4()
        foreign = _make_chunk(uuid4(), sequence=0)
        store = RecordingStore(_settings())
        harness = Harness(store=store)

        with pytest.raises(ConfigurationError, match="document"):
            harness.index(document_id, [foreign])

        assert harness.stats().points == 0
        assert harness.embedding.calls == []
        assert store.delete_calls == []
        assert store.upsert_calls == []

    def test_foreign_document_version_is_rejected(self) -> None:
        document_id = uuid4()
        stale = _make_chunk(document_id, version=1)
        harness = Harness()

        with pytest.raises(ConfigurationError, match="document_version"):
            harness.index(document_id, [stale], document_version=2)

        assert harness.stats().points == 0

    @pytest.mark.parametrize("text", ["", "   ", "\n\t"])
    def test_blank_chunk_text_is_rejected(self, text: str) -> None:
        document_id = uuid4()
        chunk = _make_chunk(document_id, text=text)
        harness = Harness()

        with pytest.raises(ConfigurationError, match="empty text"):
            harness.index(document_id, [chunk])

        assert harness.stats().points == 0

    @pytest.mark.parametrize("provider", ["embedding", "sparse"])
    def test_model_unavailable_leaves_store_untouched(self, provider: str) -> None:
        document_id = uuid4()
        chunks = _chunks(document_id, 2)
        store = RecordingStore(_settings())
        harness = Harness(store=store)
        harness.index(document_id, chunks)
        before = harness.stats().points
        store.delete_calls.clear()
        store.upsert_calls.clear()

        error = ModelUnavailableError(
            "weights are not available", role="dense", model_name="stub"
        )
        if provider == "embedding":
            harness.embedding.error = error
        else:
            harness.sparse.error = error

        with pytest.raises(ModelUnavailableError) as excinfo:
            harness.index(document_id, chunks)

        assert excinfo.value is error
        # Ничего не удалено и не записано: векторы считаются до мутации.
        assert harness.stats().points == before == len(chunks)
        assert store.delete_calls == []
        assert store.upsert_calls == []
        assert harness.payload_for(chunks[0])["text"] == chunks[0].text

    def test_misaligned_embedding_output_is_rejected(self) -> None:
        document_id = uuid4()
        harness = Harness(embedding=ShortEmbeddingProvider())

        with pytest.raises(ConfigurationError, match="embed_batch"):
            harness.index(document_id, _chunks(document_id, 2))

        assert harness.stats().points == 0

    def test_validation_happens_before_provider_calls(self) -> None:
        """Чужой чанк ловится до эмбеддинга: не тратим GPU на невалидный вход."""
        document_id = uuid4()
        harness = Harness()

        with pytest.raises(ConfigurationError):
            harness.index(
                document_id,
                [_make_chunk(document_id), _make_chunk(uuid4(), sequence=1)],
            )

        assert harness.embedding.calls == []
        assert harness.sparse.calls == []


# --------------------------------------------------------------------------- #
# 8. Изоляция сессий
# --------------------------------------------------------------------------- #


class TestSessionIsolation:
    """``delete`` скоупится по ``session_id`` и не трогает соседние сессии."""

    def test_indexing_in_other_session_keeps_first_session_points(self) -> None:
        document_id = uuid4()
        first_session = _chunks(document_id, 2)
        second_session = _chunks(document_id, 3)
        harness = Harness()

        harness.index(document_id, first_session, session_id=SESSION_ID)
        result = harness.index(document_id, second_session, session_id=OTHER_SESSION_ID)

        assert result.deleted == 0
        assert harness.stats(SESSION_ID).points == 2
        assert harness.stats(OTHER_SESSION_ID).points == 3
        assert (
            harness.payload_for(first_session[0], session_id=SESSION_ID)["session_id"]
            == SESSION_ID
        )

    def test_reindex_in_second_session_does_not_delete_first(self) -> None:
        document_id = uuid4()
        harness = Harness()
        harness.index(document_id, _chunks(document_id, 2), session_id=SESSION_ID)

        harness.index(document_id, _chunks(document_id, 1), session_id=OTHER_SESSION_ID)
        harness.index(document_id, _chunks(document_id, 1), session_id=OTHER_SESSION_ID)

        assert harness.stats(SESSION_ID).points == 2
        assert harness.stats(OTHER_SESSION_ID).points == 1

    def test_version_reindex_in_one_session_keeps_other_session(self) -> None:
        """Версионный ``delete`` не выходит за пределы своей сессии (REQ-8)."""
        document_id = uuid4()
        harness = Harness()
        harness.index(document_id, _chunks(document_id, 2), document_version=1)
        harness.index(
            document_id,
            _chunks(document_id, 2),
            session_id=OTHER_SESSION_ID,
            document_version=1,
        )

        harness.index(
            document_id, _chunks(document_id, 3, version=2), document_version=2
        )

        assert harness.stats(SESSION_ID).points == 3
        assert harness.stats(OTHER_SESSION_ID).points == 2
        other_payloads = harness.payloads_for_document(
            document_id, session_id=OTHER_SESSION_ID
        )
        assert {payload["document_version"] for payload in other_payloads} == {1}


class TestSessionScopedPointIds:
    """``point.id`` = uuid5(tenant, space, session, chunk.id): сессии изолированы.

    Одинаковые чанки (совпадающие ``chunk.id``), проиндексированные в двух
    сессиях, — это разные точки: ``upsert`` второй сессии не перезаписывает
    первую (L-02 аудита I3-T4).
    """

    def test_identical_chunks_in_two_sessions_are_two_point_sets(self) -> None:
        document_id = uuid4()
        chunks = _chunks_with_fixed_ids(document_id, 3)
        store = RecordingStore(_settings())
        harness = Harness(store=store)

        harness.index(
            document_id, chunks, session_id=SESSION_ID, filename="first.docx"
        )
        result = harness.index(
            document_id, chunks, session_id=OTHER_SESSION_ID, filename="second.docx"
        )

        first_ids = {point.id for point in store.upsert_calls[0]}
        second_ids = {point.id for point in store.upsert_calls[1]}
        # 2 сессии × N одинаковых чанков → 2N различных точек, 0 перезаписей.
        assert len(first_ids) == len(second_ids) == len(chunks)
        assert first_ids.isdisjoint(second_ids)
        assert result.deleted == 0
        assert harness.stats(SESSION_ID).points == len(chunks)
        assert harness.stats(OTHER_SESSION_ID).points == len(chunks)
        assert (
            harness.stats(SESSION_ID).points + harness.stats(OTHER_SESSION_ID).points
            == 2 * len(chunks)
        )

        # Payload каждой сессии — свой: filename, session_id и исходный chunk_id.
        for session_id, filename in (
            (SESSION_ID, "first.docx"),
            (OTHER_SESSION_ID, "second.docx"),
        ):
            payloads = harness.payloads_for_document(
                document_id, session_id=session_id
            )
            assert len(payloads) == len(chunks)
            assert {payload["filename"] for payload in payloads} == {filename}
            assert {payload["session_id"] for payload in payloads} == {session_id}
            assert {payload["chunk_id"] for payload in payloads} == {
                str(chunk.id) for chunk in chunks
            }

    def test_point_id_is_deterministic_across_reindex_in_same_session(self) -> None:
        document_id = uuid4()
        chunks = _chunks_with_fixed_ids(document_id, 4)
        store = RecordingStore(_settings())
        harness = Harness(store=store)

        harness.index(document_id, chunks)
        first_ids = {point.id for point in store.upsert_calls[0]}
        harness.index(document_id, chunks)
        second_ids = {point.id for point in store.upsert_calls[1]}

        assert second_ids == first_ids
        assert harness.stats().points == len(chunks)
        # id не случайны: каждый выводится из скоупа и chunk.id.
        assert first_ids == {
            _expected_point_id(chunk, session_id=SESSION_ID) for chunk in chunks
        }

    def test_payload_chunk_id_is_raw_while_point_id_is_scoped(self) -> None:
        document_id = uuid4()
        chunk = _chunks_with_fixed_ids(document_id, 1)[0]
        store = RecordingStore(_settings())

        Harness(store=store).index(document_id, [chunk])

        point = store.received[0]
        assert point.payload["chunk_id"] == str(chunk.id)
        assert point.id == _expected_point_id(chunk, session_id=SESSION_ID)
        assert point.id != chunk.id

    def test_other_session_changes_point_id_only(self) -> None:
        """Смена сессии меняет id точки, но payload["chunk_id"] остаётся прежним."""
        document_id = uuid4()
        chunk = _chunks_with_fixed_ids(document_id, 1)[0]
        store = RecordingStore(_settings())
        harness = Harness(store=store)

        harness.index(document_id, [chunk], session_id=SESSION_ID)
        harness.index(document_id, [chunk], session_id=OTHER_SESSION_ID)

        first, second = store.upsert_calls[0][0], store.upsert_calls[1][0]
        assert first.id == _expected_point_id(chunk, session_id=SESSION_ID)
        assert second.id == _expected_point_id(chunk, session_id=OTHER_SESSION_ID)
        assert first.id != second.id
        assert first.payload["chunk_id"] == second.payload["chunk_id"] == str(chunk.id)

    def test_point_id_includes_tenant_and_space(self) -> None:
        """Скоуп id — tenant:space:session:chunk, как в решении архитектора."""
        document_id = uuid4()
        chunk = _chunks_with_fixed_ids(document_id, 1)[0]
        other_tenant = "00000000-0000-0000-0000-000000000009"
        other_space = "00000000-0000-0000-0000-00000000000a"
        store = RecordingStore(_settings())
        first = Harness(store=store)
        second = Harness(
            settings=_settings(
                DEFAULT_TENANT_ID=other_tenant, DEFAULT_SPACE_ID=other_space
            ),
            store=store,
        )

        first.index(document_id, [chunk], session_id=SESSION_ID)
        second.index(document_id, [chunk], session_id=SESSION_ID)

        first_id = store.upsert_calls[0][0].id
        second_id = store.upsert_calls[1][0].id
        assert first_id == _expected_point_id(chunk, session_id=SESSION_ID)
        assert second_id == _expected_point_id(
            chunk,
            session_id=SESSION_ID,
            tenant_id=other_tenant,
            space_id=other_space,
        )
        assert first_id != second_id
        assert (
            store.stats(
                RetrievalFilters.scoped(SESSION_ID, TENANT_ID, SPACE_ID)
            ).points
            == 1
        )
        assert (
            store.stats(
                RetrievalFilters.scoped(SESSION_ID, other_tenant, other_space)
            ).points
            == 1
        )


class TestDeleteScope:
    """Скоуп ``delete``: ``session_id`` + ``document_id`` (+ tenant/space), без версии."""

    def test_delete_filter_carries_full_scope(self) -> None:
        document_id = uuid4()
        store = RecordingStore(_settings())
        harness = Harness(store=store)

        harness.index(
            document_id, _chunks(document_id, 2, version=3), document_version=3
        )

        assert len(store.delete_calls) == 1
        filters = store.delete_calls[0]
        assert filters.session_id == SESSION_ID
        assert filters.tenant_id == TENANT_ID
        assert filters.space_id == SPACE_ID
        assert filters.document_id == str(document_id)
        # REQ-8: версия не входит в ключ удаления — иначе прошлая версия
        # документа осталась бы в коллекции рядом с новой.
        assert filters.document_version is None
        assert filters.block_types == ()

    def test_reindex_does_not_touch_other_document_in_same_session(self) -> None:
        """``delete`` ограничен ``document_id``: соседний документ не затронут."""
        document_id = uuid4()
        other_document_id = uuid4()
        harness = Harness()
        harness.index(other_document_id, _chunks(other_document_id, 2), document_version=1)
        harness.index(document_id, _chunks(document_id, 1), document_version=1)

        harness.index(
            document_id, _chunks(document_id, 2, version=2), document_version=2
        )

        assert harness.stats().points == 4
        assert len(harness.payloads_for_document(other_document_id)) == 2
        assert len(harness.payloads_for_document(document_id)) == 2

    def test_delete_precedes_upsert(self) -> None:
        """Порядок «delete → upsert» (REQ-8): иначе повторная индексация дублирует."""
        document_id = uuid4()
        store = RecordingStore(_settings())
        harness = Harness(store=store)

        harness.index(document_id, _chunks(document_id, 2))

        assert store.events == ["delete", "upsert"]


# --------------------------------------------------------------------------- #
# 9. IndexResult
# --------------------------------------------------------------------------- #


class TestIndexResult:
    """DTO результата: frozen и неотрицательная длительность."""

    def test_result_is_frozen_and_has_duration(self) -> None:
        document_id = uuid4()
        harness = Harness()

        result = harness.index(document_id, _chunks(document_id, 2))

        assert isinstance(result, IndexResult)
        assert result.duration_ms >= 0.0
        assert isinstance(result.duration_ms, float)
        with pytest.raises(dataclasses.FrozenInstanceError):
            result.indexed = 0  # type: ignore[misc]

    def test_duration_is_positive_for_real_work(self) -> None:
        document_id = uuid4()
        result = Harness().index(document_id, _chunks(document_id, 5))
        assert result.duration_ms > 0.0


# --------------------------------------------------------------------------- #
# 10. Импорт application-слоя без тяжёлых зависимостей
# --------------------------------------------------------------------------- #


HEAVY_MODULES = ("torch", "transformers", "qdrant_client", "numpy")


def test_application_import_does_not_load_heavy_modules() -> None:
    """``import rag_parser.application`` — без torch/transformers/qdrant/numpy."""
    code = (
        "import sys, rag_parser.application as a; "
        "print(','.join(m for m in %r if m in sys.modules))" % (HEAVY_MODULES,)
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    loaded = [name for name in result.stdout.strip().split(",") if name]
    assert loaded == [], f"application import pulled: {loaded}"
