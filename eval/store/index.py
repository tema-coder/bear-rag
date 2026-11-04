"""Cold-индексация корпуса E2 в изолированную eval-коллекцию (REQ-6/11/14).

Источник чанков — артефакты E2 ``chunks/<document_id>.<chunker>.json``.
Повторный чанкинг здесь **запрещён**: ``Chunk.id`` восстанавливается из
``chunk_id`` артефакта (``UUID(chunk_id)``), иначе id точек Qdrant
(``uuid5`` от скоупа и ``chunk.id``) разойдутся между прогонами и сломают
warm-skip/AC-10.

Warm-gate (AC-2, research-05 §2.5) — четыре условия одновременно:
``collection_exists``, ``verify_eval_collection`` (dim/distance/sparse/HNSW/
``metadata.config_hash``), ``count(exact=True) == N`` и каноничное имя.
Только тогда ``indexed=0`` и ни одного ``upsert``. Расхождение числа точек —
``ConfigurationError`` с подсказкой ``--rebuild-index``; пересоздание
коллекции только по явному флагу.

``session_id`` выводится из ``config_hash`` (``eval-<hash[:16]>``), а не из
времени: warm-повтор и последующий retrieval (E3-T3) обязаны попадать в тот
же скоуп точек. ``tenant_id``/``space_id`` берутся из ``Settings`` и
записываются в ``run.json``.

Тексты документов и эмбеддинги в логи/``run.json`` не попадают: только
идентификаторы, счётчики и параметры. ``rag_parser/`` не изменяется.
"""

from __future__ import annotations

import hashlib
import mimetypes
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final
from uuid import UUID

from eval.config import EvalConfig, make_run_id
from eval.datasets.extract import sanitize_message
from eval.errors import EvalConfigError, EvalDataError
from eval.harness.composition import EvalStack
from eval.io.jsonl import read_json, read_jsonl, write_json, write_jsonl
from eval.runtime import peak_rss_mb, versions
from eval.store.client import is_local_client, qdrant_call
from eval.store.collection import (
    EVAL_PREFIX,
    CollectionActuals,
    create_eval_collection,
    delete_eval_collections,
    ensure_payload_indexes,
    read_collection_actuals,
    require_eval_name,
    verify_eval_collection,
)
from eval.store.isolation import RAG_DEV_COLLECTION, collection_counts
from eval.weights import model_weights
from rag_parser.core.entities import Chunk
from rag_parser.core.errors import ConfigurationError

__all__ = [
    "BLOCK_TYPES",
    "CHUNKS_DIRNAME",
    "DOCUMENT_VERSION",
    "INDEX_STAGE",
    "IndexRun",
    "index_corpus",
    "load_chunks",
]

#: Стадия для записей ``failures.jsonl`` этой задачи.
INDEX_STAGE: Final[str] = "index"

#: Разрешённые типы блоков архитектурного ``Chunk`` (A.2). Неизвестный тип —
#: конфигурационная ошибка, а не тихий дефолт ``text``.
BLOCK_TYPES: Final[frozenset[str]] = frozenset({"text", "table"})

#: Каталог артефактов чанков внутри ``eval/datasets/local``.
CHUNKS_DIRNAME: Final[str] = "chunks"

#: Версия документа: eval-корпус индексируется одной версией (REQ-8).
DOCUMENT_VERSION: Final[int] = 1

#: Предел сообщения в ``failures.jsonl`` (совпадает с E2).
_MESSAGE_LIMIT: Final[int] = 2048


@dataclass(frozen=True, slots=True)
class IndexRun:
    """Итог ``index_corpus``: артефакт, ``run.json`` и факт cold/warm."""

    run_id: str
    out_dir: Path
    run: Mapping[str, Any]
    collection: CollectionActuals
    cold: bool
    indexed: int


def _artifact_candidates(paths: Any) -> tuple[Path, ...]:
    """Нормализует ``paths`` в кандидатов-файлы артефактов.

    Поддерживаются один путь, каталог ``chunks/`` (берутся ``*.json``) и
    последовательность путей. Каталог удобен вызывающему: ``load_chunks`` сам
    выбирает артефакт нужного документа/чанкера по имени.
    """
    if isinstance(paths, (str, Path)):
        single = Path(paths)
        if single.is_dir():
            return tuple(sorted(single.glob("*.json")))
        return (single,)
    if isinstance(paths, (bytes, bytearray)):
        raise EvalConfigError("paths must be a path or a sequence of paths")
    try:
        return tuple(Path(item) for item in paths)
    except TypeError as exc:
        raise EvalConfigError(
            "paths must be a path or a sequence of paths"
        ) from exc


def _select_artifact(
    candidates: Sequence[Path], *, document_id: str, chunker: str
) -> Path:
    """Выбирает ``<document_id>.<chunker>.json`` либо единственный путь.

    Raises:
        EvalDataError: артефакт не найден.
    """
    expected = f"{document_id}.{chunker}.json"
    for candidate in candidates:
        if candidate.name == expected and candidate.is_file():
            return candidate
    if len(candidates) == 1 and candidates[0].is_file():
        return candidates[0]
    raise EvalDataError(
        f"chunk artifact {expected!r} not found for document {document_id!r}"
    )


def _chunk_from_record(
    record: Mapping[str, Any],
    *,
    document_id: UUID,
    document_version: int,
    index: int,
) -> Chunk:
    """Реконструирует архитектурный ``Chunk`` из записи артефакта E2.

    ``metadata`` собирается **новым dict** на каждый чанк (AGENTS.md п.7):
    набор ключей совпадает с прод-маппером (``block_type``, ``parent_id``,
    ``breadcrumb``, ``chunk_order``, ``mime_type``, ``table_representation``,
    ``attachments``).

    Raises:
        ConfigurationError: неизвестный ``block_type``.
        EvalDataError: битые обязательные поля.
    """
    block_type = record.get("block_type")
    if block_type not in BLOCK_TYPES:
        raise ConfigurationError(
            f"unknown block_type {block_type!r} at chunk {index} "
            f"of document {document_id}"
        )
    try:
        chunk_id = UUID(str(record["chunk_id"]))
        sequence = int(record["sequence"])
        token_count = int(record["token_count"])
    except (KeyError, TypeError, ValueError) as exc:
        raise EvalDataError(
            f"chunk {index} of document {document_id} has invalid "
            "chunk_id/sequence/token_count"
        ) from exc
    text = record.get("text")
    if not isinstance(text, str) or not text.strip():
        raise EvalDataError(
            f"chunk {index} of document {document_id} has empty text"
        )
    text_for_embedding = record.get("text_for_embedding")
    if text_for_embedding is not None and not isinstance(
        text_for_embedding, str
    ):
        raise EvalDataError(
            f"chunk {index} of document {document_id} has invalid "
            "text_for_embedding"
        )
    metadata = {
        "block_type": block_type,
        "parent_id": record.get("parent_id"),
        "breadcrumb": record.get("breadcrumb"),
        "chunk_order": record.get("chunk_order"),
        "mime_type": None,
        "table_representation": "markdown" if block_type == "table" else None,
        "attachments": [],
    }
    return Chunk(
        id=chunk_id,
        document_id=document_id,
        document_version=document_version,
        sequence=sequence,
        text=text,
        token_count=token_count,
        text_for_embedding=text_for_embedding,
        metadata=metadata,
    )


def load_chunks(
    paths: Any,
    document_id: str,
    chunker: str,
    *,
    document_version: int = DOCUMENT_VERSION,
) -> tuple[Chunk, ...]:
    """Загружает чанки документа из артефакта E2 **без** повторного чанкинга.

    Args:
        paths: путь к ``chunks/<id>.<chunker>.json``, каталог ``chunks/`` или
            последовательность путей-кандидатов.
        document_id: строковый UUID документа (проверяется по артефакту).
        chunker: имя конфига чанкинга (``recursive``/``token``).
        document_version: версия документа в восстанавливаемых чанках.

    Returns:
        Кортеж :class:`Chunk` в порядке артефакта; ``chunk.id == UUID(chunk_id)``.

    Raises:
        EvalConfigError: некорректные ``document_id``/``chunker``/пути.
        EvalDataError: артефакт не найден, битый JSON или несоответствие
            контракту (``document_id``, ``chunker``, ``chunks_total``).
        ConfigurationError: неизвестный ``block_type``.
    """
    if not isinstance(document_id, str) or not document_id:
        raise EvalConfigError("document_id must be a non-empty string")
    if not isinstance(chunker, str) or not chunker:
        raise EvalConfigError("chunker must be a non-empty string")
    try:
        identifier = UUID(document_id)
    except (TypeError, ValueError) as exc:
        raise EvalConfigError(
            f"document_id must be a UUID string; got {document_id!r}"
        ) from exc

    candidates = _artifact_candidates(paths)
    artifact_path = _select_artifact(
        candidates, document_id=document_id, chunker=chunker
    )
    artifact = read_json(artifact_path)
    if not isinstance(artifact, Mapping):
        raise EvalDataError("chunk artifact must be a JSON object")
    if artifact.get("document_id") != document_id:
        raise EvalDataError(
            f"chunk artifact {artifact_path.name!r} belongs to another document"
        )
    if artifact.get("chunker") != chunker:
        raise EvalDataError(
            f"chunk artifact {artifact_path.name!r} has another chunker"
        )
    records = artifact.get("chunks")
    if not isinstance(records, list):
        raise EvalDataError(
            f"chunk artifact {artifact_path.name!r} has no chunks list"
        )
    if artifact.get("chunks_total") != len(records):
        raise EvalDataError(
            f"chunk artifact {artifact_path.name!r} chunks_total mismatch"
        )

    chunks: list[Chunk] = []
    seen: set[UUID] = set()
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise EvalDataError(
                f"chunk {index} of document {document_id} is not an object"
            )
        chunk = _chunk_from_record(
            record,
            document_id=identifier,
            document_version=document_version,
            index=index,
        )
        if chunk.id in seen:
            raise EvalDataError(
                f"duplicate chunk_id {chunk.id} in document {document_id}"
            )
        seen.add(chunk.id)
        chunks.append(chunk)
    return tuple(chunks)


def _manifest_documents(manifest: Mapping[str, Any]) -> tuple[Mapping[str, Any], ...]:
    """Проверяет и возвращает ``documents`` манифеста (новый кортеж ссылок)."""
    if not isinstance(manifest, Mapping):
        raise EvalDataError("manifest must be an object")
    documents = manifest.get("documents")
    if not isinstance(documents, Sequence) or isinstance(documents, (str, bytes)):
        raise EvalDataError("manifest must contain a documents list")
    if not all(isinstance(record, Mapping) for record in documents):
        raise EvalDataError("manifest documents must be objects")
    return tuple(documents)


def _read_meta(extracted_dir: Path, document_id: str) -> Mapping[str, Any] | None:
    """``meta.json`` документа или ``None`` (нет/битый/не объект)."""
    path = Path(extracted_dir) / f"{document_id}.meta.json"
    if not path.is_file():
        return None
    try:
        meta = read_json(path)
    except EvalDataError:
        return None
    return meta if isinstance(meta, Mapping) else None


def _failure_row(
    document_id: str,
    error_type: str,
    message: object,
    run_id: str,
) -> dict[str, Any]:
    """Запись ``failures.jsonl`` стадии индексации (контракт E3-T2/E3-T4)."""
    return {
        "stage": INDEX_STAGE,
        "document_id": document_id,
        "error_type": error_type,
        "message": sanitize_message(message, limit=_MESSAGE_LIMIT),
        "run_id": run_id,
    }


def _merge_failures(
    existing: Sequence[Mapping[str, Any]],
    new_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Дополняет ``failures.jsonl`` без перезаписи и дублей.

    Ключ уникальности — ``(document_id, stage)``: запись E2-T2 (``extract``)
    и E2-T3 (``chunk``) сохраняются как есть, повторный запуск индексации не
    плодит одинаковые строки ``stage=index``.
    """
    rows: list[dict[str, Any]] = [
        dict(row) for row in existing if isinstance(row, Mapping)
    ]
    seen = {(row.get("document_id"), row.get("stage")) for row in rows}
    for row in new_rows:
        key = (row.get("document_id"), row.get("stage"))
        if key in seen:
            continue
        rows.append(dict(row))
        seen.add(key)
    return rows


def _sha256_file(path: Path) -> str | None:
    """SHA-256 файла или ``None``, если файла нет/он не читается."""
    try:
        digest = hashlib.sha256()
        with Path(path).open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()
    except OSError:
        return None


def _mime_type(record: Mapping[str, Any]) -> str | None:
    """MIME-тип исходного файла по имени (payload A.3); ``None`` при неудаче."""
    name = record.get("path")
    if not isinstance(name, str) or not name:
        return None
    return mimetypes.guess_type(name)[0]


def _resolve_device_dtype(settings: Any) -> tuple[str, str]:
    """Разрешает ``EMBEDDING_DEVICE=auto``/``EMBEDDING_DTYPE=auto`` без весов.

    Нужно для warm-прогона: провайдер не загружается, и ``ModelInfo`` вернул
    бы строку ``"auto"``. Логика совпадает с
    ``rag_parser.infrastructure.embeddings.qwen3.provider`` (``auto`` → cuda
    при доступной CUDA, dtype — fp16 на cuda / fp32 на cpu).
    """
    device = str(getattr(settings, "EMBEDDING_DEVICE", "auto"))
    dtype = str(getattr(settings, "EMBEDDING_DTYPE", "auto"))
    if device != "auto" and dtype != "auto":
        return device, dtype
    available = False
    try:
        import torch

        available = bool(torch.cuda.is_available())
    except Exception:  # pragma: no cover - окружение без torch
        available = False
    if device == "auto":
        device = "cuda" if available else "cpu"
    if dtype == "auto":
        dtype = "float16" if device == "cuda" else "float32"
    return device, dtype


def _dense_runtime(stack: EvalStack) -> tuple[str, str, int | None, str | None]:
    """Фактические device/dtype/dim/revision dense-провайдера.

    После cold-прогона модель загружена и ``info()`` отдаёт фактические
    значения; на warm — ``auto`` разрешается через
    :func:`_resolve_device_dtype`.
    """
    info = stack.embedding.info()
    device, dtype = str(info.device), str(info.dtype)
    if device == "auto" or dtype == "auto":
        resolved_device, resolved_dtype = _resolve_device_dtype(stack.settings)
        device = resolved_device if device == "auto" else device
        dtype = resolved_dtype if dtype == "auto" else dtype
    return device, dtype, info.dimension, info.revision


def _collection_scope(
    config_digest: str, *, session_id: str | None = None
) -> str:
    """Стабильный ``session_id`` прогона из ``config_hash``.

    Не зависит от времени: warm-повтор и retrieval обязаны читать те же точки
    (``point.id = uuid5(scope + chunk_id)``). Значение записывается в
    ``run.json`` для E3-T3. Внешний baseline (RuBQ) передаёт свой
    ``session_id`` явно (``eval-rubq``), E3 оставляет вывод из хеша.
    """
    if session_id is not None:
        if not isinstance(session_id, str) or not session_id.strip():
            raise EvalConfigError("session_id must be a non-empty string")
        return session_id
    return f"eval-{config_digest[:16]}"


def _build_run(
    *,
    run_id: str,
    config: EvalConfig,
    chunker: str,
    config_digest: str,
    collection: str,
    cold: bool,
    duration_s: float,
    documents_indexed: int,
    chunks_total: int,
    indexed: int,
    failed_documents: Sequence[str],
    failures_total: int,
    actual: CollectionActuals,
    stack: EvalStack,
    session_id: str,
    cleanup: bool,
    isolation: Mapping[str, Any],
) -> dict[str, Any]:
    """Собирает ``run.json`` прогона индексации (REQ-14, E3-T2 §5)."""
    dense = stack.embedding.info()
    sparse = stack.sparse.info()
    device, dtype, dimension, dense_revision = _dense_runtime(stack)
    settings = stack.settings
    return {
        "run_id": run_id,
        "config_hash": config_digest,
        "chunker": chunker,
        "chunk_size": int(config.chunk_size),
        "overlap": int(config.overlap),
        "collection_name": collection,
        "cold": cold,
        "cold_duration_s": round(duration_s, 3) if cold else None,
        "warm_duration_s": None if cold else round(duration_s, 3),
        "documents_indexed": int(documents_indexed),
        "chunks_total": int(chunks_total),
        "indexed": int(indexed),
        "failed_documents": sorted(failed_documents),
        "failures_total": int(failures_total),
        "seed": int(config.seed),
        "manifest_sha256": _sha256_file(config.manifest_path),
        "labels_sha256": _sha256_file(config.labels_path),
        "versions": versions(),
        "qdrant_server_version": actual.qdrant_server_version,
        "collection": actual.to_dict(),
        "embedding_device": device,
        "embedding_dtype": dtype,
        "sparse_device": str(sparse.device),
        "sparse_dtype": str(sparse.dtype),
        "embedder_model": str(dense.model_name),
        "embedder_revision": dense_revision,
        "sparse_model": str(sparse.model_name),
        "sparse_revision": sparse.revision,
        "weights": model_weights(str(dense.model_name), str(sparse.model_name)),
        "embedding_dim": int(dimension or settings.EMBEDDING_DIM),
        "peak_rss_mb": peak_rss_mb(),
        "hnsw_ef": actual.hnsw_ef,
        "ef_construct": actual.ef_construct,
        "hnsw_ef_source": "server default",
        "effective_ef": actual.effective_ef,
        "cleanup": bool(cleanup),
        "isolation": dict(isolation),
        "session_id": session_id,
        "tenant_id": str(settings.DEFAULT_TENANT_ID),
        "space_id": str(settings.DEFAULT_SPACE_ID),
        "document_version": DOCUMENT_VERSION,
    }


def index_corpus(
    config: EvalConfig,
    *,
    chunker: str,
    stack: EvalStack,
    client: Any,
    collection: str,
    config_digest: str,
    manifest: Mapping[str, Any],
    extracted_dir: Path,
    chunks_dir: Path,
    failures_path: Path,
    results_dir: Path,
    rebuild: bool = False,
    cleanup: bool = False,
    run_id: str | None = None,
    session_id: str | None = None,
    tenant_id: str | None = None,
    space_id: str | None = None,
) -> IndexRun:
    """Индексирует ok-документы корпуса в eval-коллекцию (cold/warm).

    Args:
        config: параметры прогона (``chunk_size``/``overlap``/``seed``/пути
            манифеста и эталонов).
        chunker: конфиг чанкинга; имя артефакта и часть ``config_hash``.
        stack: собранный контур (провайдеры + хранилище).
        client: клиент Qdrant для lifecycle/проверок коллекции.
        collection: каноничное имя ``rag_eval_<config_digest>``.
        config_digest: полный SHA-256 конфига (суффикс имени коллекции).
        manifest: ``manifest.json`` E2.
        extracted_dir: каталог ``extracted/`` (``meta.json`` со ``status``).
        chunks_dir: каталог ``chunks/`` с артефактами E2.
        failures_path: ``failures.jsonl`` (дополняется, не перезаписывается).
        results_dir: корень ``eval/results``; ``run.json`` пишется в
            ``<results_dir>/<run_id>/``.
        rebuild: удалить каноничную коллекцию и проиндексировать заново.
        cleanup: удалить коллекцию после успешной записи ``run.json``.
        run_id: готовый идентификатор прогона; ``None`` — из текущего UTC.
        session_id: явный ``session_id`` payload/скоупа; ``None`` —
            ``eval-<hash[:16]>`` (прежнее поведение E3).
        tenant_id: явный ``tenant_id``; ``None`` — из ``Settings``. Должен
            совпадать с ``stack.settings`` (payload пишет ``IndexDocumentService``).
        space_id: явный ``space_id``; ``None`` — из ``Settings``.

    Returns:
        :class:`IndexRun` с путём ``run.json`` и фактическими параметрами.

    Raises:
        EvalConfigError: ``config``/``chunker``/имя коллекции некорректны.
        ConfigurationError: коллекция не соответствует конфигу, число точек
            не совпало с ожидаемым или чанк неизвестного типа.
        EvalDataError: манифест/артефакты не читаются.
        VectorStoreUnavailableError: Qdrant недоступен.
    """
    started = time.perf_counter()
    if not isinstance(config, EvalConfig):
        raise EvalConfigError("config must be EvalConfig")
    if not isinstance(chunker, str) or not chunker:
        raise EvalConfigError("chunker must be a non-empty string")
    require_eval_name(collection)
    if collection != EVAL_PREFIX + config_digest:
        raise ConfigurationError(
            f"collection {collection!r} does not match config_hash "
            f"{config_digest!r}"
        )

    documents = _manifest_documents(manifest)
    settings = stack.settings
    tenant_id = (
        str(tenant_id)
        if tenant_id is not None
        else str(settings.DEFAULT_TENANT_ID)
    )
    space_id = (
        str(space_id) if space_id is not None else str(settings.DEFAULT_SPACE_ID)
    )
    if tenant_id != str(settings.DEFAULT_TENANT_ID) or space_id != str(
        settings.DEFAULT_SPACE_ID
    ):
        # payload пишет IndexDocumentService из Settings; расхождение дало бы
        # точки в чужом скоупе, поэтому это ошибка конфигурации, а не флаг.
        raise ConfigurationError(
            "tenant_id/space_id must match stack settings; "
            "build the stack with the same scope"
        )
    session_id = _collection_scope(config_digest, session_id=session_id)
    dim = int(stack.embedding.dimension)
    effective_run_id = run_id or make_run_id(
        datetime.now(timezone.utc), config_digest
    )

    # --- 0. Снимок изоляции до любых мутаций (AC-8) ------------------- #
    counts_before = collection_counts(client)

    # --- 1. Загрузка чанков и сбор ожидаемого числа точек ------------- #
    loaded: list[tuple[Mapping[str, Any], tuple[Chunk, ...]]] = []
    new_failures: list[dict[str, Any]] = []
    for record in documents:
        document_id = str(record.get("document_id") or "")
        if not document_id:
            raise EvalDataError("manifest document is missing 'document_id'")
        meta = _read_meta(extracted_dir, document_id)
        status = meta.get("status") if meta is not None else None
        if status != "ok":
            new_failures.append(
                _failure_row(
                    document_id,
                    str((meta or {}).get("error_type") or "extraction_failed"),
                    (meta or {}).get("error_message")
                    or "document is not ok at extraction stage",
                    effective_run_id,
                )
            )
            continue
        try:
            chunks = load_chunks(
                chunks_dir, document_id, chunker, document_version=DOCUMENT_VERSION
            )
        except Exception as exc:  # REQ-16: один документ не валит прогон
            new_failures.append(
                _failure_row(
                    document_id, type(exc).__name__, exc, effective_run_id
                )
            )
            continue
        loaded.append((record, chunks))
    expected_points = sum(len(chunks) for _, chunks in loaded)

    # --- 2. Warm-gate / создание коллекции ---------------------------- #
    local = is_local_client(client)
    if rebuild:
        delete_eval_collections(client, name=collection)
        exists = False
    else:
        exists = qdrant_call(
            "collection_exists",
            lambda: client.collection_exists(collection),
            local=local,
        )

    cold = True
    indexed = 0
    documents_indexed = 0
    if exists:
        actual = verify_eval_collection(
            client,
            collection,
            dim=dim,
            config_hash=config_digest,
            prefetch=config.prefetch,
        )
        if actual.points_count != expected_points:
            raise ConfigurationError(
                f"eval collection {collection!r} has {actual.points_count} "
                f"points, expected {expected_points}; use --rebuild-index "
                "to reindex"
            )
        cold = False
    else:
        create_eval_collection(
            client,
            collection,
            dim=dim,
            config_hash=config_digest,
            metadata={
                "chunker": chunker,
                "chunk_size": int(config.chunk_size),
                "overlap": int(config.overlap),
            },
        )
        ensure_payload_indexes(client, collection)

        for record, chunks in loaded:
            document_id = str(record["document_id"])
            try:
                result = stack.index_documents.execute(
                    document_id=document_id,
                    chunks=chunks,
                    session_id=session_id,
                    filename=str(record.get("path") or ""),
                    mime_type=_mime_type(record),
                    document_version=DOCUMENT_VERSION,
                )
            except Exception as exc:  # REQ-16: документ → failures, прогон идёт
                new_failures.append(
                    _failure_row(
                        document_id, type(exc).__name__, exc, effective_run_id
                    )
                )
                continue
            indexed += int(result.indexed)
            documents_indexed += 1

        actual = read_collection_actuals(
            client, collection, prefetch=config.prefetch
        )
        if actual.points_count != expected_points:
            raise ConfigurationError(
                f"eval collection {collection!r} has {actual.points_count} "
                f"points after indexing, expected {expected_points}"
            )

    # --- 3. failures.jsonl (дополнение) и run.json -------------------- #
    counts_after = collection_counts(client)
    isolation = {
        "rag_dev_points_before": counts_before.get(RAG_DEV_COLLECTION),
        "rag_dev_points_after": counts_after.get(RAG_DEV_COLLECTION),
        "rag_dev_unchanged": counts_before.get(RAG_DEV_COLLECTION)
        == counts_after.get(RAG_DEV_COLLECTION),
        "collection_points_before": counts_before.get(collection),
        "collection_points_after": counts_after.get(collection),
        "collections_before": counts_before,
        "collections_after": counts_after,
        "other_collections_unchanged": {
            name: count
            for name, count in counts_before.items()
            if name != collection
        }
        == {
            name: count
            for name, count in counts_after.items()
            if name != collection
        },
        "scope": {
            "session_id": session_id,
            "tenant_id": tenant_id,
            "space_id": space_id,
        },
    }
    try:
        existing_failures = read_jsonl(failures_path)
    except EvalDataError:
        existing_failures = ()
    merged_failures = _merge_failures(existing_failures, new_failures)
    failures_target = Path(failures_path)
    failures_target.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(failures_target, merged_failures)

    duration_s = time.perf_counter() - started
    failed_documents = sorted({row["document_id"] for row in new_failures})
    run = _build_run(
        run_id=effective_run_id,
        config=config,
        chunker=chunker,
        config_digest=config_digest,
        collection=collection,
        cold=cold,
        duration_s=duration_s,
        documents_indexed=documents_indexed,
        chunks_total=expected_points,
        indexed=indexed,
        failed_documents=failed_documents,
        failures_total=len(new_failures),
        actual=actual,
        stack=stack,
        session_id=session_id,
        cleanup=cleanup,
        isolation=isolation,
    )
    out_dir = Path(results_dir) / effective_run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "run.json", run)

    if cleanup:
        # Только после успешной записи run.json (E3-T2 §6). Удаляется
        # исключительно каноничное имя коллекции (REQ-24, AC-8).
        deleted = delete_eval_collections(client, name=collection)
        exists_after = qdrant_call(
            "collection_exists",
            lambda: client.collection_exists(collection),
            local=local,
        )
        run = {
            **run,
            "cleanup_post_check": {
                "requested": True,
                "deleted": deleted,
                "collection_exists_after": bool(exists_after),
                "rag_dev_points_after_cleanup": collection_counts(
                    client, names=(RAG_DEV_COLLECTION,)
                ).get(RAG_DEV_COLLECTION),
            },
        }
        # Артефакт перезаписывается после cleanup: каталог прогона не удаляется
        # (ограничение E3-T5), а пост-проверка остаётся аудируемой.
        write_json(out_dir / "run.json", run)

    return IndexRun(
        run_id=effective_run_id,
        out_dir=out_dir,
        run=run,
        collection=actual,
        cold=cold,
        indexed=indexed,
    )
