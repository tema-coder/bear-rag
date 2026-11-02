"""Сквозной offline smoke-прогон (REQ-15, REQ-23, AC-9).

Путь прогона: готовый Markdown → ``HybridRagChunker.chunk_architectural`` →
``IndexDocumentService`` (stub dense/sparse + in-memory store) →
``SearchService`` → метрики слоёв 1–3 → ``run.json``/``metrics.csv``/
``per_query.jsonl``/``report.md``.

Ни сети, ни весов, ни Qdrant: состав контура задан
:func:`eval.harness.composition.build_smoke_stack`, а окружение переводится
в offline до первого импорта провайдеров.
"""

from __future__ import annotations

import csv
import io
import os
import tempfile
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final
from uuid import UUID, uuid5

from eval.config import EVAL_ROOT, EvalConfig, config_hash, make_run_id
from eval.datasets.load import chunk_markdown, load_gold
from eval.errors import EvalDataError, EvalRunError
from eval.harness.composition import (
    EvalStack,
    build_smoke_stack,
    make_smoke_settings,
)
from eval.io.jsonl import read_jsonl, write_json, write_jsonl
from eval.metrics import (
    CorpusChunk,
    CorpusIndex,
    Hit,
    IntegrityInput,
    aggregate_integrity,
    compute_integrity,
    evaluate_parent,
    evaluate_retrieval,
)
from eval.report.markdown import render_report
from eval.runtime import peak_rss_mb, set_offline_env, versions
from rag_parser.core.entities import Chunk
from rag_parser.core.ports import RetrievalFilters

__all__ = [
    "FIXTURES_DIR",
    "LABELS_PATH",
    "SMOKE_DOCUMENTS",
    "SmokeDocument",
    "SmokeResult",
    "run_smoke",
]

#: Каталог фикстур smoke (Markdown + labels.jsonl).
FIXTURES_DIR: Final[Path] = EVAL_ROOT / "tests" / "fixtures"
LABELS_PATH: Final[Path] = FIXTURES_DIR / "labels.jsonl"
DOCS_DIR: Final[Path] = FIXTURES_DIR / "docs"

#: Сессия прогона: все точки и поиск скоупятся ею (REQ-24).
SESSION_ID: Final[str] = "eval-smoke"

#: Неймспейс детерминированных id чанков. Прод-маппер генерирует ``uuid4``;
#: для воспроизводимости smoke id пересчитываются как ``uuid5`` от документа
#: и позиции — это не меняет метрики, но делает выдачу побитово стабильной.
_CHUNK_NAMESPACE: Final[UUID] = UUID("e1a40000-0000-4000-8000-000000000001")

#: Метрики CSV — только плоские числа (не вложенные разбивки).
_CSV_LAYERS: Final[tuple[str, ...]] = ("integrity", "retrieval", "parent")


@dataclass(frozen=True, slots=True)
class SmokeDocument:
    """Документ smoke-корпуса: файл, стабильный id и формат."""

    filename: str
    document_id: UUID
    format: str = "markdown"
    mime_type: str = "text/markdown"


#: 3 Markdown-документа smoke; id совпадают с ``tests/fixtures/labels.jsonl``.
SMOKE_DOCUMENTS: Final[tuple[SmokeDocument, ...]] = (
    SmokeDocument(
        filename="01-hybrid-retrieval.md",
        document_id=UUID("11111111-1111-4111-8111-111111111111"),
    ),
    SmokeDocument(
        filename="02-chunking.md",
        document_id=UUID("22222222-2222-4222-8222-222222222222"),
    ),
    SmokeDocument(
        filename="03-parent-child.md",
        document_id=UUID("33333333-3333-4333-8333-333333333333"),
    ),
)


@dataclass(frozen=True, slots=True)
class SmokeResult:
    """Итог smoke-прогона: путь, ``run.json``, журнал запросов и отчёт."""

    out_dir: Path
    run_id: str
    run: Mapping[str, Any]
    per_query: tuple[Mapping[str, Any], ...]
    report: str


def _atomic_write_text(path: Path, text: str) -> None:
    """Атомарно пишет UTF-8-текст (артефакт не бывает частичным)."""
    target = Path(path)
    descriptor, tmp_name = tempfile.mkstemp(
        dir=target.parent, prefix=f".{target.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _plain(value: Any) -> Any:
    """Рекурсивно копирует mapping-proxy/кортежи в обычные JSON-типы."""
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _stable_chunks(
    chunks: Sequence[Chunk], document_id: UUID
) -> tuple[Chunk, ...]:
    """Заменяет ``uuid4`` чанков на детерминированные ``uuid5`` (immutability).

    Исходные чанки не мутируются: создаётся новый ``Chunk`` через
    :func:`dataclasses.replace` (AGENTS.md п.7).
    """
    stable: list[Chunk] = []
    for chunk in chunks:
        parent_id = chunk.metadata.get("parent_id")
        identifier = uuid5(
            _CHUNK_NAMESPACE,
            f"{document_id}:{chunk.sequence}:{parent_id}",
        )
        stable.append(replace(chunk, id=identifier))
    return tuple(stable)


def _question_texts(rows: Iterable[Mapping[str, Any]]) -> dict[str, str]:
    """Текст вопросов для ``SearchService`` (в ``GoldQuestion`` его нет)."""
    texts: dict[str, str] = {}
    for row in rows:
        question_id = row.get("question_id")
        question = row.get("question")
        if not isinstance(question_id, str) or not question_id.strip():
            raise EvalDataError("gold row has no question_id")
        if not isinstance(question, str) or not question.strip():
            raise EvalDataError(f"question {question_id!r} has no query text")
        texts[question_id] = question
    return texts


def _corpus_chunks(chunks_by_document: Mapping[str, Sequence[Chunk]]) -> tuple[
    CorpusChunk, ...
]:
    """Снимок проиндексированных чанков для метрик (REQ-8, REQ-9)."""
    snapshot: list[CorpusChunk] = []
    for document_id in sorted(chunks_by_document):
        for chunk in chunks_by_document[document_id]:
            metadata = chunk.metadata
            chunk_order = metadata.get("chunk_order")
            snapshot.append(
                CorpusChunk(
                    chunk_id=str(chunk.id),
                    document_id=str(chunk.document_id),
                    text=chunk.text,
                    parent_id=metadata.get("parent_id"),
                    chunk_order=chunk_order
                    if isinstance(chunk_order, int) and chunk_order >= 0
                    else 0,
                    sequence=chunk.sequence,
                )
            )
    return tuple(snapshot)


def _timings(timing: Any, question_id: str) -> dict[str, float]:
    """Тайминги запроса с проверкой неотрицательности (REQ-7, REQ-25)."""
    values = {
        "embedding_ms": float(timing.embedding_ms),
        "sparse_ms": float(timing.sparse_ms),
        "search_ms": float(timing.search_ms),
        "rerank_ms": float(timing.rerank_ms),
        "total_ms": float(timing.total_ms),
    }
    for name, value in values.items():
        if value < 0.0:
            raise EvalRunError(
                f"question {question_id!r}: negative timing {name}={value}"
            )
    total = values["total_ms"]
    components = (
        values["embedding_ms"]
        + values["sparse_ms"]
        + values["search_ms"]
        + values["rerank_ms"]
    )
    if total < components:
        raise EvalRunError(
            f"question {question_id!r}: total_ms={total} is smaller than "
            f"sum of components={components} (REQ-7)"
        )
    return values


def _config_hash_inputs(stack: EvalStack) -> dict[str, str]:
    """ENV-переопределения ``config_hash`` из **фактических** провайдеров.

    Дефолтные ``Settings`` описывают Qwen-стек (``Qwen3-Embedding-0.6B``,
    ``EMBEDDING_DIM=1024``), а smoke работает на stub-провайдерах с
    размерностью 64. Хеш из дефолтов не был бы ключом кэша этого прогона
    (REQ-11/ADR-009) и мог бы совпасть с реальным Qwen-прогоном в E3.
    Поэтому значения берутся из :meth:`ModelInfo` собранного стека и
    попадают в ``run.json`` как ``hash_inputs`` (проверяемо).

    Raises:
        EvalRunError: dense-провайдер не сообщает размерность.
    """
    dense = stack.embedding.info()
    sparse = stack.sparse.info()
    if dense.dimension is None:
        raise EvalRunError(
            "dense provider reports no dimension; config_hash is undefined"
        )
    return {
        "EMBEDDING_MODEL_NAME": str(dense.model_name),
        "EMBEDDING_DIM": str(int(dense.dimension)),
        "EMBEDDING_REVISION": str(dense.revision or ""),
        "SPARSE_MODEL_NAME": str(sparse.model_name),
        "SPARSE_REVISION": str(sparse.revision or ""),
    }


def _hit_rows(
    hits: Sequence[Any], question_id: str
) -> tuple[tuple[Hit, ...], list[dict[str, Any]]]:
    """Строит метрические ``Hit`` (1-based rank) и строки для журнала."""
    metric_hits: list[Hit] = []
    rows: list[dict[str, Any]] = []
    for rank, hit in enumerate(hits, start=1):
        payload = hit.payload or {}
        document_id = payload.get("document_id")
        parent_id = payload.get("parent_id")
        if not isinstance(document_id, str) or not document_id.strip():
            raise EvalRunError(
                f"question {question_id!r}: hit {hit.chunk_id!r} has no document_id"
            )
        metric_hits.append(
            Hit(
                chunk_id=str(hit.chunk_id),
                document_id=document_id,
                parent_id=parent_id,
                rank=rank,
            )
        )
        rows.append(
            {
                "question_id": question_id,
                "rank": rank,
                "chunk_id": str(hit.chunk_id),
                "document_id": document_id,
                "parent_id": parent_id,
                "score": float(hit.score),
                "dense_score": hit.dense_score,
                "sparse_score": hit.sparse_score,
                "rrf_score": hit.rrf_score,
            }
        )
    return tuple(metric_hits), rows


def _write_metrics_csv(path: Path, run: Mapping[str, Any]) -> None:
    """Пишет ``metrics.csv`` (layer, metric, value) атомарно."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(("layer", "metric", "value"))
    for layer in _CSV_LAYERS:
        values = run.get(layer) or {}
        if not isinstance(values, Mapping):
            continue
        for metric in sorted(values):
            value = values[metric]
            if isinstance(value, Mapping):
                continue
            writer.writerow((layer, metric, value))
    _atomic_write_text(path, buffer.getvalue())


def run_smoke(
    out_dir: Path, config: EvalConfig | None = None
) -> SmokeResult:
    """Выполняет offline smoke и пишет артефакты в ``out_dir`` (REQ-15).

    Args:
        out_dir: каталог артефактов (создаётся); ``run.json``, ``metrics.csv``,
            ``per_query.jsonl`` и ``report.md``.
        config: параметры прогона; ``None`` — дефолтный :class:`EvalConfig`.
            Используются ``seed``, первый чанкер, ``chunk_size``, ``overlap``,
            ``top_k`` и ``prefetch``. Пути фикстур фиксированы.

    Returns:
        :class:`SmokeResult` с содержимым ``run.json`` и журналом.

    Raises:
        EvalDataError: фикстуры/эталоны некорректны.
        EvalRunError: проводка индексации/поиска не сошлась (число точек,
            тайминги, отсутствующий документ вопроса).
    """
    set_offline_env()
    cfg = config if config is not None else EvalConfig()
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)

    settings = make_smoke_settings()
    stack = build_smoke_stack(settings)

    label_rows = read_jsonl(LABELS_PATH)
    gold = load_gold(label_rows)
    question_text = _question_texts(label_rows)

    documents_by_id = {
        str(document.document_id): document for document in SMOKE_DOCUMENTS
    }
    for question in gold:
        if question.document_id not in documents_by_id:
            raise EvalDataError(
                f"question {question.question_id!r} references unknown "
                f"document {question.document_id!r}"
            )

    chunker_name = str(cfg.chunkers[0])
    started = time.perf_counter()

    # --- 1. Markdown → Chunks ----------------------------------------- #
    chunking_started = time.perf_counter()
    markdown_by_document: dict[str, str] = {}
    chunks_by_document: dict[str, tuple[Chunk, ...]] = {}
    for document in SMOKE_DOCUMENTS:
        path = DOCS_DIR / document.filename
        try:
            markdown = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise EvalDataError(f"cannot read fixture {document.filename!r}") from exc
        chunks = chunk_markdown(
            markdown,
            document.document_id,
            chunker=chunker_name,
            chunk_size=cfg.chunk_size,
            overlap=cfg.overlap,
            document_version=1,
        )
        if not chunks:
            raise EvalRunError(
                f"fixture {document.filename!r} produced no chunks"
            )
        key = str(document.document_id)
        markdown_by_document[key] = markdown
        chunks_by_document[key] = _stable_chunks(chunks, document.document_id)
    chunking_ms = (time.perf_counter() - chunking_started) * 1000.0

    # --- 2. Индексация в in-memory store ------------------------------- #
    indexing_started = time.perf_counter()
    indexed_total = 0
    for document in SMOKE_DOCUMENTS:
        key = str(document.document_id)
        result = stack.index_documents.execute(
            document_id=key,
            chunks=chunks_by_document[key],
            session_id=SESSION_ID,
            filename=document.filename,
            mime_type=document.mime_type,
            document_version=1,
        )
        indexed_total += result.indexed
    indexing_ms = (time.perf_counter() - indexing_started) * 1000.0

    chunks_total = sum(len(items) for items in chunks_by_document.values())
    if indexed_total != chunks_total:
        raise EvalRunError(
            f"indexed {indexed_total} points for {chunks_total} chunks"
        )

    # --- 3. Метрики слоя 1 -------------------------------------------- #
    metrics_started = time.perf_counter()
    integrity_rows = [
        compute_integrity(
            IntegrityInput(
                markdown=markdown_by_document[key],
                chunks=chunks_by_document[key],
                embedding_max_tokens=int(settings.EMBEDDING_MAX_TOKENS),
            )
        )
        for key in sorted(chunks_by_document)
    ]
    integrity = aggregate_integrity(integrity_rows)

    # --- 4. Поиск и журнал -------------------------------------------- #
    corpus_index = CorpusIndex.from_chunks(
        _corpus_chunks(chunks_by_document)
    )
    filters = RetrievalFilters.scoped(
        SESSION_ID,
        settings.DEFAULT_TENANT_ID,
        settings.DEFAULT_SPACE_ID,
        document_id=None,
    )
    hits_by_question: dict[str, tuple[Hit, ...]] = {}
    per_query: list[dict[str, Any]] = []
    search_wall_ms = 0.0
    for question in gold:
        query = question_text[question.question_id]
        result = stack.search.search(
            query,
            filters,
            top_k=cfg.top_k,
            prefetch=cfg.prefetch,
            use_rerank=False,
        )
        timing_values = _timings(result.timings, question.question_id)
        search_wall_ms += timing_values["total_ms"]
        metric_hits, hit_rows = _hit_rows(result.hits, question.question_id)
        hits_by_question[question.question_id] = metric_hits
        per_query.append(
            {
                "question_id": question.question_id,
                "question": query,
                "document_id": question.document_id,
                "parent_ids": list(question.parent_ids),
                "answer_span": question.answer_span,
                "hits": hit_rows,
                "timings": timing_values,
            }
        )

    # --- 5. Метрики слоёв 2–3 ----------------------------------------- #
    by_format = {question.question_id: "markdown" for question in gold}
    by_document = {
        question.question_id: question.document_id for question in gold
    }
    retrieval = evaluate_retrieval(
        gold,
        hits_by_question,
        corpus_index,
        ks=(1, 5, 10, 20),
        by_format=by_format,
        by_document=by_document,
    )
    parent_texts = {
        unit: corpus_index.parent_text(unit)
        for question in gold
        for unit in question.units
    }
    parent = evaluate_parent(
        gold,
        hits_by_question,
        corpus_index,
        parent_texts,
        by_format=by_format,
        by_document=by_document,
    )
    metrics_ms = (time.perf_counter() - metrics_started) * 1000.0

    # --- 6. Артефакты -------------------------------------------------- #
    # Хеш — по фактическим провайдерам стека (stub/64), а не по дефолтным
    # Qwen-настройкам: это ключ кэша индекса (REQ-11, ADR-009).
    hash_inputs = _config_hash_inputs(stack)
    config_digest = config_hash(cfg, hash_inputs, chunker=chunker_name)
    run_id = make_run_id(datetime.now(timezone.utc), config_digest)
    durations: dict[str, float] = {
        "chunking_ms": chunking_ms,
        "indexing_ms": indexing_ms,
        "search_ms": search_wall_ms,
        "metrics_ms": metrics_ms,
        "report_ms": 0.0,
        "total_ms": (time.perf_counter() - started) * 1000.0,
    }
    run: dict[str, Any] = {
        "run_id": run_id,
        "config_hash": config_digest,
        "hash_inputs": dict(hash_inputs),
        "cold": True,
        "seed": cfg.seed,
        "versions": versions(),
        "documents": len(chunks_by_document),
        "chunks_total": chunks_total,
        "questions": len(gold),
        "integrity": dict(integrity),
        "retrieval": {
            **_plain(retrieval.flat()),
            "questions": retrieval.questions,
            "by_document": _plain(retrieval.by_document),
            "by_format": _plain(retrieval.by_format),
        },
        "parent": {
            **_plain(parent.flat()),
            "questions": parent.questions,
            "by_document": _plain(parent.by_document),
            "by_format": _plain(parent.by_format),
        },
        "failures": [],
        "peak_rss_mb": peak_rss_mb(),
        "durations_ms": durations,
        "configuration": {
            "chunker": chunker_name,
            "chunk_size": cfg.chunk_size,
            "overlap": cfg.overlap,
            "top_k": cfg.top_k,
            "prefetch": cfg.prefetch,
            "rrf_k": settings.RRF_K,
            "embedding_provider": str(settings.EMBEDDING_PROVIDER),
            "sparse_provider": str(settings.SPARSE_PROVIDER),
            "vector_store": str(settings.VECTOR_STORE),
            "collection": str(settings.QDRANT_COLLECTION),
        },
    }

    write_jsonl(output / "per_query.jsonl", per_query)
    _write_metrics_csv(output / "metrics.csv", run)

    # Отчёт рендерится дважды: второй раз — с фактическим ``report_ms``,
    # чтобы числа в Markdown совпадали с финальным ``run.json``.
    title = f"Offline smoke {run_id}"
    report_started = time.perf_counter()
    report = render_report(run, title=title)
    durations["report_ms"] = (time.perf_counter() - report_started) * 1000.0
    durations["total_ms"] = (time.perf_counter() - started) * 1000.0
    run["durations_ms"] = dict(durations)
    report = render_report(run, title=title)
    _atomic_write_text(output / "report.md", report)
    write_json(output / "run.json", run)

    return SmokeResult(
        out_dir=output,
        run_id=run_id,
        run=run,
        per_query=tuple(per_query),
        report=report,
    )
