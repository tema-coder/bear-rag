"""Retrieval-прогон по эталонам: hybrid и dense-only (REQ-7, REQ-8, REQ-19, REQ-25).

Прогон идёт **только** через прод-путь :meth:`SearchService.search`: харнесс
не реализует RRF/слияние и не пересчитывает скоры (RISK-12). Абляция
``dense_only`` — обёртка :class:`EmptySparseEncoder`, возвращающая пустой
:class:`~rag_parser.core.ports.SparseVector`; порт и ``QdrantVectorStore``
пропускают пустую sparse-ветку, поэтому ``rag_parser/`` не меняется.

Один запрос — одна запись :class:`QueryRecord` с пятью таймингами и хешами
выдачи. Ошибка запроса не роняет прогон (REQ-16): запись получает ``error``,
а строка ``stage=query`` уходит в ``failures.jsonl``.

Артефакты прогона (``eval/results/<run_id>/``):

* ``per_query.jsonl`` — ``len(queries) × len(modes)`` строк (REQ-25);
* ``failures.jsonl`` — ошибки запросов (стадия ``query``);
* ``metrics.csv`` — long-format ``mode,scope,metric,k,value,n``;
* ``run.json`` — параметры прогона, ``metrics.retrieval.*`` и ``latency.*``.

Тексты документов не логируются и в артефакты не попадают: только
идентификаторы, скоры и тайминги. ``config_hash`` берётся из ``run.json``
индексации и **не** пересчитывается на запрос.
"""

from __future__ import annotations

import csv
import io
import math
import os
import tempfile
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final

from eval.config import EvalConfig, make_run_id
from eval.datasets.extract import sanitize_message
from eval.datasets.labels import load_labels
from eval.errors import EvalConfigError, EvalDataError, EvalRunError
from eval.harness.composition import EvalStack, build_stack
from eval.io.jsonl import read_json, write_json, write_jsonl
from eval.metrics import (
    CorpusChunk,
    CorpusIndex,
    GoldQuestion,
    Hit,
    RetrievalMetrics,
    evaluate_retrieval,
)
from eval.runtime import peak_rss_mb, versions
from eval.weights import model_weights
from rag_parser.core.ports import (
    ModelInfo,
    RetrievalFilters,
    SearchHit,
    SparseEncoder,
    SparseVector,
)

__all__ = [
    "EMPTY_SPARSE",
    "MODES",
    "NFR_P95_MS",
    "QUERY_STAGE",
    "REPRODUCIBILITY_TOLERANCE_PP",
    "TIMING_FIELDS",
    "EmptySparseEncoder",
    "HitRecord",
    "Query",
    "QueryRecord",
    "RetrievalRun",
    "compute_mode_metrics",
    "load_corpus_index",
    "load_queries",
    "metric_drift_pp",
    "reproducibility_payload",
    "run_queries",
    "run_retrieval",
]

#: Режимы прогона (REQ-19): гибрид и абляция без sparse-ветки.
MODES: Final[tuple[str, ...]] = ("hybrid", "dense_only")

#: Стадия для записей ``failures.jsonl`` этой задачи.
QUERY_STAGE: Final[str] = "query"

#: Пять таймингов запроса (REQ-7, REQ-25).
TIMING_FIELDS: Final[tuple[str, ...]] = (
    "embedding_ms",
    "sparse_ms",
    "search_ms",
    "rerank_ms",
    "total_ms",
)

#: NFR «p95 ≤ 500 мс без реранка» (report-only, без падения прогона).
NFR_P95_MS: Final[float] = 500.0

#: Допуск расхождения метрик между повторными прогонами (AC-10), п.п.
REPRODUCIBILITY_TOLERANCE_PP: Final[float] = 0.5

#: HNSW build-time ``ef_construct`` eval-коллекции (REQ-6, TECH-8).
DEFAULT_EF_CONSTRUCT: Final[int] = 100

#: Пустой sparse-вектор абляции ``dense_only`` (иммутабельный, общий).
EMPTY_SPARSE: Final[SparseVector] = SparseVector(indices=(), values=())

#: Допуск сравнения ``total_ms`` с суммой компонент (float-арифметика).
_TIMING_EPSILON_MS: Final[float] = 1e-9

#: Предел сообщения в ``failures.jsonl`` (совпадает с E2/E3-T2).
_MESSAGE_LIMIT: Final[int] = 2048


@dataclass(frozen=True, slots=True)
class Query:
    """Принятый эталонный вопрос с форматом документа из манифеста."""

    question_id: str
    document_id: str
    question: str
    parent_ids: tuple[str | None, ...]
    question_type: str
    answer_span: str
    format: str = "unknown"


@dataclass(frozen=True, slots=True)
class HitRecord:
    """Хит выдачи в ``per_query.jsonl`` (без текста документа)."""

    chunk_id: str
    document_id: str
    parent_id: str | None
    rank: int
    score: float
    dense_score: float | None
    sparse_score: float | None
    rrf_score: float | None

    @property
    def hit(self) -> Hit:
        """Метрический хит (``rank`` уже 1-based)."""
        return Hit(
            chunk_id=self.chunk_id,
            document_id=self.document_id,
            parent_id=self.parent_id,
            rank=self.rank,
        )

    def to_row(self) -> dict[str, Any]:
        """Строка JSONL для ``per_query.jsonl`` (новый dict)."""
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "parent_id": self.parent_id,
            "rank": self.rank,
            "score": self.score,
            "dense_score": self.dense_score,
            "sparse_score": self.sparse_score,
            "rrf_score": self.rrf_score,
        }


@dataclass(frozen=True, slots=True)
class QueryRecord:
    """Результат одного запроса в одном режиме (REQ-7, REQ-25)."""

    question_id: str
    document_id: str
    question_type: str
    parent_ids: tuple[str | None, ...]
    answer_span: str
    mode: str
    hits: tuple[HitRecord, ...]
    timings: Mapping[str, float]
    error: str | None = None
    error_type: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "hits", tuple(self.hits))
        object.__setattr__(
            self,
            "timings",
            MappingProxyType({str(k): float(v) for k, v in self.timings.items()}),
        )

    def to_row(self) -> dict[str, Any]:
        """Строка ``per_query.jsonl`` (только идентификаторы/скоры/тайминги)."""
        return {
            "question_id": self.question_id,
            "document_id": self.document_id,
            "question_type": self.question_type,
            "parent_ids": list(self.parent_ids),
            "answer_span": self.answer_span,
            "mode": self.mode,
            "hits": [hit.to_row() for hit in self.hits],
            "timings": dict(self.timings),
            "error": self.error,
        }


@dataclass(frozen=True, slots=True)
class RetrievalRun:
    """Итог ``run_retrieval``: путь, ``run.json`` и журнал запросов."""

    run_id: str
    out_dir: Path
    run: Mapping[str, Any]
    per_query: tuple[Mapping[str, Any], ...]


class EmptySparseEncoder(SparseEncoder):
    """Обёртка sparse-энкодера для абляции ``dense_only`` (REQ-19).

    ``encode``/``encode_batch``/``encode_query`` возвращают пустой
    :data:`EMPTY_SPARSE`, поэтому хранилище выполняет только dense-ветку.
    Внутренний энкодер не вызывается; ``info()`` делегируется, чтобы
    метаданные прогона оставались прежними.
    """

    def __init__(self, inner: SparseEncoder) -> None:
        if not isinstance(inner, SparseEncoder):
            raise EvalConfigError(
                f"inner must be SparseEncoder; got {type(inner).__name__}"
            )
        self._inner = inner

    @property
    def inner(self) -> SparseEncoder:
        """Обёрнутый энкодер (только для метаданных, не вызывается)."""
        return self._inner

    def encode(self, text: str) -> SparseVector:
        return EMPTY_SPARSE

    def encode_batch(self, texts: Sequence[str]) -> list[SparseVector]:
        return [EMPTY_SPARSE for _ in texts]

    def encode_query(self, text: str) -> SparseVector:
        return EMPTY_SPARSE

    def info(self) -> ModelInfo:
        return self._inner.info()


def _manifest_formats(manifest: Mapping[str, Any]) -> dict[str, str]:
    """``document_id → format`` из манифеста (REQ-8, разбивка по формату)."""
    documents = manifest.get("documents")
    if not isinstance(documents, Sequence) or isinstance(documents, (str, bytes)):
        raise EvalDataError("manifest must contain a documents list")
    formats: dict[str, str] = {}
    for record in documents:
        if not isinstance(record, Mapping):
            raise EvalDataError("manifest documents must be objects")
        document_id = record.get("document_id")
        if not isinstance(document_id, str) or not document_id.strip():
            continue
        value = record.get("format")
        formats[document_id] = str(value) if isinstance(value, str) else "unknown"
    return formats


def load_queries(config: EvalConfig, *, limit: int | None = None) -> tuple[Query, ...]:
    """Принятые вопросы ``labels.jsonl`` в стабильном порядке (REQ-4).

    Args:
        config: параметры прогона (пути ``labels_path``/``manifest_path``).
        limit: взять первые ``limit`` вопросов (smoke/отладка, CLI ``--limit``);
            ``None`` — все.

    Returns:
        Кортеж :class:`Query`, отсортированный по ``question_id``.

    Raises:
        EvalConfigError: ``limit`` не положительный.
        EvalDataError: эталоны/манифест не читаются.
    """
    if not isinstance(config, EvalConfig):
        raise EvalConfigError("config must be EvalConfig")
    if limit is not None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise EvalConfigError(f"limit must be a positive int; got {limit!r}")

    labels = tuple(
        label
        for label in load_labels(config.labels_path)
        if label.judge_verdict == "accept"
    )
    formats = _manifest_formats(read_json(config.manifest_path))
    queries = sorted(
        (
            Query(
                question_id=label.question_id,
                document_id=label.document_id,
                question=label.question,
                parent_ids=label.parent_ids,
                question_type=label.question_type,
                answer_span=label.answer_span,
                format=formats.get(label.document_id, "unknown"),
            )
            for label in labels
        ),
        key=lambda query: query.question_id,
    )
    return tuple(queries[:limit] if limit is not None else queries)


def load_corpus_index(
    chunks_dir: Path,
    chunker: str,
    *,
    document_ids: Iterable[str] | None = None,
) -> CorpusIndex:
    """Снимок корпуса из артефактов E2 для ``N_rel`` в nDCG (REQ-8).

    Читаются только ``chunk_id``/``document_id``/``parent_id``/``sequence``/
    ``chunk_order``/``text``; ``text`` нужен ``CorpusIndex`` и наружу не
    пишется. Артефакт каждого документа — ``<document_id>.<chunker>.json``.

    Args:
        chunks_dir: каталог ``chunks/``.
        chunker: конфиг чанкинга прогона.
        document_ids: ограничить набор документов; ``None`` — все артефакты.

    Raises:
        EvalConfigError: пустой ``chunker``.
        EvalDataError: артефакт битый или не содержит ``chunks``.
    """
    if not isinstance(chunker, str) or not chunker:
        raise EvalConfigError("chunker must be a non-empty string")
    wanted = None if document_ids is None else {str(item) for item in document_ids}
    chunks: list[CorpusChunk] = []
    for path in sorted(Path(chunks_dir).glob(f"*.{chunker}.json")):
        artifact = read_json(path)
        if not isinstance(artifact, Mapping):
            raise EvalDataError(f"chunk artifact {path.name!r} is not an object")
        document_id = artifact.get("document_id")
        if not isinstance(document_id, str) or not document_id.strip():
            raise EvalDataError(
                f"chunk artifact {path.name!r} has no document_id"
            )
        if wanted is not None and document_id not in wanted:
            continue
        records = artifact.get("chunks")
        if not isinstance(records, list):
            raise EvalDataError(f"chunk artifact {path.name!r} has no chunks list")
        for record in records:
            if not isinstance(record, Mapping):
                raise EvalDataError(
                    f"chunk artifact {path.name!r} has a non-object chunk"
                )
            # Новый dict: запись артефакта не мутируется (AGENTS.md п.7).
            chunks.append(
                CorpusChunk.from_payload({**record, "document_id": document_id})
            )
    return CorpusIndex.from_chunks(chunks)


def _stack_for_mode(stack: EvalStack, mode: str) -> EvalStack:
    """Контур режима: ``hybrid`` как есть, ``dense_only`` — с пустым sparse."""
    if mode == "hybrid":
        return stack
    if mode == "dense_only":
        return build_stack(
            stack.settings,
            stack.store,
            embedding=stack.embedding,
            sparse=EmptySparseEncoder(stack.sparse),
            reranker=None,
        )
    raise EvalConfigError(
        f"unknown mode {mode!r}; expected one of: {', '.join(MODES)}"
    )


def _zero_timings() -> dict[str, float]:
    """Тайминги неудавшегося запроса: все нули (сумма сходится)."""
    return {name: 0.0 for name in TIMING_FIELDS}


def _validate_timings(timing: Any, question_id: str) -> dict[str, float]:
    """Пять таймингов с проверкой ``total_ms >= sum(компонент)`` (REQ-7).

    Raises:
        EvalRunError: отрицательный тайминг или ``total_ms`` меньше суммы.
    """
    values = {name: float(getattr(timing, name)) for name in TIMING_FIELDS}
    for name, value in values.items():
        if not math.isfinite(value) or value < 0.0:
            raise EvalRunError(
                f"question {question_id!r}: invalid timing {name}={value!r}"
            )
    components = sum(values[name] for name in TIMING_FIELDS if name != "total_ms")
    if values["total_ms"] + _TIMING_EPSILON_MS < components:
        raise EvalRunError(
            f"question {question_id!r}: total_ms={values['total_ms']} is smaller "
            f"than sum of components={components} (REQ-7)"
        )
    return values


def _hit_records(hits: Sequence[SearchHit], question_id: str) -> tuple[HitRecord, ...]:
    """Хиты выдачи → :class:`HitRecord` с 1-based ``rank`` (REQ-25)."""
    records: list[HitRecord] = []
    for rank, hit in enumerate(hits, start=1):
        payload = hit.payload or {}
        document_id = payload.get("document_id")
        if not isinstance(document_id, str) or not document_id.strip():
            raise EvalRunError(
                f"question {question_id!r}: hit {hit.chunk_id!r} has no document_id"
            )
        metric_hit = Hit(
            chunk_id=str(hit.chunk_id),
            document_id=document_id,
            parent_id=payload.get("parent_id"),
            rank=rank,
        )
        records.append(
            HitRecord(
                chunk_id=metric_hit.chunk_id,
                document_id=metric_hit.document_id,
                parent_id=metric_hit.parent_id,
                rank=rank,
                score=float(hit.score),
                dense_score=None if hit.dense_score is None else float(hit.dense_score),
                sparse_score=(
                    None if hit.sparse_score is None else float(hit.sparse_score)
                ),
                rrf_score=None if hit.rrf_score is None else float(hit.rrf_score),
            )
        )
    return tuple(records)


def run_queries(
    stack: EvalStack,
    queries: Sequence[Query],
    *,
    config: EvalConfig,
    mode: str,
    filters: RetrievalFilters,
) -> Iterator[QueryRecord]:
    """Выполняет запросы через ``SearchService.search`` (RISK-12, REQ-7).

    Args:
        stack: собранный контур; для ``dense_only`` sparse-ветка заменяется
            пустой обёрткой (:class:`EmptySparseEncoder`).
        queries: вопросы в стабильном порядке.
        config: лимиты прогона (``top_k``/``prefetch``); реранк выключен.
        mode: ``hybrid`` или ``dense_only``.
        filters: полный скоуп прогона (те же ``session_id``/``tenant_id``/
            ``space_id``, что при индексации).

    Yields:
        :class:`QueryRecord` на каждый вопрос; ошибка запроса не прерывает
        итерацию (``error`` заполнен, тайминги нулевые).

    Raises:
        EvalConfigError: неизвестный режим или фильтр не ``RetrievalFilters``.
        EvalRunError: нарушен контракт таймингов (``total_ms < sum``) или у
            хита нет ``document_id`` — ошибка харнесса, а не запроса.
    """
    if mode not in MODES:
        raise EvalConfigError(
            f"unknown mode {mode!r}; expected one of: {', '.join(MODES)}"
        )
    if not isinstance(filters, RetrievalFilters):
        raise EvalConfigError(
            f"filters must be RetrievalFilters; got {type(filters).__name__}"
        )
    mode_stack = _stack_for_mode(stack, mode)

    for query in queries:
        try:
            result = mode_stack.search.search(
                query.question,
                filters,
                top_k=config.top_k,
                prefetch=config.prefetch,
                use_rerank=False,
            )
        except Exception as exc:  # REQ-16: один запрос не валит прогон
            yield QueryRecord(
                question_id=query.question_id,
                document_id=query.document_id,
                question_type=query.question_type,
                parent_ids=query.parent_ids,
                answer_span=query.answer_span,
                mode=mode,
                hits=(),
                timings=_zero_timings(),
                error=sanitize_message(exc, limit=_MESSAGE_LIMIT),
                error_type=type(exc).__name__,
            )
            continue
        # Нарушение контракта таймингов/выдачи — ошибка харнесса, а не запроса:
        # молча записать такую строку нельзя (EvalRunError пробрасывается).
        timings = _validate_timings(result.timings, query.question_id)
        hits = _hit_records(result.hits, query.question_id)
        yield QueryRecord(
            question_id=query.question_id,
            document_id=query.document_id,
            question_type=query.question_type,
            parent_ids=query.parent_ids,
            answer_span=query.answer_span,
            mode=mode,
            hits=hits,
            timings=timings,
            error=None,
            error_type=None,
        )


def compute_mode_metrics(
    queries: Sequence[Query],
    records: Sequence[QueryRecord],
    index: CorpusIndex,
) -> RetrievalMetrics:
    """Macro-метрики одного режима через :func:`evaluate_retrieval` (REQ-8).

    Ошибка запроса видна как пустая выдача (нулевые метрики), а не как
    выпадение вопроса из среднего.
    """
    gold = tuple(
        GoldQuestion(
            question_id=query.question_id,
            document_id=query.document_id,
            parent_ids=query.parent_ids,
            answer_span=query.answer_span,
        )
        for query in queries
    )
    hits_by_question = {
        record.question_id: tuple(hit.hit for hit in record.hits)
        for record in records
    }
    return evaluate_retrieval(
        gold,
        hits_by_question,
        index,
        ks=(1, 5, 10, 20),
        by_format={query.question_id: query.format for query in queries},
        by_document={query.question_id: query.document_id for query in queries},
    )


def _group_counts(queries: Sequence[Query]) -> tuple[dict[str, int], dict[str, int]]:
    """Число вопросов по формату и по документу (колонка ``n`` в CSV)."""
    by_format: dict[str, int] = {}
    by_document: dict[str, int] = {}
    for query in queries:
        by_format[query.format] = by_format.get(query.format, 0) + 1
        by_document[query.document_id] = by_document.get(query.document_id, 0) + 1
    return by_format, by_document


def _metrics_payload(
    metrics: RetrievalMetrics,
    queries: Sequence[Query],
) -> dict[str, Any]:
    """``metrics.retrieval.<mode>``: overall + разбивки с числом вопросов."""
    by_format_counts, by_document_counts = _group_counts(queries)
    return {
        "overall": {**{k: float(v) for k, v in metrics.flat().items()},
                    "questions": metrics.questions},
        "by_format": {
            str(label): {
                **{k: float(v) for k, v in values.items()},
                "questions": by_format_counts.get(str(label), 0),
            }
            for label, values in metrics.by_format.items()
        },
        "by_document": {
            str(label): {
                **{k: float(v) for k, v in values.items()},
                "questions": by_document_counts.get(str(label), 0),
            }
            for label, values in metrics.by_document.items()
        },
    }


def _split_metric(name: str) -> tuple[str, int | None]:
    """``recall@10`` → ``("recall", 10)``; ``mrr@10`` — аналогично."""
    if "@" not in name:
        return name, None
    base, _, raw = name.partition("@")
    try:
        return base, int(raw)
    except ValueError:  # pragma: no cover - flat() всегда даёт ``name@k``
        return name, None


def _percentile(values: Sequence[float], percentile: int) -> float:
    """Nearest-rank перцентиль для float (``percentile`` в ``[1, 100]``)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = math.ceil(percentile / 100.0 * len(ordered))
    return ordered[max(0, min(len(ordered), rank) - 1)]


def _latency(records: Sequence[QueryRecord]) -> dict[str, Any]:
    """p50/p95 ``total_ms`` и p50 компонент по успешным запросам (REQ-7)."""
    successful = [record for record in records if record.error is None]
    totals = [float(record.timings["total_ms"]) for record in successful]
    p95 = _percentile(totals, 95)
    return {
        "samples": len(successful),
        "total_p50_ms": round(_percentile(totals, 50), 3),
        "total_p95_ms": round(p95, 3),
        "total_max_ms": round(max(totals), 3) if totals else 0.0,
        "embedding_p50_ms": round(
            _percentile([float(r.timings["embedding_ms"]) for r in successful], 50),
            3,
        ),
        "sparse_p50_ms": round(
            _percentile([float(r.timings["sparse_ms"]) for r in successful], 50), 3
        ),
        "search_p50_ms": round(
            _percentile([float(r.timings["search_ms"]) for r in successful], 50), 3
        ),
        "rerank_p50_ms": round(
            _percentile([float(r.timings["rerank_ms"]) for r in successful], 50), 3
        ),
        "nfr_threshold_ms": NFR_P95_MS,
        "nfr_p95_ok": bool(successful) and p95 <= NFR_P95_MS,
    }


def _failure_row(record: QueryRecord, run_id: str) -> dict[str, Any]:
    """Запись ``failures.jsonl`` стадии ``query`` (REQ-16, E3-T4).

    ``mode`` остаётся диагностикой абляции, ``run_id`` — обязательное поле
    единой схемы журнала.
    """
    return {
        "stage": QUERY_STAGE,
        "question_id": record.question_id,
        "mode": record.mode,
        "error_type": record.error_type or "EvalRunError",
        "message": sanitize_message(record.error, limit=_MESSAGE_LIMIT),
        "run_id": run_id,
    }


def _write_csv(path: Path, metrics_by_mode: Mapping[str, RetrievalMetrics],
               queries: Sequence[Query]) -> None:
    """Пишет ``metrics.csv`` long-format: ``mode,scope,metric,k,value,n``."""
    by_format_counts, by_document_counts = _group_counts(queries)
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(("mode", "scope", "metric", "k", "value", "n"))
    for mode, metrics in metrics_by_mode.items():
        scopes: list[tuple[str, int, Mapping[str, float]]] = [
            ("overall", metrics.questions, metrics.flat())
        ]
        for label, values in metrics.by_format.items():
            scopes.append(
                (f"format={label}", by_format_counts.get(str(label), 0), values)
            )
        for label, values in metrics.by_document.items():
            scopes.append(
                (f"document={label}", by_document_counts.get(str(label), 0), values)
            )
        for scope, count, values in scopes:
            for name in sorted(values):
                metric, k = _split_metric(name)
                writer.writerow(
                    (mode, scope, metric, "" if k is None else k,
                     float(values[name]), count)
                )
    _atomic_write_text(path, buffer.getvalue())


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


def _index_field(index_run: Mapping[str, Any], name: str) -> Any:
    """Обязательное поле ``run.json`` индексации (``EvalDataError`` при нет)."""
    if name not in index_run:
        raise EvalDataError(f"index run.json is missing {name!r}")
    return index_run[name]


def _metric_values(run: Mapping[str, Any]) -> dict[str, float]:
    """Плоские retrieval-метрики прогона: ``path → value`` (только ``@k``).

    ``questions``/``n``/``samples`` — счётчики, а не метрики: они не входят в
    сравнение повторных прогонов. Входной ``run`` не мутируется.
    """
    metrics = run.get("metrics")
    retrieval = metrics.get("retrieval") if isinstance(metrics, Mapping) else None
    if not isinstance(retrieval, Mapping):
        return {}
    values: dict[str, float] = {}

    def _add(path: str, key: Any, value: Any) -> None:
        if "@" not in str(key):
            return
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return
        values[path] = float(value)

    for mode, payload in retrieval.items():
        if not isinstance(payload, Mapping):
            continue
        overall = payload.get("overall")
        if isinstance(overall, Mapping):
            for key, value in overall.items():
                _add(f"{mode}.overall.{key}", key, value)
        for scope_name in ("by_format", "by_document"):
            scope = payload.get(scope_name)
            if not isinstance(scope, Mapping):
                continue
            for label, group in scope.items():
                if not isinstance(group, Mapping):
                    continue
                for key, value in group.items():
                    _add(f"{mode}.{scope_name}.{label}.{key}", key, value)
    return values


def metric_drift_pp(
    previous: Mapping[str, Any], current: Mapping[str, Any]
) -> float | None:
    """Максимальное расхождение метрик двух прогонов в п.п. (AC-10).

    Сравниваются только общие ключи ``mode/scope/metric@k``. ``None`` —
    сравнивать нечего (в одном из прогонов нет retrieval-метрик).
    """
    before = _metric_values(previous)
    after = _metric_values(current)
    common = set(before) & set(after)
    if not common:
        return None
    return max(abs(before[key] - after[key]) for key in common) * 100.0


def reproducibility_payload(
    previous: Mapping[str, Any],
    current: Mapping[str, Any],
    *,
    embedder_model: Any = None,
) -> dict[str, Any]:
    """``reproducibility`` для ``run.json``: drift, побитовость stub, допуск.

    Args:
        previous: ``run.json`` первого прогона того же конфига.
        current: ``run.json`` повторного прогона.
        embedder_model: модель dense-провайдера (``"stub"`` → побитовый режим).

    Returns:
        Новый словарь; ``metric_drift_pp`` округлён до 1e-6 п.п.
    """
    before = _metric_values(previous)
    after = _metric_values(current)
    common = set(before) & set(after)
    is_stub = str(embedder_model or "").strip().lower() == "stub"
    if not common:
        return {
            "compared_run_id": previous.get("run_id"),
            "metric_drift_pp": None,
            "stub_bitwise_equal": False,
            "tolerance_pp": REPRODUCIBILITY_TOLERANCE_PP,
            "within_tolerance": None,
            "metrics_compared": 0,
        }
    drift = max(abs(before[key] - after[key]) for key in common) * 100.0
    bitwise = all(before[key] == after[key] for key in common)
    return {
        "compared_run_id": previous.get("run_id"),
        "metric_drift_pp": round(drift, 6),
        "stub_bitwise_equal": bool(is_stub and bitwise),
        "tolerance_pp": REPRODUCIBILITY_TOLERANCE_PP,
        "within_tolerance": drift <= REPRODUCIBILITY_TOLERANCE_PP,
        "metrics_compared": len(common),
    }


def run_retrieval(
    config: EvalConfig,
    *,
    chunker: str,
    stack: EvalStack,
    queries: Sequence[Query],
    modes: Sequence[str],
    corpus_index: CorpusIndex,
    index_run: Mapping[str, Any],
    filters: RetrievalFilters,
    results_dir: Path,
    collection: str | None = None,
    limit: int | None = None,
    run_id: str | None = None,
    now: datetime | None = None,
    client: Any | None = None,
    cleanup: bool = False,
    previous_run: Mapping[str, Any] | None = None,
) -> RetrievalRun:
    """Прогоняет вопросы во всех режимах и пишет артефакты (REQ-7/8/19/25).

    Args:
        config: параметры прогона (лимиты и пути).
        chunker: конфиг чанкинга (имя артефактов ``chunks/``).
        stack: гибридный контур; dense-only собирается из него же.
        queries: принятые вопросы в стабильном порядке.
        modes: режимы из :data:`MODES`.
        corpus_index: снимок корпуса для ``N_rel``.
        index_run: ``run.json`` cold/warm индексации (коллекция и скоуп).
        filters: скоуп прогона из ``index_run``.
        results_dir: корень ``eval/results``.
        collection: имя коллекции; ``None`` — из ``index_run``.
        limit: фактический ``--limit`` (помечается в ``run.json``).
        run_id: готовый идентификатор; ``None`` — из текущего UTC.
        now: момент старта (для детерминированного ``run_id`` в тестах).
        client: клиент Qdrant для снимков изоляции и ``--cleanup``; ``None`` —
            без снимков (offline-тесты на фейковом контуре).
        cleanup: удалить **только** каноничную eval-коллекцию после записи
            ``run.json`` (REQ-24, AC-8). Требует ``client``.
        previous_run: ``run.json`` предыдущего прогона того же конфига; при
            наличии в ``run.json`` пишется ``reproducibility`` (AC-10).

    Returns:
        :class:`RetrievalRun` с ``run.json`` и строками ``per_query.jsonl``.

    Raises:
        EvalConfigError: ``config``/``chunker``/режимы некорректны или
            ``cleanup`` запрошен без клиента.
        EvalDataError: ``run.json`` индексации неполон.
        EvalRunError: нарушен контракт таймингов/выдачи.
    """
    if not isinstance(config, EvalConfig):
        raise EvalConfigError("config must be EvalConfig")
    if not isinstance(chunker, str) or not chunker:
        raise EvalConfigError("chunker must be a non-empty string")
    if not isinstance(filters, RetrievalFilters):
        raise EvalConfigError("filters must be RetrievalFilters")
    mode_names = tuple(modes)
    if not mode_names:
        raise EvalConfigError("modes must not be empty")
    unknown = [mode for mode in mode_names if mode not in MODES]
    if unknown:
        raise EvalConfigError(
            f"unknown modes {unknown!r}; expected one of: {', '.join(MODES)}"
        )
    if len(set(mode_names)) != len(mode_names):
        raise EvalConfigError(f"modes must be unique; got {mode_names!r}")
    if cleanup and client is None:
        raise EvalConfigError("cleanup requires a Qdrant client")

    started = time.perf_counter()
    collection_name = collection or str(_index_field(index_run, "collection_name"))
    digest = str(_index_field(index_run, "config_hash"))
    effective_run_id = run_id or make_run_id(
        now or datetime.now(timezone.utc), digest
    )
    out_dir = Path(results_dir) / effective_run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- 0. Снимок изоляции до запросов (AC-8) ------------------------- #
    counts_before: Mapping[str, int] | None = None
    if client is not None:
        from eval.store.isolation import collection_counts

        counts_before = collection_counts(client)

    # --- 1. Запросы по режимам ----------------------------------------- #
    records_by_mode: dict[str, tuple[QueryRecord, ...]] = {}
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for mode in mode_names:
        mode_records = tuple(
            run_queries(stack, queries, config=config, mode=mode, filters=filters)
        )
        records_by_mode[mode] = mode_records
        for record in mode_records:
            rows.append(record.to_row())
            if record.error is not None:
                failures.append(_failure_row(record, effective_run_id))

    # --- 2. Метрики и тайминги ----------------------------------------- #
    metrics_by_mode = {
        mode: compute_mode_metrics(queries, records, corpus_index)
        for mode, records in records_by_mode.items()
    }
    latency_by_mode = {
        mode: _latency(records) for mode, records in records_by_mode.items()
    }
    retrieval_metrics_payload = {
        mode: _metrics_payload(metrics_by_mode[mode], queries)
        for mode in mode_names
    }

    # --- 2b. Снимок изоляции после запросов (AC-8) --------------------- #
    isolation_payload: dict[str, Any] | None = None
    if client is not None and counts_before is not None:
        from eval.store.isolation import RAG_DEV_COLLECTION, collection_counts

        counts_after = collection_counts(client)
        isolation_payload = {
            "rag_dev_points_before": counts_before.get(RAG_DEV_COLLECTION),
            "rag_dev_points_after": counts_after.get(RAG_DEV_COLLECTION),
            "rag_dev_unchanged": counts_before.get(RAG_DEV_COLLECTION)
            == counts_after.get(RAG_DEV_COLLECTION),
            "collection_points_before": counts_before.get(collection_name),
            "collection_points_after": counts_after.get(collection_name),
            "collections_before": dict(counts_before),
            "collections_after": counts_after,
            "other_collections_unchanged": {
                name: count
                for name, count in counts_before.items()
                if name != collection_name
            }
            == {
                name: count
                for name, count in counts_after.items()
                if name != collection_name
            },
            "scope": {
                "session_id": filters.session_id,
                "tenant_id": filters.tenant_id,
                "space_id": filters.space_id,
            },
        }

    write_jsonl(out_dir / "per_query.jsonl", rows)
    write_jsonl(out_dir / "failures.jsonl", failures)
    _write_csv(out_dir / "metrics.csv", metrics_by_mode, queries)

    # --- 3. run.json ---------------------------------------------------- #
    failed_by_mode = {
        mode: sum(1 for record in records if record.error is not None)
        for mode, records in records_by_mode.items()
    }
    hnsw_ef = index_run.get("hnsw_ef")
    collection_meta = index_run.get("collection")
    ef_construct = DEFAULT_EF_CONSTRUCT
    if isinstance(collection_meta, Mapping):
        raw_ef_construct = collection_meta.get("ef_construct")
        if isinstance(raw_ef_construct, int) and not isinstance(
            raw_ef_construct, bool
        ):
            ef_construct = raw_ef_construct
    # ``hnsw_ef`` не хранится в конфиге коллекции (research-E3-T1 §3 п.8):
    # сервер использует ``ef_construct``, эффективное значение — max с prefetch.
    effective_ef = max(ef_construct, int(config.prefetch))
    embedder_model = index_run.get("embedder_model")
    sparse_model = index_run.get("sparse_model")
    weights = index_run.get("weights")
    if not isinstance(weights, Mapping) or not weights:
        weights = model_weights(
            str(embedder_model or ""), str(sparse_model or "")
        )
    reproducibility = (
        reproducibility_payload(
            previous_run, {"metrics": {"retrieval": retrieval_metrics_payload}},
            embedder_model=embedder_model,
        )
        if previous_run is not None
        else None
    )
    run: dict[str, Any] = {
        "run_id": effective_run_id,
        "stage": "retrieval",
        "started_at": (now or datetime.now(timezone.utc)).astimezone(
            timezone.utc
        ).isoformat(),
        "duration_s": round(time.perf_counter() - started, 3),
        "config_hash": digest,
        "chunker": chunker,
        "collection_name": collection_name,
        "index_run_id": index_run.get("run_id"),
        "hnsw_ef": hnsw_ef,
        "ef_construct": ef_construct,
        "hnsw_ef_source": "server default",
        "effective_ef": effective_ef,
        "embedder_model": embedder_model,
        "sparse_model": sparse_model,
        "sparse_revision": index_run.get("sparse_revision"),
        "sparse_device": index_run.get("sparse_device"),
        "weights": weights,
        "cleanup": bool(cleanup),
        "isolation": isolation_payload,
        "reproducibility": reproducibility,
        "top_k": int(config.top_k),
        "prefetch": int(config.prefetch),
        "rrf_k": int(config.rrf_k),
        "use_rerank": False,
        "modes": list(mode_names),
        "queries_total": len(queries),
        "queries_failed": sum(failed_by_mode.values()),
        "queries_failed_by_mode": failed_by_mode,
        "per_query_rows": len(rows),
        "limit": limit,
        "limited": limit is not None,
        "session_id": filters.session_id,
        "tenant_id": filters.tenant_id,
        "space_id": filters.space_id,
        "metrics": {"retrieval": retrieval_metrics_payload},
        "latency": latency_by_mode,
        "nfr": {
            "threshold_ms": NFR_P95_MS,
            "p95_ok": {
                mode: bool(latency_by_mode[mode]["nfr_p95_ok"])
                for mode in mode_names
            },
        },
        "versions": versions(),
        "peak_rss_mb": peak_rss_mb(),
    }
    write_json(out_dir / "run.json", run)

    if cleanup:
        # Только после записи run.json; удаляется исключительно каноничное
        # имя rag_eval_<64 hex> (REQ-24, AC-8). Каталог прогона сохраняется.
        from eval.store.client import is_local_client, qdrant_call
        from eval.store.collection import delete_eval_collections
        from eval.store.isolation import RAG_DEV_COLLECTION, collection_counts

        deleted = delete_eval_collections(client, name=collection_name)
        local = is_local_client(client)
        exists_after = qdrant_call(
            "collection_exists",
            lambda: client.collection_exists(collection_name),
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
        write_json(out_dir / "run.json", run)

    return RetrievalRun(
        run_id=effective_run_id,
        out_dir=out_dir,
        run=run,
        per_query=tuple(rows),
    )
