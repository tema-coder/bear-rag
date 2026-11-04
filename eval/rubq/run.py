"""RuBQ 2.0 baseline: индексация подвыборки, retrieval и метрики (E4-T2).

Прогон полностью изолирован от локального корпуса E3 (research-08 §7):

* коллекция ``rag_eval_rubq_<config_hash[:8]>_<subset_sha256[:8]>``;
* scope ``session_id="eval-rubq"``, ``tenant_id="eval"``, ``space_id="rubq"``;
* один параграф = один чанк (``parent_id=None``, ``document_id=str(uid)``,
  ``chunk_order=0``), payload — ровно ключи ``PAYLOAD_KEYS``;
* поиск только через :meth:`SearchService.search` (``top_k=50``,
  ``prefetch=50``, без реранкера).

Warm-gate (REQ-11): коллекция есть, ``count(exact)`` совпал, в metadata лежат
те же ``subset_sha256``/``embedder_revision`` → ``indexed=0`` и ни одного
``upsert``. Dense-эмбеддинги кэшируются в ``eval/.cache/`` (ключ
``sha256(subset_sha256 + embedder_revision + max_tokens)``); кэш
возобновляемый: после падения прогон продолжает с последней записанной пачки.

Метрики — research-08 §6: Recall@10/50, nDCG@10 (binary), MRR@10,
``hit_rate@50``, ``n_queries_without_hit``, распределение числа золотых;
macro по всем запросам, tie-break ``(-score, int(uid))``; bootstrap CI95 для
Recall@10/nDCG@10/MRR@10. Тексты параграфов/вопросов не логируются и в
артефакты не попадают — только id, скоры и тайминги.
"""

from __future__ import annotations

import csv
import hashlib
import io
import logging
import math
import os
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final
from uuid import UUID, uuid5

from eval.config import make_run_id
from eval.datasets.extract import sanitize_message
from eval.errors import EvalConfigError, EvalDataError
from eval.io.jsonl import read_json, write_json, write_jsonl
from eval.metrics.bootstrap import bootstrap_ci
from eval.rubq.load import RubqSubset
from eval.runtime import MEMORY_LIMIT_MB, memory_guard, peak_rss_mb, versions
from eval.store.client import is_local_client, qdrant_call
from eval.store.collection import (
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
from rag_parser.application.index_document import POINT_NAMESPACE
from rag_parser.core.errors import ConfigurationError
from rag_parser.core.ports import RetrievalFilters, SparseVector, VectorPoint

__all__ = [
    "RUBQ_CHUNKER",
    "RUBQ_DATASET",
    "RUBQ_NAMESPACE",
    "RUBQ_PREFETCH",
    "RUBQ_SESSION_ID",
    "RUBQ_SPACE_ID",
    "RUBQ_TENANT_ID",
    "RUBQ_TOP_K",
    "QUERY_STAGE",
    "RubqIndex",
    "RubqRun",
    "compute_rubq_metrics",
    "index_rubq",
    "run_rubq",
]

logger = logging.getLogger(__name__)

#: Имя датасета в ``run.json``: не смешивать с локальными метриками E3.
RUBQ_DATASET: Final[str] = "rubq2"

#: Изолированный scope внешнего baseline (research-08 §7.2).
RUBQ_SESSION_ID: Final[str] = "eval-rubq"
RUBQ_TENANT_ID: Final[str] = "eval"
RUBQ_SPACE_ID: Final[str] = "rubq"

#: Метка чанкера в ``config_hash``: перечанкинга нет, 1 параграф = 1 чанк.
RUBQ_CHUNKER: Final[str] = "rubq"

#: Лимиты baseline (research-08 §6.5): top_k=prefetch=50, без реранка.
RUBQ_TOP_K: Final[int] = 50
RUBQ_PREFETCH: Final[int] = 50

#: Версия документа в payload (одна версия корпуса).
RUBQ_DOCUMENT_VERSION: Final[int] = 1

#: Стадия записей ``failures.jsonl`` для ошибок запроса.
QUERY_STAGE: Final[str] = "query"

#: Замороженный namespace uuid5 для ``chunk_uuid`` параграфа (research-08 §7.4).
RUBQ_NAMESPACE: Final[UUID] = UUID("61f600fa-ac39-5e8a-8250-5d68105f12c5")

#: Размер пачки upsert (QdrantVectorStore дополнительно режет по 64).
UPSERT_BATCH: Final[int] = 128

#: Размер пачки sparse-кэша: ограничивает число SparseVector в памяти
#: (SPLADE-энкодинг 5000 пассажей иначе даёт пик в гигабайты).
SPARSE_CACHE_BATCH: Final[int] = 64

#: Бюджет токенов на один dense-forward: длинные параграфы RuBQ (до ~3.3k
#: токенов) при batch=32 давали CUDA OOM на GTX 1660 (6 GiB). Гибкие пачки по
#: бюджету сохраняют порядок и возобновляемость кэша.
DENSE_TOKEN_BUDGET: Final[int] = 2048

#: Предел сообщения в ``failures.jsonl`` (как в E2/E3).
_MESSAGE_LIMIT: Final[int] = 2048

#: ``breadcrumb``/``filename`` фиксированы: заголовка статьи в датасете нет.
_BREADCRUMB: Final[str] = ""
_FILENAME: Final[str] = "rubq2-dev"
_MIME_TYPE: Final[str] = "text/plain"


@dataclass(frozen=True, slots=True)
class RubqIndex:
    """Итог индексации подвыборки (cold/warm) и источник dense-векторов."""

    collection: CollectionActuals
    indexed: int
    cold: bool
    cold_duration_s: float | None
    warm_duration_s: float | None
    dense_source: str
    sparse_source: str
    passages: int


@dataclass(frozen=True, slots=True)
class RubqRun:
    """Итог retrieval-прогона: артефакты, ``run.json`` и журнал запросов."""

    run_id: str
    out_dir: Path
    run: Mapping[str, Any]
    per_query: tuple[Mapping[str, Any], ...]


# --------------------------------------------------------------------------- #
# Чистые метрики (research-08 §6.2)
# --------------------------------------------------------------------------- #


def _uid_key(passage_id: str) -> int:
    """Числовой ключ tie-break; нечисловой id — в конец (защита инварианта)."""
    try:
        return int(passage_id)
    except (TypeError, ValueError):  # pragma: no cover - uid всегда числовой
        return 1 << 62


def _rank_hits(
    hits: Sequence[tuple[str, float]],
) -> tuple[str, ...]:
    """Дедуп + детерминированный порядок ``(-score, int(uid))``."""
    ordered = sorted(
        ((str(passage_id), float(score)) for passage_id, score in hits),
        key=lambda item: (-item[1], _uid_key(item[0])),
    )
    seen: set[str] = set()
    ranked: list[str] = []
    for passage_id, _score in ordered:
        if passage_id in seen:
            continue
        seen.add(passage_id)
        ranked.append(passage_id)
    return tuple(ranked)


def _ndcg_at_10(ranked: Sequence[str], gold: set[str]) -> float:
    """Binary nDCG@10: ``IDCG`` по ``min(10, |G_q|)``; ``IDCG=0`` → 0.0."""
    dcg = sum(
        1.0 / math.log2(position + 1)
        for position, passage_id in enumerate(ranked[:10], start=1)
        if passage_id in gold
    )
    ideal = min(10, len(gold))
    idcg = sum(1.0 / math.log2(position + 1) for position in range(1, ideal + 1))
    return dcg / idcg if idcg else 0.0


def _mrr_at_10(ranked: Sequence[str], gold: set[str]) -> float:
    for position, passage_id in enumerate(ranked[:10], start=1):
        if passage_id in gold:
            return 1.0 / position
    return 0.0


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def compute_rubq_metrics(
    query_ids: Sequence[str],
    qrels: Sequence[Mapping[str, Any]],
    hits_by_query: Mapping[str, Sequence[tuple[str, float]]],
    *,
    n_boot: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Macro-метрики RuBQ baseline + bootstrap CI95 (research-08 §6).

    Args:
        query_ids: все запросы подвыборки (знаменатель macro = их число).
        qrels: строки qrels; ``rel=1`` — золотые, ``rel=0``/отсутствие — 0.
        hits_by_query: ``query_id → [(passage_id, score), ...]``.
        n_boot/seed/alpha: параметры bootstrap (REQ-21).

    Returns:
        Новый dict: ``metrics``, ``ci95`` (``value/lo/hi``), ``queries``,
        ``usable_queries``, ``n_queries_without_hit``, ``n_gold_in_subset``.
    """
    ids = tuple(str(query_id) for query_id in query_ids)
    gold_by_query: dict[str, set[str]] = {}
    for row in qrels:
        if int(row.get("rel", 0)) != 1:
            continue
        query_id = str(row.get("query_id"))
        gold_by_query.setdefault(query_id, set()).add(str(row.get("passage_id")))

    recall10: list[float] = []
    recall50: list[float] = []
    ndcg10: list[float] = []
    mrr10: list[float] = []
    hit50: list[float] = []
    without_hit = 0
    for query_id in ids:
        gold = gold_by_query.get(query_id, set())
        ranked = _rank_hits(tuple(hits_by_query.get(query_id, ())))
        recall10.append(1.0 if any(item in gold for item in ranked[:10]) else 0.0)
        recall50.append(1.0 if any(item in gold for item in ranked[:50]) else 0.0)
        ndcg10.append(_ndcg_at_10(ranked, gold))
        mrr10.append(_mrr_at_10(ranked, gold))
        hit = 1.0 if any(item in gold for item in ranked[:50]) else 0.0
        hit50.append(hit)
        if hit == 0.0:
            without_hit += 1

    metrics = {
        "recall@10": _mean(recall10),
        "recall@50": _mean(recall50),
        "ndcg@10": _mean(ndcg10),
        "mrr@10": _mean(mrr10),
        "hit_rate@50": _mean(hit50),
    }
    ci95 = {}
    for name, values in (
        ("recall@10", recall10),
        ("ndcg@10", ndcg10),
        ("mrr@10", mrr10),
    ):
        mean, lo, hi = bootstrap_ci(values, n=n_boot, seed=seed, alpha=alpha)
        ci95[name] = {"value": mean, "lo": lo, "hi": hi}

    gold_counts = [len(gold_by_query.get(query_id, set())) for query_id in ids]
    return {
        "metrics": metrics,
        "ci95": ci95,
        "queries": len(ids),
        "usable_queries": sum(1 for count in gold_counts if count > 0),
        "n_queries_without_hit": without_hit,
        "n_gold_in_subset": {
            "min": min(gold_counts) if gold_counts else 0,
            "median": float(_median(gold_counts)) if gold_counts else 0.0,
            "max": max(gold_counts) if gold_counts else 0,
        },
    }


def _median(values: Sequence[int]) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[middle])
    return (ordered[middle - 1] + ordered[middle]) / 2.0


# --------------------------------------------------------------------------- #
# Чанки, payload, id точек (research-08 §7.3/§7.4)
# --------------------------------------------------------------------------- #


def _passage_id(row: Mapping[str, Any]) -> str:
    value = row.get("passage_id")
    if not isinstance(value, str) or not value.isdigit():
        raise EvalDataError("passages.jsonl: passage_id must be a decimal string")
    return value


def _chunk_uuid(passage_id: str) -> UUID:
    return uuid5(RUBQ_NAMESPACE, str(passage_id))


def _point_id(
    *,
    passage_id: str,
    session_id: str,
    tenant_id: str,
    space_id: str,
) -> UUID:
    return uuid5(
        POINT_NAMESPACE,
        f"{tenant_id}:{space_id}:{session_id}:{_chunk_uuid(passage_id)}",
    )


def _token_count(text: str) -> int:
    """Токены по локальному BPE (fallback — whitespace-токены)."""
    try:
        from eval.text.tokens import token_count

        return int(token_count(text))
    except Exception:  # pragma: no cover - BPE отсутствует/повреждён
        return len(text.split())


def _payload(
    row: Mapping[str, Any],
    *,
    sequence: int,
    session_id: str,
    tenant_id: str,
    space_id: str,
    token_count: int | None = None,
) -> dict[str, Any]:
    """Payload точки ровно по ``PAYLOAD_KEYS`` (новый dict на каждый параграф)."""
    passage_id = _passage_id(row)
    text = str(row.get("text", ""))
    if not text.strip():
        raise EvalDataError(
            f"passage {passage_id} has empty text; corpus is invalid"
        )
    return {
        "chunk_id": passage_id,
        "document_id": passage_id,
        "document_version": RUBQ_DOCUMENT_VERSION,
        "sequence": int(sequence),
        "session_id": session_id,
        "tenant_id": tenant_id,
        "space_id": space_id,
        "block_type": "text",
        "parent_id": None,
        "breadcrumb": _BREADCRUMB,
        "chunk_order": 0,
        "token_count": (
            int(token_count) if token_count is not None else _token_count(text)
        ),
        "mime_type": _MIME_TYPE,
        "filename": _FILENAME,
        "text": text,
        "text_for_embedding": text,
    }


# --------------------------------------------------------------------------- #
# Dense-кэш (research-08 §8.5): возобновляемый memmap
# --------------------------------------------------------------------------- #


def _dense_cache_key(
    subset_sha256: str, embedder_revision: str, max_tokens: int
) -> str:
    raw = f"{subset_sha256}:{embedder_revision}:{int(max_tokens)}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _dense_batches(
    token_counts: Sequence[int], start: int, budget: int
) -> list[tuple[int, int]]:
    """Гибкие пачки по бюджету токенов (порядок сохраняется).

    Длинный параграф может превысить бюджет — он всё равно идёт один, иначе
    прогон не продвинется. Границы детерминированы: возобновление кэша с
    ``rows_done`` пересобирает пачки от этой позиции.
    """
    total = len(token_counts)
    batches: list[tuple[int, int]] = []
    index = start
    while index < total:
        stop = index
        used = 0
        while stop < total:
            cost = max(1, int(token_counts[stop]))
            if stop > index and used + cost > budget:
                break
            used += cost
            stop += 1
        batches.append((index, stop))
        index = stop
    return batches


def _dense_vectors(
    stack: Any,
    texts: Sequence[str],
    passage_ids: Sequence[str],
    token_counts: Sequence[int],
    *,
    cache_dir: Path | None,
    subset_sha256: str,
    embedder_revision: str,
    max_tokens: int,
    token_budget: int = DENSE_TOKEN_BUDGET,
) -> tuple[Any, str]:
    """Dense-векторы корпуса: из кэша или батчевый расчёт с checkpoint'ом.

    Пачки строятся по бюджету токенов (:data:`DENSE_TOKEN_BUDGET`), а не по
    фиксированному числу текстов: длинные параграфы RuBQ иначе дают CUDA OOM.

    Returns:
        ``(numpy.ndarray float32 [N, dim], source)``; ``source`` ∈
        ``{"cache", "computed", "resumed"}``.
    """
    import numpy as np

    total = len(texts)
    dim = int(stack.embedding.dimension)
    model_name = str(stack.embedding.info().model_name)
    ids_sha256 = hashlib.sha256(
        "\n".join(str(item) for item in passage_ids).encode("utf-8")
    ).hexdigest()

    if cache_dir is None:
        vectors = np.empty((total, dim), dtype=np.float32)
        for start, stop in _dense_batches(token_counts, 0, token_budget):
            chunk = list(texts[start:stop])
            array = np.asarray(
                stack.embedding.embed_batch(chunk), dtype=np.float32
            )
            if array.shape != (len(chunk), dim):
                raise ConfigurationError(
                    "embedding dimension does not match collection schema"
                )
            vectors[start:stop] = array
        return vectors, "computed"

    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    key = _dense_cache_key(subset_sha256, embedder_revision, max_tokens)
    array_path = cache_root / f"rubq_dense_{key}.npy"
    meta_path = cache_root / f"rubq_dense_{key}.json"

    def _meta(rows_done: int) -> dict[str, Any]:
        return {
            "subset_sha256": subset_sha256,
            "embedder_revision": embedder_revision,
            "max_tokens": int(max_tokens),
            "model_name": model_name,
            "dim": dim,
            "passage_ids_sha256": ids_sha256,
            "rows_done": int(rows_done),
            "total": total,
            "token_budget": int(token_budget),
        }

    rows_done = 0
    resumable = False
    meta: Mapping[str, Any] | None = None
    if array_path.is_file() and meta_path.is_file():
        try:
            loaded = read_json(meta_path)
        except EvalDataError:
            loaded = None
        if isinstance(loaded, Mapping):
            meta = loaded
            resumable = (
                meta.get("subset_sha256") == subset_sha256
                and str(meta.get("embedder_revision") or "") == embedder_revision
                and int(meta.get("max_tokens", -1)) == int(max_tokens)
                and meta.get("model_name") == model_name
                and int(meta.get("dim", -1)) == dim
                and meta.get("passage_ids_sha256") == ids_sha256
                and int(meta.get("total", -1)) == total
            )
        if resumable and meta is not None:
            rows_done = int(meta.get("rows_done", 0))
            if not 0 <= rows_done <= total:
                resumable = False
                rows_done = 0

    if resumable and rows_done == total:
        return (
            np.asarray(np.load(array_path, mmap_mode="r"), dtype=np.float32),
            "cache",
        )

    if resumable:
        matrix = np.lib.format.open_memmap(array_path, mode="r+")
        source = "resumed"
        logger.info(
            "rubq dense cache resume: %d/%d passages", rows_done, total
        )
    else:
        matrix = np.lib.format.open_memmap(
            array_path, mode="w+", dtype=np.float32, shape=(total, dim)
        )
        rows_done = 0
        source = "computed"

    try:
        batches = _dense_batches(token_counts, rows_done, token_budget)
        for number, (start, stop) in enumerate(batches, start=1):
            chunk = list(texts[start:stop])
            array = np.asarray(
                stack.embedding.embed_batch(chunk), dtype=np.float32
            )
            if array.shape != (len(chunk), dim):
                raise ConfigurationError(
                    "embedding dimension does not match collection schema"
                )
            matrix[start:stop] = array
            matrix.flush()
            rows_done = stop
            write_json(meta_path, _meta(rows_done))
            if number % 10 == 0 or rows_done == total:
                print(
                    f"rubq index dense: {rows_done}/{total} "
                    f"(source={source}, batches={number}/{len(batches)})",
                    flush=True,
                )
    finally:
        del matrix
    return (
        np.asarray(np.load(array_path, mmap_mode="r"), dtype=np.float32),
        source,
    )


@dataclass(frozen=True, slots=True)
class _SparseCache:
    """Плоские массивы sparse-векторов (compact, без списка SparseVector).

    ``indices``/``values`` — конкатенация всех ненулевых компонент,
    ``offsets`` — границы ``N+1``. Такое представление позволяет читать
    корпус пачками и не держать 5000 ``SparseVector`` в памяти (E4-T2b).
    """

    indices: Any
    values: Any
    offsets: Any
    source: str

    @property
    def total(self) -> int:
        return int(self.offsets.shape[0]) - 1

    def vector(self, position: int) -> SparseVector:
        """Восстанавливает ``SparseVector`` строки ``position`` (только она)."""
        start = int(self.offsets[position])
        stop = int(self.offsets[position + 1])
        return SparseVector(
            indices=tuple(int(value) for value in self.indices[start:stop]),
            values=tuple(float(value) for value in self.values[start:stop]),
        )


def _sparse_cache_key(
    subset_sha256: str,
    sparse_revision: str,
    model_name: str,
    max_tokens: int,
    top_terms: int,
) -> str:
    """Ключ sparse-кэша: подвыборка + энкодер + его лимиты."""
    raw = (
        f"{subset_sha256}:{sparse_revision}:{model_name}:"
        f"{int(max_tokens)}:{int(top_terms)}"
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _fixed_batches(
    total: int, start: int, batch_size: int
) -> list[tuple[int, int]]:
    """Детерминированные пачки от ``start`` (возобновление с границы пачки)."""
    size = max(1, int(batch_size))
    return [(index, min(index + size, total)) for index in range(start, total, size)]


def _sparse_shard_path(cache_root: Path, key: str, start: int) -> Path:
    return cache_root / f"rubq_sparse_{key}.{start:06d}.npz"


def _sparse_shard_glob(cache_root: Path, key: str) -> str:
    # Точка перед ``*`` не даёт шаблону совпасть с финальным файлом
    # ``rubq_sparse_<key>.npz`` (у него нет второго сегмента).
    return f"rubq_sparse_{key}.*.npz"


def _write_sparse_shard(
    cache_root: Path, key: str, start: int, vectors: Sequence[SparseVector]
) -> None:
    """Атомарно пишет одну пачку sparse-векторов в ``.npz``-шард."""
    import numpy as np

    indices: list[int] = []
    values: list[float] = []
    offsets: list[int] = [0]
    for vector in vectors:
        if len(vector.indices) != len(vector.values):
            raise ConfigurationError(
                "sparse vector has mismatched indices/values lengths"
            )
        indices.extend(int(item) for item in vector.indices)
        values.extend(float(item) for item in vector.values)
        offsets.append(len(indices))

    target = _sparse_shard_path(cache_root, key, start)
    descriptor, tmp_name = tempfile.mkstemp(
        dir=cache_root, prefix=f".{target.name}.", suffix=".npz"
    )
    os.close(descriptor)
    try:
        np.savez(
            tmp_name,
            indices=np.asarray(indices, dtype=np.int32),
            values=np.asarray(values, dtype=np.float32),
            offsets=np.asarray(offsets, dtype=np.int64),
        )
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _merge_sparse_shards(cache_root: Path, key: str, total: int) -> Path:
    """Сливает шарды в один ``rubq_sparse_<key>.npz`` (indices/values/offsets)."""
    import numpy as np

    shards = sorted(
        cache_root.glob(_sparse_shard_glob(cache_root, key)),
        key=lambda path: int(path.stem.rsplit(".", 1)[-1]),
    )
    indices_parts: list[Any] = []
    values_parts: list[Any] = []
    offsets_parts: list[Any] = []
    base_nnz = 0
    rows = 0
    for path in shards:
        with np.load(path) as data:
            indices = np.asarray(data["indices"], dtype=np.int32)
            values = np.asarray(data["values"], dtype=np.float32)
            offsets = np.asarray(data["offsets"], dtype=np.int64)
        offsets_parts.append(offsets[:-1] + base_nnz)
        indices_parts.append(indices)
        values_parts.append(values)
        base_nnz += int(offsets[-1])
        rows += int(offsets.shape[0]) - 1

    if rows != int(total):
        raise ConfigurationError(
            f"sparse cache is incomplete: {rows} rows, expected {total}"
        )
    merged_offsets = (
        np.concatenate([*offsets_parts, np.asarray([base_nnz], dtype=np.int64)])
        if offsets_parts
        else np.zeros(1, dtype=np.int64)
    )
    merged_indices = (
        np.concatenate(indices_parts) if indices_parts else np.zeros(0, np.int32)
    )
    merged_values = (
        np.concatenate(values_parts) if values_parts else np.zeros(0, np.float32)
    )
    final_path = cache_root / f"rubq_sparse_{key}.npz"
    tmp_path = cache_root / f".rubq_sparse_{key}.tmp.npz"
    np.savez(
        tmp_path,
        indices=merged_indices,
        values=merged_values,
        offsets=merged_offsets,
    )
    os.replace(tmp_path, final_path)
    for path in shards:
        path.unlink()
    return final_path


def _load_sparse_cache(path: Path, *, source: str) -> _SparseCache:
    import numpy as np

    with np.load(path) as data:
        return _SparseCache(
            indices=np.array(data["indices"], dtype=np.int32),
            values=np.array(data["values"], dtype=np.float32),
            offsets=np.array(data["offsets"], dtype=np.int64),
            source=source,
        )


def _sparse_meta(
    *,
    subset_sha256: str,
    sparse_revision: str,
    model_name: str,
    max_tokens: int,
    top_terms: int,
    passage_ids_sha256: str,
    rows_done: int,
    total: int,
) -> dict[str, Any]:
    return {
        "subset_sha256": subset_sha256,
        "sparse_revision": sparse_revision,
        "model_name": model_name,
        "max_tokens": int(max_tokens),
        "top_terms": int(top_terms),
        "passage_ids_sha256": passage_ids_sha256,
        "rows_done": int(rows_done),
        "total": int(total),
    }


def _sparse_cache(
    stack: Any,
    texts: Sequence[str],
    passage_ids: Sequence[str],
    *,
    cache_dir: Path | None,
    subset_sha256: str,
    sparse_revision: str,
    model_name: str,
    max_tokens: int,
    top_terms: int,
    batch_size: int = SPARSE_CACHE_BATCH,
    memory_limit_mb: float = MEMORY_LIMIT_MB,
) -> _SparseCache:
    """Sparse-векторы корпуса: кэш на диске или потоковое кодирование.

    С диском: шарды ``rubq_sparse_<key>.<start>.npz`` пишутся атомарно после
    каждой пачки, поэтому падение не теряет уже посчитанное; после
    завершения шарды сливаются в ``rubq_sparse_<key>.npz``. Без кэша
    (``cache_dir=None``) векторы всё равно накапливаются плоскими массивами,
    а не списком ``SparseVector``.

    Returns:
        :class:`_SparseCache`; ``source`` ∈ ``{"cache", "computed", "resumed"}``.
    """
    import numpy as np

    total = len(texts)
    ids_sha256 = hashlib.sha256(
        "\n".join(str(item) for item in passage_ids).encode("utf-8")
    ).hexdigest()

    if cache_dir is None:
        indices: list[int] = []
        values: list[float] = []
        offsets: list[int] = [0]
        for start, stop in _fixed_batches(total, 0, batch_size):
            vectors = stack.sparse.encode_batch(list(texts[start:stop]))
            if len(vectors) != stop - start:
                raise ConfigurationError(
                    "sparse encoder returned unexpected batch size"
                )
            memory_guard("index/sparse", limit_mb=memory_limit_mb)
            for vector in vectors:
                indices.extend(int(item) for item in vector.indices)
                values.extend(float(item) for item in vector.values)
                offsets.append(len(indices))
        return _SparseCache(
            indices=np.asarray(indices, dtype=np.int32),
            values=np.asarray(values, dtype=np.float32),
            offsets=np.asarray(offsets, dtype=np.int64),
            source="computed",
        )

    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    key = _sparse_cache_key(
        subset_sha256, sparse_revision, model_name, max_tokens, top_terms
    )
    final_path = cache_root / f"rubq_sparse_{key}.npz"
    meta_path = cache_root / f"rubq_sparse_{key}.json"
    expected = _sparse_meta(
        subset_sha256=subset_sha256,
        sparse_revision=sparse_revision,
        model_name=model_name,
        max_tokens=max_tokens,
        top_terms=top_terms,
        passage_ids_sha256=ids_sha256,
        rows_done=0,
        total=total,
    )

    meta: Mapping[str, Any] | None = None
    if meta_path.is_file():
        try:
            loaded = read_json(meta_path)
        except EvalDataError:
            loaded = None
        if isinstance(loaded, Mapping):
            meta = loaded
    resumable = isinstance(meta, Mapping) and all(
        meta.get(field) == value
        for field, value in expected.items()
        if field != "rows_done"
    )
    if resumable and int(meta.get("total", -1)) != total:  # pragma: no cover
        resumable = False

    if resumable and final_path.is_file():
        cached = _load_sparse_cache(final_path, source="cache")
        if cached.total == total:
            return cached

    rows_done = 0
    if resumable:
        shards = sorted(
            cache_root.glob(_sparse_shard_glob(cache_root, key)),
            key=lambda path: int(path.stem.rsplit(".", 1)[-1]),
        )
        covered = 0
        contiguous = True
        for path in shards:
            start = int(path.stem.rsplit(".", 1)[-1])
            with np.load(path) as data:
                length = int(np.asarray(data["offsets"]).shape[0]) - 1
            if start != covered:
                contiguous = False
                break
            covered += length
        if contiguous and covered <= total:
            rows_done = covered
        else:  # pragma: no cover - защита от повреждённого кэша
            resumable = False

    if not resumable and rows_done == 0:
        # Чужой/несовместимый кэш: удаляем только свои шарды этого ключа.
        for path in cache_root.glob(_sparse_shard_glob(cache_root, key)):
            path.unlink()
        if final_path.is_file():
            final_path.unlink()

    resumed = rows_done > 0
    if resumed:
        logger.info(
            "rubq sparse cache resume: %d/%d passages", rows_done, total
        )

    for start, stop in _fixed_batches(total, rows_done, batch_size):
        vectors = stack.sparse.encode_batch(list(texts[start:stop]))
        if len(vectors) != stop - start:
            raise ConfigurationError(
                "sparse encoder returned unexpected batch size"
            )
        memory_guard("index/sparse", limit_mb=memory_limit_mb)
        _write_sparse_shard(cache_root, key, start, vectors)
        rows_done = stop
        write_json(
            meta_path,
            _sparse_meta(
                subset_sha256=subset_sha256,
                sparse_revision=sparse_revision,
                model_name=model_name,
                max_tokens=max_tokens,
                top_terms=top_terms,
                passage_ids_sha256=ids_sha256,
                rows_done=rows_done,
                total=total,
            ),
        )
        if rows_done % max(batch_size * 4, 1) == 0 or rows_done == total:
            print(
                f"rubq index sparse: {rows_done}/{total} "
                f"(source={'resumed' if resumed else 'computed'})",
                flush=True,
            )

    final_path = _merge_sparse_shards(cache_root, key, total)
    write_json(
        meta_path,
        _sparse_meta(
            subset_sha256=subset_sha256,
            sparse_revision=sparse_revision,
            model_name=model_name,
            max_tokens=max_tokens,
            top_terms=top_terms,
            passage_ids_sha256=ids_sha256,
            rows_done=total,
            total=total,
        ),
    )
    return _load_sparse_cache(final_path, source="resumed" if resumed else "computed")


# --------------------------------------------------------------------------- #
# Индексация
# --------------------------------------------------------------------------- #


def _warm_check(
    client: Any,
    collection: str,
    *,
    dim: int,
    config_digest: str,
    subset_sha256: str,
    embedder_revision: str,
    expected_passages: int,
) -> CollectionActuals:
    """Warm-gate: коллекция, count, metadata; расхождение → ``ConfigurationError``."""
    actual = verify_eval_collection(
        client,
        collection,
        dim=dim,
        config_hash=config_digest,
        prefetch=RUBQ_PREFETCH,
    )
    if actual.points_count != expected_passages:
        raise ConfigurationError(
            f"eval collection {collection!r} has {actual.points_count} points, "
            f"expected {expected_passages}; use --rebuild"
        )
    metadata = actual.metadata
    if (
        metadata.get("dataset") != RUBQ_DATASET
        or metadata.get("subset_sha256") != subset_sha256
        or str(metadata.get("embedder_revision") or "") != embedder_revision
    ):
        raise ConfigurationError(
            f"eval collection {collection!r} belongs to another subset/embedder; "
            "use --rebuild"
        )
    return actual


def index_rubq(
    subset: RubqSubset,
    *,
    stack: Any,
    client: Any,
    collection: str,
    config_digest: str,
    rebuild: bool = False,
    cache_dir: Path | None = None,
    batch_size: int = UPSERT_BATCH,
    session_id: str = RUBQ_SESSION_ID,
    tenant_id: str = RUBQ_TENANT_ID,
    space_id: str = RUBQ_SPACE_ID,
    memory_limit_mb: float = MEMORY_LIMIT_MB,
) -> RubqIndex:
    """Cold/warm индексация 5 000 параграфов в изолированную коллекцию.

    Args:
        subset: провалидированная подвыборка RuBQ 2.0.
        stack: контур с dense/sparse провайдерами и ``VectorStore``.
        client: клиент Qdrant для lifecycle/проверок коллекции.
        collection: ``rag_eval_rubq_<c8>_<s8>``.
        config_digest: полный ``config_hash`` (REQ-11).
        rebuild: удалить коллекцию и проиндексировать заново.
        cache_dir: каталог dense-кэша; ``None`` — без кэша.
        batch_size: размер пачки upsert (64–256).
        session_id/tenant_id/space_id: явный scope; для RuBQ —
            ``eval-rubq``/``eval``/``rubq``. ``tenant_id``/``space_id`` должны
            совпадать со ``stack.settings`` (их пишет payload).
        memory_limit_mb: порог ``VmHWM`` для guard-а (E4-T2b).

    Returns:
        :class:`RubqIndex`; warm-прогон даёт ``indexed=0``.

    Raises:
        ConfigurationError: имя/скоуп/коллекция не соответствуют конфигу или
            число точек после индексации не совпало.
        EvalDataError: в параграфе нет текста/нечисловой ``passage_id``.
        VectorStoreUnavailableError: Qdrant недоступен.
    """
    require_eval_name(collection)
    if not isinstance(config_digest, str) or len(config_digest) != 64:
        raise EvalConfigError("config_digest must be a 64-char hex digest")
    if not isinstance(batch_size, int) or not 1 <= batch_size <= 256:
        raise EvalConfigError("batch_size must be an int in [1, 256]")
    if str(getattr(stack.settings, "DEFAULT_TENANT_ID", "")) != tenant_id:
        raise ConfigurationError(
            "tenant_id does not match stack settings; build the stack with it"
        )
    if str(getattr(stack.settings, "DEFAULT_SPACE_ID", "")) != space_id:
        raise ConfigurationError(
            "space_id does not match stack settings; build the stack with it"
        )

    passages = tuple(subset.passages)
    expected = len(passages)
    if expected == 0:
        raise EvalDataError("RuBQ subset has no passages")
    subset_sha256 = subset.subset_sha256
    dim = int(stack.embedding.dimension)
    info = stack.embedding.info()
    embedder_revision = str(info.revision or "")
    max_tokens = int(info.max_tokens or getattr(
        stack.settings, "EMBEDDING_MAX_TOKENS", 8192
    ))

    local = is_local_client(client)
    started = time.perf_counter()
    exists = qdrant_call(
        "collection_exists",
        lambda: client.collection_exists(collection),
        local=local,
    )
    if rebuild and exists:
        delete_eval_collections(client, name=collection)
        exists = False

    if exists:
        actual = _warm_check(
            client,
            collection,
            dim=dim,
            config_digest=config_digest,
            subset_sha256=subset_sha256,
            embedder_revision=embedder_revision,
            expected_passages=expected,
        )
        duration = time.perf_counter() - started
        print(
            f"rubq index warm: indexed=0 collection={collection} "
            f"points={actual.points_count} duration_s={duration:.1f}",
            flush=True,
        )
        return RubqIndex(
            collection=actual,
            indexed=0,
            cold=False,
            cold_duration_s=None,
            warm_duration_s=round(duration, 3),
            dense_source="warm",
            sparse_source="warm",
            passages=expected,
        )

    create_eval_collection(
        client,
        collection,
        dim=dim,
        config_hash=config_digest,
        metadata={
            "dataset": RUBQ_DATASET,
            "subset_sha256": subset_sha256,
            "embedder_revision": embedder_revision,
            "embedder_model": str(info.model_name),
            "passages": expected,
            "scope_session_id": session_id,
            "scope_tenant_id": tenant_id,
            "scope_space_id": space_id,
        },
    )
    ensure_payload_indexes(client, collection)

    ordered = sorted(passages, key=lambda row: int(_passage_id(row)))
    passage_ids = [_passage_id(row) for row in ordered]
    texts = [str(row.get("text", "")) for row in ordered]
    for row, text in zip(ordered, texts):
        if not text.strip():
            raise EvalDataError(
                f"passage {_passage_id(row)} has empty text; corpus is invalid"
            )
    token_counts = [_token_count(text) for text in texts]

    memory_guard("index/start", limit_mb=memory_limit_mb)
    dense, dense_source = _dense_vectors(
        stack,
        texts,
        passage_ids,
        token_counts,
        cache_dir=cache_dir,
        subset_sha256=subset_sha256,
        embedder_revision=embedder_revision,
        max_tokens=max_tokens,
    )
    memory_guard("index/dense", limit_mb=memory_limit_mb)

    sparse_info = stack.sparse.info()
    sparse_revision = str(sparse_info.revision or "")
    sparse_model = str(sparse_info.model_name)
    sparse_max_tokens = int(
        sparse_info.max_tokens
        or getattr(stack.settings, "SPARSE_MAX_TOKENS", 512)
    )
    sparse_top_terms = int(
        getattr(stack.settings, "SPARSE_TOP_TERMS", 256)
    )
    sparse_cache = _sparse_cache(
        stack,
        texts,
        passage_ids,
        cache_dir=cache_dir,
        subset_sha256=subset_sha256,
        sparse_revision=sparse_revision,
        model_name=sparse_model,
        max_tokens=sparse_max_tokens,
        top_terms=sparse_top_terms,
        memory_limit_mb=memory_limit_mb,
    )
    memory_guard("index/sparse", limit_mb=memory_limit_mb)

    indexed = 0
    for start in range(0, expected, batch_size):
        stop = min(start + batch_size, expected)
        points: list[VectorPoint] = []
        for position in range(start, stop):
            row = ordered[position]
            passage_id = passage_ids[position]
            points.append(
                VectorPoint(
                    id=_point_id(
                        passage_id=passage_id,
                        session_id=session_id,
                        tenant_id=tenant_id,
                        space_id=space_id,
                    ),
                    dense=tuple(float(value) for value in dense[position]),
                    sparse=sparse_cache.vector(position),
                    payload=_payload(
                        row,
                        sequence=position,
                        session_id=session_id,
                        tenant_id=tenant_id,
                        space_id=space_id,
                        token_count=token_counts[position],
                    ),
                )
            )
        indexed += int(stack.store.upsert(points))
        memory_guard("index/upsert", limit_mb=memory_limit_mb)
        if stop % max(batch_size * 4, 1) == 0 or stop == expected:
            print(
                f"rubq index upsert: {stop}/{expected} indexed={indexed}",
                flush=True,
            )

    actual = read_collection_actuals(
        client, collection, prefetch=RUBQ_PREFETCH
    )
    if actual.points_count != expected:
        raise ConfigurationError(
            f"eval collection {collection!r} has {actual.points_count} points "
            f"after indexing, expected {expected}"
        )
    duration = time.perf_counter() - started
    print(
        f"rubq index cold: indexed={indexed} collection={collection} "
        f"points={actual.points_count} dense={dense_source} "
        f"sparse={sparse_cache.source} duration_s={duration:.1f}",
        flush=True,
    )
    return RubqIndex(
        collection=actual,
        indexed=indexed,
        cold=True,
        cold_duration_s=round(duration, 3),
        warm_duration_s=None,
        dense_source=dense_source,
        sparse_source=sparse_cache.source,
        passages=expected,
    )


# --------------------------------------------------------------------------- #
# Retrieval и артефакты
# --------------------------------------------------------------------------- #


def _zero_timings() -> dict[str, float]:
    return {
        "embedding_ms": 0.0,
        "sparse_ms": 0.0,
        "search_ms": 0.0,
        "rerank_ms": 0.0,
        "total_ms": 0.0,
    }


def _timings(timing: Any) -> dict[str, float]:
    return {
        "embedding_ms": float(timing.embedding_ms),
        "sparse_ms": float(timing.sparse_ms),
        "search_ms": float(timing.search_ms),
        "rerank_ms": float(timing.rerank_ms),
        "total_ms": float(timing.total_ms),
    }


def _percentile(values: Sequence[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = math.ceil(percentile / 100.0 * len(ordered))
    return ordered[max(0, min(len(ordered), rank) - 1)]


def _failure_row(
    query_id: str, error: Exception, run_id: str
) -> dict[str, Any]:
    return {
        "stage": QUERY_STAGE,
        "query_id": query_id,
        "error_type": type(error).__name__,
        "message": sanitize_message(error, limit=_MESSAGE_LIMIT),
        "run_id": run_id,
    }


def _atomic_write_text(path: Path, text: str) -> None:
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


def _write_metrics_csv(path: Path, metrics: Mapping[str, Any]) -> None:
    """Long-format: ``metric,k,value,ci95_lo,ci95_hi,n``."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(("metric", "k", "value", "ci95_lo", "ci95_hi", "n"))
    n = int(metrics["queries"])
    for name, value in sorted(metrics["metrics"].items()):
        base, _, raw_k = name.partition("@")
        interval = metrics["ci95"].get(name)
        writer.writerow(
            (
                base,
                raw_k,
                float(value),
                "" if interval is None else float(interval["lo"]),
                "" if interval is None else float(interval["hi"]),
                n,
            )
        )
    _atomic_write_text(path, buffer.getvalue())


def _isolation_payload(
    counts_before: Mapping[str, int],
    counts_after: Mapping[str, int],
    collection: str,
    *,
    session_id: str,
    tenant_id: str,
    space_id: str,
) -> dict[str, Any]:
    before_other = {
        name: count for name, count in counts_before.items() if name != collection
    }
    after_other = {
        name: count for name, count in counts_after.items() if name != collection
    }
    return {
        "rag_dev_points_before": counts_before.get(RAG_DEV_COLLECTION),
        "rag_dev_points_after": counts_after.get(RAG_DEV_COLLECTION),
        "rag_dev_unchanged": counts_before.get(RAG_DEV_COLLECTION)
        == counts_after.get(RAG_DEV_COLLECTION),
        "collection_points_before": counts_before.get(collection),
        "collection_points_after": counts_after.get(collection),
        "collections_before": dict(counts_before),
        "collections_after": dict(counts_after),
        "other_collections_unchanged": before_other == after_other,
        "scope": {
            "session_id": session_id,
            "tenant_id": tenant_id,
            "space_id": space_id,
        },
    }


def run_rubq(
    subset: RubqSubset,
    *,
    stack: Any,
    client: Any,
    collection: str,
    filters: RetrievalFilters,
    index_result: RubqIndex,
    results_dir: Path,
    run_id: str | None = None,
    cleanup: bool = False,
    top_k: int = RUBQ_TOP_K,
    prefetch: int = RUBQ_PREFETCH,
    now: datetime | None = None,
    memory_limit_mb: float = MEMORY_LIMIT_MB,
) -> RubqRun:
    """200 запросов через ``SearchService`` и запись артефактов RuBQ.

    Args:
        subset: подвыборка (запросы + qrels).
        stack: контур с ``SearchService``.
        client: клиент Qdrant (снимки изоляции, ``--cleanup``).
        collection: имя коллекции прогона.
        filters: полный scope (``eval-rubq``/``eval``/``rubq``).
        index_result: итог :func:`index_rubq` (``indexed``/``cold_duration_s``).
        results_dir: корень ``eval/results``.
        run_id: готовый id; ``None`` — из текущего UTC.
        cleanup: удалить только эту коллекцию после записи ``run.json``.
        top_k/prefetch: лимиты baseline (50/50).
        now: момент старта (детерминированный ``run_id`` в тестах).
        memory_limit_mb: порог ``VmHWM`` для guard-а (E4-T2b).

    Returns:
        :class:`RubqRun` с ``run.json`` и строками ``per_query.jsonl``.

    Raises:
        EvalConfigError: некорректные аргументы.
        VectorStoreUnavailableError: Qdrant недоступен.
    """
    if not isinstance(filters, RetrievalFilters):
        raise EvalConfigError("filters must be RetrievalFilters")
    if cleanup and client is None:
        raise EvalConfigError("cleanup requires a Qdrant client")
    if top_k <= 0 or prefetch < top_k:
        raise EvalConfigError("prefetch must be >= top_k > 0")

    started = time.perf_counter()
    effective_run_id = run_id or make_run_id(
        now or datetime.now(timezone.utc), str(index_result.collection.config_hash)
    )
    out_dir = Path(results_dir) / effective_run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    counts_before = collection_counts(client)

    queries = sorted(
        subset.queries, key=lambda row: int(str(row.get("query_id")))
    )
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    hits_by_query: dict[str, tuple[tuple[str, float], ...]] = {}
    successful_totals: list[float] = []

    for number, query in enumerate(queries, start=1):
        if number % 25 == 0:
            memory_guard("run/query", limit_mb=memory_limit_mb)
        query_id = str(query.get("query_id"))
        question = str(query.get("question_text", ""))
        try:
            result = stack.search.search(
                question,
                filters,
                top_k=top_k,
                prefetch=prefetch,
                use_rerank=False,
            )
        except Exception as exc:  # REQ-16: один запрос не валит прогон
            failures.append(_failure_row(query_id, exc, effective_run_id))
            hits_by_query[query_id] = ()
            rows.append(
                {
                    "query_id": query_id,
                    "hits": [],
                    "timings": _zero_timings(),
                    "error": sanitize_message(exc, limit=_MESSAGE_LIMIT),
                }
            )
            continue

        ranked = _rank_hits(
            tuple((str(hit.chunk_id), float(hit.score)) for hit in result.hits)
        )
        scores = {str(hit.chunk_id): float(hit.score) for hit in result.hits}
        pairs = tuple((passage_id, scores[passage_id]) for passage_id in ranked)
        hits_by_query[query_id] = pairs
        timings = _timings(result.timings)
        successful_totals.append(timings["total_ms"])
        rows.append(
            {
                "query_id": query_id,
                "hits": [
                    {"passage_id": passage_id, "score": score}
                    for passage_id, score in pairs
                ],
                "timings": timings,
                "error": None,
            }
        )

    metrics = compute_rubq_metrics(
        [str(query.get("query_id")) for query in queries],
        subset.qrels,
        hits_by_query,
    )
    counts_after = collection_counts(client)
    isolation = _isolation_payload(
        counts_before,
        counts_after,
        collection,
        session_id=filters.session_id,
        tenant_id=str(filters.tenant_id),
        space_id=str(filters.space_id),
    )

    write_jsonl(out_dir / "per_query.jsonl", rows)
    write_jsonl(out_dir / "failures.jsonl", failures)
    _write_metrics_csv(out_dir / "metrics.csv", metrics)

    info = stack.embedding.info()
    sparse_info = stack.sparse.info()
    duration_s = time.perf_counter() - started
    run: dict[str, Any] = {
        "run_id": effective_run_id,
        "stage": "rubq",
        "dataset": RUBQ_DATASET,
        "started_at": (now or datetime.now(timezone.utc))
        .astimezone(timezone.utc)
        .isoformat(),
        "duration_s": round(duration_s, 3),
        "peak_rss_mb": peak_rss_mb(),
        "weights": model_weights(
            str(info.model_name), str(sparse_info.model_name)
        ),
        "rubq": {
            "subset_sha256": subset.subset_sha256,
            "collection": collection,
            "config_hash": index_result.collection.config_hash,
            "passages": index_result.passages,
            "queries": metrics["queries"],
            "usable_queries": metrics["usable_queries"],
            "indexed": index_result.indexed,
            "cold": index_result.cold,
            "cold_duration_s": index_result.cold_duration_s,
            "warm_duration_s": index_result.warm_duration_s,
            "dense_source": index_result.dense_source,
            "sparse_source": index_result.sparse_source,
            "memory_env": {
                "MALLOC_ARENA_MAX": os.environ.get("MALLOC_ARENA_MAX"),
                "PYTORCH_CUDA_ALLOC_CONF": os.environ.get(
                    "PYTORCH_CUDA_ALLOC_CONF"
                ),
            },
            "metrics": metrics["metrics"],
            "ci95": metrics["ci95"],
            "n_queries_without_hit": metrics["n_queries_without_hit"],
            "n_gold_in_subset": metrics["n_gold_in_subset"],
            "timings": {
                "samples": len(successful_totals),
                "p50_ms": round(_percentile(successful_totals, 50), 3),
                "p95_ms": round(_percentile(successful_totals, 95), 3),
                "max_ms": round(max(successful_totals), 3)
                if successful_totals
                else 0.0,
            },
            "top_k": int(top_k),
            "prefetch": int(prefetch),
            "use_rerank": False,
            "queries_failed": len(failures),
            "embedding_device": str(info.device),
            "embedding_dtype": str(info.dtype),
            "embedding_dim": int(stack.embedding.dimension),
            "embedder_model": str(info.model_name),
            "embedder_revision": str(info.revision or ""),
            "sparse_model": str(sparse_info.model_name),
            "sparse_revision": str(sparse_info.revision or ""),
            "peak_rss_mb": peak_rss_mb(),
            "versions": versions(),
            "scope": {
                "session_id": filters.session_id,
                "tenant_id": filters.tenant_id,
                "space_id": filters.space_id,
            },
            "isolation": isolation,
            "note": (
                "relative baseline, subset 200/5000; "
                "не сравнивать с официальным лидербордом RuBQ"
            ),
        },
    }
    write_json(out_dir / "run.json", run)

    if cleanup:
        deleted = delete_eval_collections(client, name=collection)
        local = is_local_client(client)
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
        write_json(out_dir / "run.json", run)

    return RubqRun(
        run_id=effective_run_id,
        out_dir=out_dir,
        run=run,
        per_query=tuple(rows),
    )
