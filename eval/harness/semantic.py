"""Semantic-абляция на 5 документах: чанкинг, индексация, метрики (REQ-20).

Модуль **вне** прод-пути: ``semantic`` не входит в :data:`eval.config.CHUNKERS`
и не может быть запущен стадиями ``chunk``/``index``/``run``. Он нужен только
для абляции критерия границы чанка на том же dense-провайдере (TECH-3, REQ-20).

Ключевые факты (``docs/research/09-semantic-chunker-eval.md``):

* адаптер ``EmbeddingProvider`` → chonkie ``BaseEmbeddings`` уже есть в
  прод-коде (:class:`~rag_parser.chunkers.chonkie_embeddings.ChonkieEmbeddingAdapter`);
  второй модели нет — используется **тот же** экземпляр провайдера;
* ``threshold`` в chonkie 1.7 — **перцентиль** локальных минимумов, не
  косинус; в ``run.json`` это фиксируется полем ``threshold_semantics``;
* ``Chunk.start_index/end_index`` — точные символьные оффсеты в Markdown,
  поэтому ``parent_id``/``breadcrumb`` восстанавливаются по ``#``-заголовкам,
  а ``token_count`` **пересчитывается** BPE (у chonkie это сумма по
  предложениям, и она не совпадает с BPE склейки);
* ``chunk_id`` — детерминированный ``canonical_chunk_id(document_id,
  "semantic", sequence)``; случайный ``chnk_<uuid4>`` chonkie игнорируется;
* артефакт — расширение контракта E2 (``chunker_version=2``), чтобы
  ``eval.store.index`` мог индексировать его без повторного чанкинга.

Стадия пишет отдельный каталог ``eval/results/<run_id>/`` с ``run.json``,
``report.md`` и подкаталогами ``index/``/``retrieval/``. Основные коллекции
E3/RuBQ не затрагиваются: коллекция абляции — ``rag_eval_<config_hash>`` для
``chunker="semantic"``. Тексты документов не логируются.
"""

from __future__ import annotations

import bisect
import hashlib
import importlib.metadata
import re
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

import numpy as np
from chonkie import BaseEmbeddings

from eval.config import EvalConfig, canonical_json, make_run_id
from eval.datasets.chunk import artifact_from_chunks, canonical_chunk_id
from eval.datasets.extract import sanitize_message
from eval.errors import EvalConfigError, EvalDataError
from eval.harness.composition import EvalStack
from eval.harness.retrieval import MODES, Query, load_corpus_index, load_queries, run_retrieval
from eval.io.jsonl import read_json, write_json
from eval.runtime import peak_rss_mb, versions
from eval.store.index import IndexRun, index_corpus
from eval.store.stack import build_eval_stack
from eval.weights import model_weights
from rag_parser.chunkers.breadcrumb import breadcrumb_for_path, enrich_text
from rag_parser.core.entities import Chunk
from rag_parser.core.ports import EmbeddingProvider, RetrievalFilters

__all__ = [
    "NOT_PROD_PATH",
    "SEMANTIC_CHUNKER",
    "SEMANTIC_CHUNKER_VERSION",
    "SEMANTIC_CHUNK_SIZE",
    "SEMANTIC_OVERLAP",
    "SEMANTIC_STAGE",
    "CachingEmbeddings",
    "SemanticChunking",
    "SemanticDocument",
    "SemanticRun",
    "chunker_params",
    "chunker_params_digest",
    "chunk_semantic_documents",
    "render_semantic_report",
    "run_semantic_ablation",
    "select_documents",
    "semantic_chunks",
]

#: Имя чанкера в артефактах/``run.json`` (не прод-конфиг, REQ-20).
SEMANTIC_CHUNKER: Final[str] = "semantic"

#: Версия сборщика semantic-чанков: новый контракт маппинга по оффсетам.
SEMANTIC_CHUNKER_VERSION: Final[int] = 2

#: Мягкий token-cap: тот же, что TECH-6 у baseline (не 2048 из chonkie).
SEMANTIC_CHUNK_SIZE: Final[int] = 200

#: У semantic-чанкера перекрытия нет.
SEMANTIC_OVERLAP: Final[int] = 0

#: Параметры ablations (research-09 §4.1): прод-дефолты chonkie/SemanticChunkerRAG.
SEMANTIC_THRESHOLD: Final[float] = 0.5
SEMANTIC_SIMILARITY_WINDOW: Final[int] = 3
SEMANTIC_MIN_SENTENCES: Final[int] = 2
SEMANTIC_MIN_CHARACTERS: Final[int] = 24
SEMANTIC_DELIM: Final[tuple[str, ...]] = (". ", "! ", "? ", "\n")
SEMANTIC_INCLUDE_DELIM: Final[str] = "prev"
SEMANTIC_SKIP_WINDOW: Final[int] = 0
SEMANTIC_FILTER_WINDOW: Final[int] = 5
SEMANTIC_FILTER_POLYORDER: Final[int] = 3
SEMANTIC_FILTER_TOLERANCE: Final[float] = 0.2

#: Стадия и маркер «не прод-путь» для отчётности (REQ-20).
SEMANTIC_STAGE: Final[str] = "semantic_ablation"
NOT_PROD_PATH: Final[str] = "REQ-20: semantic-чанкинг — абляция, не прод-конфиг"

#: Заголовок/строка таблицы — те же регулярные выражения, что в hybrid.py.
_HEADER_LINE: Final[re.Pattern[str]] = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
_TABLE_ROW: Final[re.Pattern[str]] = re.compile(r"^\s*\|")

#: Порядок записей в ``failures.jsonl`` абляции.
_CHUNK_STAGE: Final[str] = "semantic_chunk"


@dataclass(frozen=True, slots=True)
class _Header:
    """Заголовок с точным оффсетом строки и путём предков."""

    line_start: int
    line_end: int
    level: int
    title: str
    header_id: str
    ancestors: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SemanticDocument:
    """Документ, выбранный для абляции (детерминированно, seed=42)."""

    document_id: str
    format: str
    recursive_chunks: int
    tokens: int
    headers: int
    document_sha256: str
    path: str | None = None


@dataclass(frozen=True, slots=True)
class SemanticChunking:
    """Итог чанкинга набора документов (без текстов)."""

    chunks_total: int
    mean_tokens: float
    max_tokens: int
    over_cap: int
    cross_parent: int
    boundary_texts_total: int
    embedding_vectors_total: int
    duration_s: float
    warm_skipped: int
    written: int
    documents: tuple[Mapping[str, Any], ...]
    failures: tuple[Mapping[str, Any], ...]
    determinism: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class SemanticRun:
    """Итог стадии ``semantic``: путь, ``run.json`` и отчёт."""

    run_id: str
    out_dir: Path
    run: Mapping[str, Any]


# --------------------------------------------------------------------------- #
# Параметры и токенайзер
# --------------------------------------------------------------------------- #
def _distribution_version(name: str) -> str | None:
    """Версия дистрибутива или ``None`` (артефакт не должен падать)."""
    try:
        return importlib.metadata.version(name)
    except (importlib.metadata.PackageNotFoundError, ValueError):
        return None


def chunker_params() -> dict[str, Any]:
    """Параметры semantic-чанкера для ``run.json`` (новый dict).

    ``threshold`` — перцентиль локальных минимумов, поэтому рядом лежит
    ``threshold_semantics``: значение несравнимо с косинусной границей.
    """
    return {
        "library": "chonkie",
        "chonkie_version": _distribution_version("chonkie"),
        "chonkie_core_version": _distribution_version("chonkie_core"),
        "threshold": SEMANTIC_THRESHOLD,
        "threshold_semantics": "percentile_of_local_minima",
        "similarity_window": SEMANTIC_SIMILARITY_WINDOW,
        "min_sentences_per_chunk": SEMANTIC_MIN_SENTENCES,
        "min_characters_per_sentence": SEMANTIC_MIN_CHARACTERS,
        "delim": list(SEMANTIC_DELIM),
        "include_delim": SEMANTIC_INCLUDE_DELIM,
        "skip_window": SEMANTIC_SKIP_WINDOW,
        "filter_window": SEMANTIC_FILTER_WINDOW,
        "filter_polyorder": SEMANTIC_FILTER_POLYORDER,
        "filter_tolerance": SEMANTIC_FILTER_TOLERANCE,
        "mapping": "offset_v1",
    }


def chunker_params_digest(params: Mapping[str, Any]) -> str:
    """SHA-256 канонического JSON параметров (warm-skip абляции)."""
    return hashlib.sha256(canonical_json(dict(params))).hexdigest()


# --------------------------------------------------------------------------- #
# Кэш векторов
# --------------------------------------------------------------------------- #
def _vector_key(text: str) -> str:
    """Ключ кэша: sha256 текста (сам текст не сохраняется)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class CachingEmbeddings(BaseEmbeddings):
    """Детерминированный кэш векторов поверх chonkie-адаптера.

    Нужен по двум причинам: повторный прогон даёт бит-идентичные границы, а
    свип ``threshold`` не переэмбеддивает одни и те же предложения. Батчевый
    путь сохраняет батчи провайдера: недостающие тексты уходят одним
    ``embed_batch``, а не по одному (иначе 8k одиночных вызовов GPU).
    """

    def __init__(self, inner: BaseEmbeddings) -> None:
        super().__init__()
        self._inner = inner
        self._cache: dict[str, np.ndarray] = {}
        self.texts_requested = 0
        self.texts_embedded = 0

    @property
    def inner(self) -> BaseEmbeddings:
        """Обёрнутый адаптер (только для метаданных)."""
        return self._inner

    def embed(self, text: str) -> np.ndarray:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: Sequence[str]) -> list[np.ndarray]:
        inputs = list(texts)
        keys = [_vector_key(text) for text in inputs]
        missing: dict[str, str] = {}
        for key, text in zip(keys, inputs):
            if key not in self._cache:
                missing.setdefault(key, text)
        if missing:
            missing_keys = list(missing)
            vectors = self._inner.embed_batch([missing[key] for key in missing_keys])
            if len(vectors) != len(missing_keys):
                raise EvalConfigError(
                    "semantic embeddings returned "
                    f"{len(vectors)} vectors for {len(missing_keys)} texts"
                )
            for key, vector in zip(missing_keys, vectors):
                cached = np.array(vector, dtype=np.float32)
                cached.setflags(write=False)
                self._cache[key] = cached
            self.texts_embedded += len(missing_keys)
        self.texts_requested += len(inputs)
        return [self._cache[key] for key in keys]

    @property
    def dimension(self) -> int:
        return int(self._inner.dimension)

    def get_tokenizer(self) -> Any:
        return self._inner.get_tokenizer()

    def snapshot(self) -> dict[str, np.ndarray]:
        """Копия кэша для сохранения на диск (read-only массивы не мутируются)."""
        return dict(self._cache)

    def extend(self, vectors: Mapping[str, np.ndarray]) -> None:
        """Догружает кэш с диска, не перетирая уже посчитанные векторы."""
        for key, vector in vectors.items():
            if key in self._cache:
                continue
            cached = np.array(vector, dtype=np.float32)
            cached.setflags(write=False)
            self._cache[key] = cached


def vector_cache_path(
    root: Path, *, model_name: str, revision: str | None, dimension: int
) -> Path:
    """Путь кэша векторов: зависит только от модели/ревизии/размерности."""
    identity = f"{model_name}|{revision or ''}|{int(dimension)}"
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]
    return Path(root) / ".cache" / f"semantic_{digest}.npz"


def _cache_meta(
    *, model_name: str, revision: str | None, dimension: int
) -> dict[str, Any]:
    return {
        "model_name": model_name,
        "revision": revision or "",
        "dimension": int(dimension),
    }


def load_vector_cache(
    path: Path, meta: Mapping[str, Any]
) -> dict[str, np.ndarray]:
    """Читает ``.npz``-кэш, если метаданные совпадают; иначе пустой словарь."""
    meta_path = Path(path).with_suffix(".json")
    if not Path(path).is_file() or not meta_path.is_file():
        return {}
    try:
        stored = read_json(meta_path)
        if not isinstance(stored, Mapping):
            return {}
        if any(stored.get(key) != value for key, value in meta.items()):
            return {}
        with np.load(path, allow_pickle=False) as archive:
            return {str(key): archive[key] for key in archive.files}
    except Exception:  # битый кэш не валит прогон
        return {}


def save_vector_cache(
    path: Path,
    vectors: Mapping[str, np.ndarray],
    meta: Mapping[str, Any],
) -> None:
    """Атомарно сохраняет кэш векторов и его метаданные."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp.npz")
    np.savez(temporary, **{key: np.asarray(value) for key, value in vectors.items()})
    temporary.replace(target)
    write_json(target.with_suffix(".json"), dict(meta))


# --------------------------------------------------------------------------- #
# Разметка Markdown: заголовки и таблицы
# --------------------------------------------------------------------------- #
def _header_spans(text: str) -> tuple[tuple[int, ...], tuple[_Header, ...]]:
    """Заголовки документа с оффсетами строк и путём предков.

    Возвращает ``(starts, headers)``: ``starts`` — отсортированные начала
    строк для ``bisect``, ``headers`` — заголовки в порядке документа с
    ``h_1..h_n`` (та же нумерация, что у ``HybridRagChunker``).
    """
    headers: list[_Header] = []
    stack: list[_Header] = []
    position = 0
    for line in text.splitlines(keepends=True):
        match = _HEADER_LINE.match(line.strip())
        if match:
            level = len(match.group(1))
            while stack and stack[-1].level >= level:
                stack.pop()
            header = _Header(
                line_start=position,
                line_end=position + len(line),
                level=level,
                title=match.group(2).strip(),
                header_id=f"h_{len(headers) + 1}",
                ancestors=tuple(item.title for item in stack),
            )
            headers.append(header)
            stack.append(header)
        position += len(line)
    return tuple(header.line_start for header in headers), tuple(headers)


def _table_spans(text: str) -> tuple[tuple[int, int], ...]:
    """Непрерывные блоки ``>= 2`` строк, начинающихся с ``|``."""
    spans: list[tuple[int, int]] = []
    position = 0
    start: int | None = None
    rows = 0
    for line in text.splitlines(keepends=True):
        if _TABLE_ROW.match(line):
            if start is None:
                start, rows = position, 0
            rows += 1
        elif start is not None:
            if rows >= 2:
                spans.append((start, position))
            start, rows = None, 0
        position += len(line)
    if start is not None and rows >= 2:
        spans.append((start, position))
    return tuple(spans)


def _map_raw_chunks(
    raw_chunks: Sequence[Any],
    *,
    text: str,
    document_id: str,
    chunker: str,
    document_version: int,
) -> tuple[tuple[Chunk, ...], int]:
    """chonkie-чанки → архитектурные ``Chunk`` с оффсетным маппингом.

    Пустые после ``strip`` чанки отбрасываются **до** нумерации: ``sequence``
    остаётся сквозным без дырок, иначе ``canonical_chunk_id`` перестанет быть
    стабильным между фильтрациями.
    """
    from rag_parser.chunkers.base import count_tokens

    starts, headers = _header_spans(text)
    tables = _table_spans(text)
    identifier = _uuid_document(document_id)
    orders: dict[str, int] = {}
    chunks: list[Chunk] = []
    cross_parent = 0
    for raw in raw_chunks:
        body = str(raw.text).strip()
        if not body:
            continue
        start = int(raw.start_index)
        end = int(raw.end_index)
        index = bisect.bisect_right(starts, start) - 1
        header = headers[index] if index >= 0 else None
        if header is None:
            parent_id = f"doc_{document_id}"
            crumb = None
        else:
            parent_id = header.header_id
            trail = (
                header.ancestors
                if start == header.line_start
                else (*header.ancestors, header.title)
            )
            crumb = breadcrumb_for_path(list(trail))
        if any(
            item.line_start > start and item.line_start < end for item in headers
        ):
            cross_parent += 1
        in_table = any(left <= start and end <= right for left, right in tables)
        sequence = len(chunks)
        order = orders.get(parent_id, 0)
        orders[parent_id] = order + 1
        chunks.append(
            Chunk(
                id=canonical_chunk_id(document_id, chunker, sequence),
                document_id=identifier,
                document_version=document_version,
                sequence=sequence,
                text=body,
                token_count=count_tokens(body),
                text_for_embedding=enrich_text(body, crumb),
                metadata={
                    "parent_id": parent_id,
                    "chunk_order": order,
                    "block_type": "table" if in_table else "text",
                    "breadcrumb": crumb,
                    "mime_type": None,
                    "table_representation": "markdown" if in_table else None,
                    "attachments": [],
                },
            )
        )
    return tuple(chunks), cross_parent


def _uuid_document(document_id: str) -> uuid.UUID:
    """``document_id`` → ``UUID``; ошибка — :class:`EvalDataError`."""
    try:
        return uuid.UUID(str(document_id))
    except (TypeError, ValueError) as exc:
        raise EvalDataError(
            f"document_id must be a UUID string; got {document_id!r}"
        ) from exc


def _semantic_chunks(
    markdown: str,
    *,
    document_id: str,
    embeddings: BaseEmbeddings,
    chunker_version: int,
    chunk_size: int,
    overlap: int,
    threshold: float,
    similarity_window: int,
    min_sentences_per_chunk: int,
    document_version: int,
    chunker: str,
) -> tuple[tuple[Chunk, ...], int]:
    """Внутренний проход: chonkie-чанки + число пересечений заголовков."""
    if chunker_version != SEMANTIC_CHUNKER_VERSION:
        raise EvalConfigError(
            f"unsupported semantic chunker_version {chunker_version!r}; "
            f"expected {SEMANTIC_CHUNKER_VERSION}"
        )
    if not isinstance(markdown, str) or not markdown.strip():
        raise EvalDataError("semantic chunking requires non-empty Markdown")
    if not isinstance(overlap, int) or overlap != 0:
        raise EvalConfigError("semantic chunker has no overlap; overlap must be 0")
    from chonkie import SemanticChunker

    engine = SemanticChunker(
        embedding_model=embeddings,
        threshold=float(threshold),
        chunk_size=int(chunk_size),
        similarity_window=int(similarity_window),
        min_sentences_per_chunk=int(min_sentences_per_chunk),
        min_characters_per_sentence=SEMANTIC_MIN_CHARACTERS,
        delim=list(SEMANTIC_DELIM),
        include_delim=SEMANTIC_INCLUDE_DELIM,
        skip_window=SEMANTIC_SKIP_WINDOW,
        filter_window=SEMANTIC_FILTER_WINDOW,
        filter_polyorder=SEMANTIC_FILTER_POLYORDER,
        filter_tolerance=SEMANTIC_FILTER_TOLERANCE,
    )
    chunks, cross_parent = _map_raw_chunks(
        engine.chunk(markdown),
        text=markdown,
        document_id=document_id,
        chunker=chunker,
        document_version=document_version,
    )
    if not chunks:
        raise EvalDataError("semantic chunker produced no chunks")
    return chunks, cross_parent


def semantic_chunks(
    markdown: str,
    *,
    document_id: str,
    embeddings: BaseEmbeddings,
    chunker_version: int = SEMANTIC_CHUNKER_VERSION,
    chunk_size: int = SEMANTIC_CHUNK_SIZE,
    threshold: float = SEMANTIC_THRESHOLD,
    similarity_window: int = SEMANTIC_SIMILARITY_WINDOW,
    min_sentences_per_chunk: int = SEMANTIC_MIN_SENTENCES,
    document_version: int = 1,
    chunker: str = SEMANTIC_CHUNKER,
) -> tuple[Chunk, ...]:
    """Markdown → детерминированные semantic-чанки (REQ-20).

    Args:
        markdown: извлечённый Markdown документа.
        document_id: UUID-строка документа.
        embeddings: chonkie-совместимый эмбеддер (обычно
            ``CachingEmbeddings(ChonkieEmbeddingAdapter(provider))``).
        chunker_version: версия сборщика; поддерживается только ``2``.
        chunk_size: мягкий token-cap (границы задаёт семантика).
        threshold: перцентиль локальных минимумов (``0 < t < 1``).
        similarity_window: окно сравнения соседних предложений.
        min_sentences_per_chunk: минимальная дистанция разрезов.
        document_version: версия документа в чанках.
        chunker: имя конфига для ``chunk_id`` (``"semantic"``).

    Returns:
        Новый кортеж :class:`~rag_parser.core.entities.Chunk`.

    Raises:
        EvalDataError: пустой Markdown или чанкер не дал чанков.
        EvalConfigError: неподдерживаемая версия/overlap.
    """
    chunks, _ = _semantic_chunks(
        markdown,
        document_id=document_id,
        embeddings=embeddings,
        chunker_version=chunker_version,
        chunk_size=chunk_size,
        overlap=SEMANTIC_OVERLAP,
        threshold=threshold,
        similarity_window=similarity_window,
        min_sentences_per_chunk=min_sentences_per_chunk,
        document_version=document_version,
        chunker=chunker,
    )
    return chunks


# --------------------------------------------------------------------------- #
# Выбор документов
# --------------------------------------------------------------------------- #
def _seeded_key(seed: int, document_id: str) -> str:
    """Стабильный порядок выбора: sha256(seed:document_id)."""
    return hashlib.sha256(f"{int(seed)}:{document_id}".encode("utf-8")).hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _count_headers(text: str) -> int:
    return sum(1 for line in text.splitlines() if _HEADER_LINE.match(line.strip()))


def select_documents(
    datasets_dir: Path,
    manifest: Mapping[str, Any],
    labels_path: Path,
    *,
    limit: int = 5,
    seed: int = 42,
) -> tuple[SemanticDocument, ...]:
    """Детерминированный набор документов для абляции (seed=42).

    Правило (воспроизводимо и аудируемо):

    1. кандидаты — ok-документы с принятым эталоном, непустым Markdown,
       артефактом ``recursive`` и **хотя бы одним** ``#``-заголовком
       (без заголовков ``parent_id`` тривиален, а ``>= 2`` таких документа
       гарантированы правилом);
    2. одинаковые Markdown (один документ в разных форматах) схлопываются:
       остаётся копия с большим числом токенов, ничьи решает seeded-хеш;
    3. на каждый формат — представитель по тем же правилам;
    4. форматы ранжируются по числу токенов (desc) и seeded-хешу; берутся
       первые ``limit`` с уникальным форматом и уникальным Markdown.

    Args:
        datasets_dir: каталог ``eval/datasets/local``.
        manifest: ``manifest.json``.
        labels_path: ``labels.jsonl`` с эталонами.
        limit: сколько документов взять (default 5).
        seed: seed детерминированного порядка (default 42).

    Raises:
        EvalDataError: манифест неверен или кандидатов меньше ``limit``.
    """
    from eval.datasets.labels import load_labels

    if not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0:
        raise EvalConfigError(f"limit must be a positive int; got {limit!r}")
    documents = manifest.get("documents")
    if not isinstance(documents, Sequence) or isinstance(documents, (str, bytes)):
        raise EvalDataError("manifest must contain a documents list")
    accepted = {
        label.document_id
        for label in load_labels(Path(labels_path))
        if label.judge_verdict == "accept"
    }
    root = Path(datasets_dir)
    candidates: list[SemanticDocument] = []
    for record in documents:
        if not isinstance(record, Mapping):
            raise EvalDataError("manifest documents must be objects")
        document_id = str(record.get("document_id") or "")
        if not document_id or document_id not in accepted:
            continue
        markdown_path = root / "extracted" / f"{document_id}.md"
        artifact_path = root / "chunks" / f"{document_id}.recursive.json"
        if not markdown_path.is_file() or not artifact_path.is_file():
            continue
        try:
            markdown = markdown_path.read_text(encoding="utf-8")
            artifact = read_json(artifact_path)
        except (OSError, UnicodeDecodeError, EvalDataError):
            continue
        if not markdown.strip() or not isinstance(artifact, Mapping):
            continue
        records = artifact.get("chunks")
        if not isinstance(records, list) or not records:
            continue
        headers = _count_headers(markdown)
        if headers < 1:
            continue
        candidates.append(
            SemanticDocument(
                document_id=document_id,
                format=str(record.get("format") or "unknown"),
                recursive_chunks=len(records),
                tokens=sum(int(item.get("token_count") or 0) for item in records),
                headers=headers,
                document_sha256=_sha256_text(markdown),
                path=record.get("path") if isinstance(record.get("path"), str) else None,
            )
        )
    if not candidates:
        raise EvalDataError("no documents eligible for semantic ablation")

    def _better(left: SemanticDocument, right: SemanticDocument) -> tuple:
        # Максимум токенов; ничья — seeded-хеш (детерминированно).
        return (-left.tokens, _seeded_key(seed, left.document_id)) < (
            -right.tokens,
            _seeded_key(seed, right.document_id),
        )

    # 2. Одинаковый Markdown в разных форматах — один кандидат.
    by_content: dict[str, SemanticDocument] = {}
    for candidate in candidates:
        current = by_content.get(candidate.document_sha256)
        if current is None or _better(candidate, current):
            by_content[candidate.document_sha256] = candidate
    unique = list(by_content.values())

    # 3. Представитель формата.
    by_format: dict[str, SemanticDocument] = {}
    for candidate in unique:
        current = by_format.get(candidate.format)
        if current is None or _better(candidate, current):
            by_format[candidate.format] = candidate
    representatives = sorted(
        by_format.values(),
        key=lambda item: (-item.tokens, _seeded_key(seed, item.document_id)),
    )

    # 4. Финальный набор: форматы и содержимое не повторяются.
    selected: list[SemanticDocument] = []
    formats: set[str] = set()
    contents: set[str] = set()
    for candidate in representatives:
        if candidate.format in formats or candidate.document_sha256 in contents:
            continue
        selected.append(candidate)
        formats.add(candidate.format)
        contents.add(candidate.document_sha256)
        if len(selected) == limit:
            break
    if len(selected) < limit:
        raise EvalDataError(
            f"semantic ablation needs {limit} documents with distinct formats; "
            f"found {len(selected)}"
        )
    return tuple(selected)


# --------------------------------------------------------------------------- #
# Чанкинг набора
# --------------------------------------------------------------------------- #
def _artifact_matches_semantic(
    artifact: object,
    *,
    document_id: str,
    document_sha256: str,
    chunker: str,
    params_sha256: str,
) -> bool:
    """Warm-skip артефакта: документ, чанкер, версия и параметры совпали."""
    if not isinstance(artifact, Mapping):
        return False
    chunks = artifact.get("chunks")
    return (
        artifact.get("document_id") == document_id
        and artifact.get("document_sha256") == document_sha256
        and artifact.get("chunker") == chunker
        and artifact.get("chunk_size") == SEMANTIC_CHUNK_SIZE
        and artifact.get("overlap") == SEMANTIC_OVERLAP
        and artifact.get("chunker_version") == SEMANTIC_CHUNKER_VERSION
        and artifact.get("chunker_params_sha256") == params_sha256
        and isinstance(chunks, list)
        and artifact.get("chunks_total") == len(chunks)
    )


def _chunk_failure(
    document_id: str, error_type: str, message: object
) -> dict[str, Any]:
    """Запись ``failures.jsonl`` стадии чанкинга абляции."""
    return {
        "stage": _CHUNK_STAGE,
        "document_id": document_id,
        "error_type": error_type,
        "message": sanitize_message(message),
    }


def chunk_semantic_documents(
    datasets_dir: Path,
    documents: Sequence[SemanticDocument],
    embeddings: CachingEmbeddings,
    *,
    params: Mapping[str, Any],
    force: bool = False,
) -> SemanticChunking:
    """Чанкует выбранные документы и пишет ``chunks/<id>.semantic.json``.

    Артефакт — контракт E2 с ``chunker_version=2`` плюс
    ``chunker_params_sha256``/``semantic_cross_parent`` для warm-skip и
    диагностики. Ошибка одного документа не валит прогон (REQ-16).
    """
    started = time.perf_counter()
    root = Path(datasets_dir)
    chunks_dir = root / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    digest = chunker_params_digest(params)
    chunks_total = 0
    tokens_total = 0
    max_tokens = 0
    over_cap = 0
    cross_parent = 0
    warm_skipped = 0
    written = 0
    per_document: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    determinism: dict[str, Any] = {
        "repeats": 0,
        "documents_checked": 0,
        "identical": None,
        "embeddings_cache": True,
    }

    for document in documents:
        markdown_path = root / "extracted" / f"{document.document_id}.md"
        try:
            markdown = markdown_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            failures.append(
                _chunk_failure(document.document_id, type(exc).__name__, exc)
            )
            continue
        if not markdown.strip():
            failures.append(
                _chunk_failure(
                    document.document_id,
                    "empty_document",
                    "extracted Markdown is empty",
                )
            )
            continue
        document_sha256 = _sha256_text(markdown)
        artifact_path = chunks_dir / (
            f"{document.document_id}.{SEMANTIC_CHUNKER}.json"
        )
        artifact = None
        was_warm = False
        if not force and artifact_path.is_file():
            try:
                artifact = read_json(artifact_path)
            except EvalDataError:
                artifact = None
        if artifact is not None and _artifact_matches_semantic(
            artifact,
            document_id=document.document_id,
            document_sha256=document_sha256,
            chunker=SEMANTIC_CHUNKER,
            params_sha256=digest,
        ):
            records = list(artifact["chunks"])
            chunk_count = len(records)
            token_counts = [int(item.get("token_count") or 0) for item in records]
            cross = int(artifact.get("semantic_cross_parent") or 0)
            was_warm = True
            warm_skipped += 1
        else:
            try:
                chunks, cross = _semantic_chunks(
                    markdown,
                    document_id=document.document_id,
                    embeddings=embeddings,
                    chunker_version=SEMANTIC_CHUNKER_VERSION,
                    chunk_size=SEMANTIC_CHUNK_SIZE,
                    overlap=SEMANTIC_OVERLAP,
                    threshold=float(params["threshold"]),
                    similarity_window=int(params["similarity_window"]),
                    min_sentences_per_chunk=int(params["min_sentences_per_chunk"]),
                    document_version=1,
                    chunker=SEMANTIC_CHUNKER,
                )
            except Exception as exc:  # REQ-16: один документ не валит прогон
                failures.append(
                    _chunk_failure(
                        document.document_id, type(exc).__name__, exc
                    )
                )
                continue
            payload = artifact_from_chunks(
                chunks,
                document_id=document.document_id,
                document_sha256=document_sha256,
                chunker=SEMANTIC_CHUNKER,
                chunk_size=SEMANTIC_CHUNK_SIZE,
                overlap=SEMANTIC_OVERLAP,
                chunker_version=SEMANTIC_CHUNKER_VERSION,
            )
            payload = {
                **payload,
                "chunker_params_sha256": digest,
                "semantic_cross_parent": int(cross),
            }
            write_json(artifact_path, payload)
            chunk_count = int(payload["chunks_total"])
            token_counts = [int(chunk.token_count) for chunk in chunks]
            written += 1

        chunks_total += chunk_count
        tokens_total += sum(token_counts)
        max_tokens = max(max_tokens, max(token_counts, default=0))
        over_cap += sum(1 for value in token_counts if value > SEMANTIC_CHUNK_SIZE)
        cross_parent += int(cross)
        per_document.append(
            {
                "document_id": document.document_id,
                "format": document.format,
                "chunks_total": chunk_count,
                "tokens_total": sum(token_counts),
                "headers": document.headers,
                "warm_skipped": bool(was_warm),
                "document_sha256": document_sha256,
            }
        )

        if determinism["repeats"] == 0:
            # Контрольный повтор на первом документе: с кэшем он дёшев и
            # доказывает, что границы/текст не зависят от порядка вызовов.
            first, _ = _semantic_chunks(
                markdown,
                document_id=document.document_id,
                embeddings=embeddings,
                chunker_version=SEMANTIC_CHUNKER_VERSION,
                chunk_size=SEMANTIC_CHUNK_SIZE,
                overlap=SEMANTIC_OVERLAP,
                threshold=float(params["threshold"]),
                similarity_window=int(params["similarity_window"]),
                min_sentences_per_chunk=int(params["min_sentences_per_chunk"]),
                document_version=1,
                chunker=SEMANTIC_CHUNKER,
            )
            second, _ = _semantic_chunks(
                markdown,
                document_id=document.document_id,
                embeddings=embeddings,
                chunker_version=SEMANTIC_CHUNKER_VERSION,
                chunk_size=SEMANTIC_CHUNK_SIZE,
                overlap=SEMANTIC_OVERLAP,
                threshold=float(params["threshold"]),
                similarity_window=int(params["similarity_window"]),
                min_sentences_per_chunk=int(params["min_sentences_per_chunk"]),
                document_version=1,
                chunker=SEMANTIC_CHUNKER,
            )
            determinism = {
                "repeats": 2,
                "documents_checked": 1,
                "identical": [
                    (chunk.sequence, chunk.text) for chunk in first
                ]
                == [(chunk.sequence, chunk.text) for chunk in second],
                "embeddings_cache": True,
            }

    return SemanticChunking(
        chunks_total=chunks_total,
        mean_tokens=(
            round(tokens_total / chunks_total, 3) if chunks_total else 0.0
        ),
        max_tokens=max_tokens,
        over_cap=over_cap,
        cross_parent=cross_parent,
        boundary_texts_total=int(embeddings.texts_requested),
        embedding_vectors_total=int(embeddings.texts_embedded),
        duration_s=round(time.perf_counter() - started, 3),
        warm_skipped=warm_skipped,
        written=written,
        documents=tuple(per_document),
        failures=tuple(failures),
        determinism=determinism,
    )


# --------------------------------------------------------------------------- #
# run.json и отчёт
# --------------------------------------------------------------------------- #
def _selection_payload(
    documents: Sequence[SemanticDocument], *, seed: int, limit: int
) -> dict[str, Any]:
    """Метаданные выбора документов (без текстов)."""
    return {
        "seed": int(seed),
        "limit": int(limit),
        "rule": (
            "distinct formats, distinct markdown, headers>=1; "
            "largest tokens per format, ties by sha256(seed:document_id)"
        ),
        "documents": [
            {
                "document_id": document.document_id,
                "format": document.format,
                "headers": document.headers,
                "recursive_chunks": document.recursive_chunks,
                "tokens": document.tokens,
                "document_sha256": document.document_sha256,
            }
            for document in documents
        ],
    }


def build_semantic_run(
    *,
    run_id: str,
    started_at: datetime,
    duration_s: float,
    seed: int,
    limit: int,
    documents: Sequence[SemanticDocument],
    chunking: SemanticChunking,
    params: Mapping[str, Any],
    config_digest: str,
    collection: str,
    index_run: Mapping[str, Any],
    retrieval_run: Mapping[str, Any],
    settings: Any,
    failures_total: int,
) -> dict[str, Any]:
    """Собирает ``run.json`` абляции (чистая функция, тестируемая offline)."""
    params_digest = chunker_params_digest(params)
    collection_meta = index_run.get("collection")
    return {
        "run_id": run_id,
        "stage": SEMANTIC_STAGE,
        "status": "done",
        "not_prod_path": NOT_PROD_PATH,
        "started_at": started_at.astimezone(timezone.utc).isoformat(),
        "duration_s": round(float(duration_s), 3),
        "seed": int(seed),
        "selection": _selection_payload(documents, seed=seed, limit=limit),
        "documents": [document.document_id for document in documents],
        "documents_total": len(documents),
        "documents_indexed": int(index_run.get("documents_indexed") or 0),
        "documents_chunked": len(chunking.documents),
        "chunker": SEMANTIC_CHUNKER,
        "chunker_version": SEMANTIC_CHUNKER_VERSION,
        "chunk_size": SEMANTIC_CHUNK_SIZE,
        "chunk_size_role": "cap",
        "overlap": SEMANTIC_OVERLAP,
        "chunker_params": dict(params),
        "chunker_params_sha256": params_digest,
        "chunks_total": int(chunking.chunks_total),
        "chunks_mean_tokens": float(chunking.mean_tokens),
        "chunks_max_tokens": int(chunking.max_tokens),
        "chunks_over_cap": int(chunking.over_cap),
        "chunks_cross_parent": int(chunking.cross_parent),
        "boundary_texts_total": int(chunking.boundary_texts_total),
        "embedding_vectors_total": int(chunking.embedding_vectors_total),
        "chunking_duration_s": float(chunking.duration_s),
        "chunking_warm_skipped": int(chunking.warm_skipped),
        "chunking_written": int(chunking.written),
        "chunking_documents": [dict(item) for item in chunking.documents],
        "determinism": dict(chunking.determinism),
        "config_hash": config_digest,
        "collection_name": collection,
        "session_id": index_run.get("session_id"),
        "tenant_id": index_run.get("tenant_id"),
        "space_id": index_run.get("space_id"),
        "embedder_model": index_run.get("embedder_model"),
        "embedder_revision": index_run.get("embedder_revision"),
        "embedding_device": index_run.get("embedding_device"),
        "embedding_dtype": index_run.get("embedding_dtype"),
        "embedding_batch_size": int(
            getattr(settings, "EMBEDDING_BATCH_SIZE", 0) or 0
        ),
        "sparse_model": index_run.get("sparse_model"),
        "cold": bool(index_run.get("cold")),
        "cold_duration_s": index_run.get("cold_duration_s"),
        "warm_duration_s": index_run.get("warm_duration_s"),
        "indexed": int(index_run.get("indexed") or 0),
        "index_run_id": index_run.get("run_id"),
        "index_run_path": "index/run.json",
        "retrieval_run_id": retrieval_run.get("run_id"),
        "retrieval_run_path": "retrieval/run.json",
        "queries_total": int(retrieval_run.get("queries_total") or 0),
        "queries_failed": int(retrieval_run.get("queries_failed") or 0),
        "per_query_rows": int(retrieval_run.get("per_query_rows") or 0),
        "modes": list(retrieval_run.get("modes") or []),
        "metrics": retrieval_run.get("metrics") or {},
        "latency": retrieval_run.get("latency") or {},
        "failures_total": int(failures_total),
        "peak_rss_mb": peak_rss_mb(),
        "collection": dict(collection_meta) if isinstance(collection_meta, Mapping) else {},
        "qdrant_server_version": index_run.get("qdrant_server_version"),
        "versions": versions(),
    }


def _format(value: Any) -> str:
    """Число из ``run.json`` для Markdown-отчёта."""
    if value is None:
        return "н/д"
    if isinstance(value, bool):
        return "да" if value else "нет"
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def render_semantic_report(run: Mapping[str, Any]) -> str:
    """Отдельный ``report.md`` semantic-абляции (не смешивается с baseline)."""
    params = run.get("chunker_params") or {}
    lines = [
        f"# Semantic-абляция {run.get('run_id')}",
        "",
        f"**{run.get('not_prod_path')}**",
        "",
        "## Параметры",
        "",
        "| Параметр | Значение |",
        "|---|---|",
        f"| chunker | {_format(run.get('chunker'))} |",
        f"| chunker_version | {_format(run.get('chunker_version'))} |",
        f"| chunk_size (cap) | {_format(run.get('chunk_size'))} |",
        f"| overlap | {_format(run.get('overlap'))} |",
        f"| threshold (percentile) | {_format(params.get('threshold'))} |",
        f"| threshold_semantics | {_format(params.get('threshold_semantics'))} |",
        f"| similarity_window | {_format(params.get('similarity_window'))} |",
        f"| min_sentences_per_chunk | "
        f"{_format(params.get('min_sentences_per_chunk'))} |",
        f"| embedder_model | {_format(run.get('embedder_model'))} |",
        f"| embedder_revision | {_format(run.get('embedder_revision'))} |",
        f"| collection | {_format(run.get('collection_name'))} |",
        "",
        "## Корпус",
        "",
        "| Параметр | Значение |",
        "|---|---|",
        f"| Документов | {_format(run.get('documents_total'))} |",
        f"| Проиндексировано документов | "
        f"{_format(run.get('documents_indexed'))} |",
        f"| Чанков | {_format(run.get('chunks_total'))} |",
        f"| Средний размер, токенов | "
        f"{_format(run.get('chunks_mean_tokens'))} |",
        f"| Максимум, токенов | {_format(run.get('chunks_max_tokens'))} |",
        f"| Чанков сверх cap | {_format(run.get('chunks_over_cap'))} |",
        f"| Чанков пересекают заголовок | "
        f"{_format(run.get('chunks_cross_parent'))} |",
        f"| Вопросов | {_format(run.get('queries_total'))} |",
        "",
        "## Метрики retrieval",
        "",
    ]
    metrics = run.get("metrics") or {}
    retrieval = metrics.get("retrieval") if isinstance(metrics, Mapping) else None
    modes = [
        str(mode) for mode in (run.get("modes") or []) if isinstance(mode, str)
    ]
    if not modes and isinstance(retrieval, Mapping):
        modes = sorted(str(mode) for mode in retrieval)
    if not isinstance(retrieval, Mapping) or not modes:
        lines.append("метрики отсутствуют")
    else:
        lines.extend(
            [
                "| Метрика | " + " | ".join(modes) + " |",
                "|---|" + "---|" * len(modes),
            ]
        )
        for key in ("recall@10", "ndcg@10", "mrr@10"):
            values = [
                _format(
                    ((retrieval.get(mode) or {}).get("overall") or {}).get(key)
                )
                for mode in modes
            ]
            lines.append(f"| {key} | " + " | ".join(values) + " |")
    lines.extend(
        [
            "",
            "## Стоимость и воспроизводимость",
            "",
            "| Параметр | Значение |",
            "|---|---|",
            f"| cold | {_format(run.get('cold'))} |",
            f"| cold_duration_s | {_format(run.get('cold_duration_s'))} |",
            f"| chunking_duration_s | "
            f"{_format(run.get('chunking_duration_s'))} |",
            f"| boundary_texts_total | "
            f"{_format(run.get('boundary_texts_total'))} |",
            f"| embedding_vectors_total | "
            f"{_format(run.get('embedding_vectors_total'))} |",
            f"| determinism | {_format(run.get('determinism'))} |",
            f"| failures_total | {_format(run.get('failures_total'))} |",
            "",
            "Полные журналы: `index/run.json`, `retrieval/run.json`, "
            "`retrieval/per_query.jsonl`, `retrieval/metrics.csv`.",
            "",
        ]
    )
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Стадия целиком
# --------------------------------------------------------------------------- #
def _filtered_manifest(
    manifest: Mapping[str, Any], document_ids: Sequence[str]
) -> dict[str, Any]:
    """Копия манифеста только с выбранными документами (без мутации входа)."""
    wanted = set(document_ids)
    documents = manifest.get("documents")
    if not isinstance(documents, Sequence) or isinstance(documents, (str, bytes)):
        raise EvalDataError("manifest must contain a documents list")
    return {
        **manifest,
        "documents": [
            dict(record)
            for record in documents
            if isinstance(record, Mapping)
            and str(record.get("document_id")) in wanted
        ],
    }


def _filter_queries(
    queries: Sequence[Query], document_ids: Sequence[str]
) -> tuple[Query, ...]:
    """Вопросы только по документам абляции (порядок сохраняется)."""
    wanted = set(document_ids)
    return tuple(query for query in queries if query.document_id in wanted)


def run_semantic_ablation(
    config: EvalConfig,
    *,
    settings: Any,
    client: Any,
    provider: EmbeddingProvider,
    limit: int = 5,
    seed: int | None = None,
    modes: Sequence[str] = MODES,
    rebuild: bool = False,
    force_chunk: bool = False,
    run_id: str | None = None,
    now: datetime | None = None,
) -> SemanticRun:
    """Чанкинг → индексация → retrieval → ``run.json``/``report.md`` (REQ-20).

    Коллекция — ``rag_eval_<config_hash>``, где ``config_hash`` посчитан с
    ``chunker="semantic"``; с recursive/token она не пересекается. Индексация
    и retrieval пишут свои артефакты в подкаталоги ``index/``/``retrieval/``,
    а итоговый ``run.json`` абляции — в корень ``eval/results/<run_id>/``.
    """
    from rag_parser.chunkers.chonkie_embeddings import ChonkieEmbeddingAdapter

    return _run_semantic(
        config,
        settings=settings,
        client=client,
        provider=provider,
        limit=limit,
        seed=seed,
        modes=modes,
        rebuild=rebuild,
        force_chunk=force_chunk,
        run_id=run_id,
        now=now,
        adapter_factory=ChonkieEmbeddingAdapter,
    )


def _run_semantic(
    config: EvalConfig,
    *,
    settings: Any,
    client: Any,
    provider: EmbeddingProvider,
    limit: int,
    seed: int | None,
    modes: Sequence[str],
    rebuild: bool,
    force_chunk: bool,
    run_id: str | None,
    now: datetime | None,
    adapter_factory: Any,
) -> SemanticRun:
    """Реализация стадии; ``adapter_factory`` отделён для тестов."""
    if not isinstance(config, EvalConfig):
        raise EvalConfigError("config must be EvalConfig")
    started = time.perf_counter()
    moment = now or datetime.now(timezone.utc)
    effective_seed = int(config.seed if seed is None else seed)
    mode_names = tuple(str(mode) for mode in modes)
    unknown = [mode for mode in mode_names if mode not in MODES]
    if not mode_names or unknown:
        raise EvalConfigError(f"unknown semantic modes {unknown!r}")
    datasets = config.paths.datasets
    results = config.paths.results
    manifest = read_json(config.manifest_path)
    if not isinstance(manifest, Mapping):
        raise EvalDataError("manifest must be an object")
    documents = select_documents(
        datasets,
        manifest,
        config.labels_path,
        limit=limit,
        seed=effective_seed,
    )
    document_ids = [document.document_id for document in documents]
    params = chunker_params()

    base = replace(
        config,
        chunk_size=SEMANTIC_CHUNK_SIZE,
        overlap=SEMANTIC_OVERLAP,
        chunkers=(SEMANTIC_CHUNKER,),
    )
    from eval.config import config_hash

    config_digest = config_hash(base, chunker=SEMANTIC_CHUNKER)
    collection = "rag_eval_" + config_digest
    semantic_run_id = run_id or make_run_id(moment, config_digest)
    out_dir = Path(results) / semantic_run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    info = provider.info()
    adapter = adapter_factory(provider)
    embeddings = CachingEmbeddings(adapter)
    meta = _cache_meta(
        model_name=str(info.model_name),
        revision=info.revision,
        dimension=int(info.dimension or settings.EMBEDDING_DIM),
    )
    cache_path = vector_cache_path(config.paths.root, **meta)
    embeddings.extend(load_vector_cache(cache_path, meta))

    chunking = chunk_semantic_documents(
        datasets,
        documents,
        embeddings,
        params=params,
        force=force_chunk,
    )
    save_vector_cache(cache_path, embeddings.snapshot(), meta)

    stack: EvalStack = build_eval_stack(
        settings,
        client=client,
        collection=collection,
        chunker=SEMANTIC_CHUNKER,
        embedding=provider,
    )
    filtered_manifest = _filtered_manifest(manifest, document_ids)
    index_result: IndexRun = index_corpus(
        base,
        chunker=SEMANTIC_CHUNKER,
        stack=stack,
        client=client,
        collection=collection,
        config_digest=config_digest,
        manifest=filtered_manifest,
        extracted_dir=datasets / "extracted",
        chunks_dir=datasets / "chunks",
        failures_path=out_dir / "failures.jsonl",
        results_dir=out_dir,
        rebuild=rebuild,
        run_id="index",
    )

    queries = _filter_queries(load_queries(base), document_ids)
    if not queries:
        raise EvalDataError(
            "no accepted labels for the selected semantic documents"
        )
    filters = RetrievalFilters.scoped(
        str(index_result.run["session_id"]),
        str(index_result.run["tenant_id"]),
        str(index_result.run["space_id"]),
    )
    corpus_index = load_corpus_index(
        datasets / "chunks",
        SEMANTIC_CHUNKER,
        document_ids=document_ids,
    )
    retrieval_result = run_retrieval(
        base,
        chunker=SEMANTIC_CHUNKER,
        stack=stack,
        queries=queries,
        modes=mode_names,
        corpus_index=corpus_index,
        index_run=index_result.run,
        filters=filters,
        results_dir=out_dir,
        collection=collection,
        run_id="retrieval",
        now=moment,
        client=client,
    )

    failures_total = len(chunking.failures) + int(
        index_result.run.get("failures_total") or 0
    )
    run = build_semantic_run(
        run_id=semantic_run_id,
        started_at=moment,
        duration_s=time.perf_counter() - started,
        seed=effective_seed,
        limit=limit,
        documents=documents,
        chunking=chunking,
        params=params,
        config_digest=config_digest,
        collection=collection,
        index_run=index_result.run,
        retrieval_run=retrieval_result.run,
        settings=settings,
        failures_total=failures_total,
    )
    weights = index_result.run.get("weights")
    if not isinstance(weights, Mapping) or not weights:
        weights = model_weights(
            str(index_result.run.get("embedder_model") or ""),
            str(index_result.run.get("sparse_model") or ""),
        )
    run = {**run, "weights": weights}
    write_json(out_dir / "run.json", run)
    (out_dir / "report.md").write_text(
        render_semantic_report(run), encoding="utf-8"
    )
    return SemanticRun(run_id=semantic_run_id, out_dir=out_dir, run=run)
