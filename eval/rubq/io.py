"""Запись артефактов подвыборки RuBQ 2.0 (research-08 §5).

Файлы пишутся атомарно через :mod:`eval.io.jsonl` в каталог
``eval/datasets/rubq2/`` (он целиком в ``.gitignore`` — тексты не попадают
в git):

* ``passages.jsonl`` — ``passage_id``/``page_id``/``text``/``n_chars``/
  ``text_sha256``, порядок по числовому ``passage_id``;
* ``queries.jsonl`` — ``query_id``/``question_text``/``n_words``/``tags``/
  ``answer_text``/``split``;
* ``qrels.jsonl`` — ``rel=1`` для ``with_answer`` и явные ``rel=0`` для
  ``all_related \\ with_answer`` (hard negatives);
* ``subset_meta.json`` — источник, лицензия, seed, счётчики, ``files_sha256``
  и канонический ``subset_sha256``.

Канонический ``subset_sha256`` считается по строкам ``rel=1`` — это
контрольное значение research-08 §4.8. Явные ``rel=0`` входят в
``files_sha256`` (байты файла), но не в канонический хеш.
"""

from __future__ import annotations

import hashlib
import statistics
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

from eval.io.jsonl import write_json, write_jsonl
from eval.rubq.subset import (
    MIN_FILLER_CHARS,
    SEED,
    TARGET_PASSAGES,
    TARGET_QUERIES,
    RubqSubsetError,
    SubsetResult,
    gold_uids,
    normalize_uid,
    related_uids,
    canonical_subset_sha256,
    normalize_query,
)

__all__ = [
    "CANONICAL_FORM",
    "DATASET_NAME",
    "build_passage_rows",
    "build_qrels_rows",
    "build_query_rows",
    "sha256_file",
    "write_subset",
]

#: Имя датасета в артефактах и отчётах (не смешивать с локальным корпусом).
DATASET_NAME: Final[str] = "RuBQ_2.0"

#: Репозиторий и способ фиксации источника (research-08 §2.1).
SOURCE_REPO: Final[str] = "https://github.com/vladislavneon/RuBQ"
SOURCE_REF: Final[str] = "main"
SOURCE_RAW_BASE: Final[str] = (
    "https://raw.githubusercontent.com/vladislavneon/RuBQ/"
    f"{SOURCE_REF}/RuBQ_2.0"
)
SOURCE_ZENODO_DOI: Final[str] = "10.5281/zenodo.4345696"
LICENSE_NAME: Final[str] = "CC BY-SA 4.0"
LICENSE_SOURCE: Final[str] = "README.md#License (LICENSE.txt в raw отсутствует)"
CITATION: Final[str] = (
    "Ivan Rybin, Vladislav Korablinov, Pavel Efimov, Pavel Braslavski. "
    "RuBQ 2.0: An Innovated Russian Question Answering Dataset. "
    "ESWC 2021, pp. 532–547."
)
LICENSE_NOTE: Final[str] = (
    "Тексты параграфов и вопросов не распространяются; публикуются только id, "
    "счётчики и агрегаты. Тексты © Wikimedia contributors, CC BY-SA 4.0."
)
CANONICAL_FORM: Final[str] = (
    "v1: sorted passage_ids \\x00 sorted query_ids \\x00 "
    "sorted 'qid\\tpid\\trel' (rel=1 rows only)"
)
TOOL: Final[str] = "eval.rubq 1.0.0"

#: Оценка токенов на параграф: замер Qwen3 tokenizer на выборке 500
#: (research-08 §2.3). Нужна только для ориентировочного ``est_tokens``.
EST_TOKENS_PER_PASSAGE: Final[float] = 151.9

PASSAGES_FILE: Final[str] = "passages.jsonl"
QUERIES_FILE: Final[str] = "queries.jsonl"
QRELS_FILE: Final[str] = "qrels.jsonl"
META_FILE: Final[str] = "subset_meta.json"


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    """SHA-256 файла потоково (байты, без чтения текста в память)."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _pool(paragraphs: Sequence[Mapping[str, Any]]) -> dict[int, Mapping[str, Any]]:
    pool: dict[int, Mapping[str, Any]] = {}
    for paragraph in paragraphs:
        uid = normalize_uid(paragraph.get("uid"))
        if uid in pool:
            raise RubqSubsetError(f"duplicate paragraph uid: {uid}")
        pool[uid] = paragraph
    return pool


def _passage_ids(result: SubsetResult) -> list[int]:
    ids = list(result.gold) + list(result.hard_negatives) + list(result.fillers)
    unique = set(ids)
    if len(unique) != len(ids):
        raise RubqSubsetError("gold/hard_negatives/fillers overlap")
    return sorted(unique)


def build_passage_rows(
    paragraphs: Sequence[Mapping[str, Any]], result: SubsetResult
) -> tuple[dict[str, Any], ...]:
    """Строки ``passages.jsonl`` в порядке числового ``passage_id``."""
    pool = _pool(paragraphs)
    rows: list[dict[str, Any]] = []
    for uid in _passage_ids(result):
        paragraph = pool.get(uid)
        if paragraph is None:
            raise RubqSubsetError(f"passage uid {uid} is missing from pool")
        text = str(paragraph.get("text", ""))
        page_id = paragraph.get("ru_wiki_pageid")
        if page_id is None:
            raise RubqSubsetError(f"passage uid {uid} has no ru_wiki_pageid")
        rows.append(
            {
                "passage_id": str(uid),
                "page_id": int(page_id),
                "text": text,
                "n_chars": len(text),
                "text_sha256": _sha256_text(text),
            }
        )
    return tuple(rows)


def build_query_rows(
    result: SubsetResult, *, split: str
) -> tuple[dict[str, Any], ...]:
    """Строки ``queries.jsonl`` в порядке числового ``query_id``."""
    ordered = sorted(
        result.questions, key=lambda question: normalize_uid(question.get("uid"))
    )
    rows: list[dict[str, Any]] = []
    for question in ordered:
        text = normalize_query(str(question.get("question_text", "")))
        tags = question.get("tags") or ()
        rows.append(
            {
                "query_id": str(normalize_uid(question.get("uid"))),
                "question_text": text,
                "n_words": len(text.split()),
                "tags": [str(tag) for tag in tags],
                "answer_text": str(question.get("answer_text", "")),
                "split": split,
            }
        )
    return tuple(rows)


def build_qrels_rows(result: SubsetResult) -> tuple[dict[str, Any], ...]:
    """Строки ``qrels.jsonl``: ``rel=1`` золотые + явные ``rel=0`` hard negatives.

    Для каждого выбранного вопроса ``H_q = all_related \\ with_answer``.
    В файл попадают только hard negatives, реально вошедшие в корпус
    (при усечении ``H`` лишние не пишутся).
    """
    hard_pool = set(result.hard_negatives)
    rows: set[tuple[str, str, int]] = set()
    for question in result.questions:
        query_id = str(normalize_uid(question.get("uid")))
        gold = {str(uid) for uid in gold_uids(question)}
        related = {str(uid) for uid in related_uids(question)}
        for passage_id in gold:
            rows.add((query_id, passage_id, 1))
        for passage_id in related - gold:
            if int(passage_id) in hard_pool:
                rows.add((query_id, passage_id, 0))
    ordered = sorted(rows, key=lambda row: (int(row[0]), int(row[1]), row[2]))
    return tuple(
        {"query_id": qid, "passage_id": pid, "rel": rel}
        for qid, pid, rel in ordered
    )


def _gold_per_query(result: SubsetResult) -> dict[str, float | int]:
    counts = [len(set(gold_uids(question))) for question in result.questions]
    return {
        "mean": round(statistics.mean(counts), 2),
        "median": round(statistics.median(counts), 2),
        "max": max(counts),
    }


def _rejected_counts(result: SubsetResult) -> dict[str, int]:
    return {str(key): int(value) for key, value in sorted(result.rejected.items())}


def write_subset(
    out_dir: Path,
    *,
    paragraphs: Sequence[Mapping[str, Any]],
    result: SubsetResult,
    raw_files_sha256: Mapping[str, str],
    seed: int = SEED,
    split: str = "dev",
    min_filler_chars: int = MIN_FILLER_CHARS,
    target_queries: int = TARGET_QUERIES,
    target_passages: int = TARGET_PASSAGES,
) -> Mapping[str, Any]:
    """Пишет четыре артефакта и возвращает ``subset_meta``.

    ``subset_sha256`` пересчитывается из записанных строк ``rel=1`` и
    сверяется с :attr:`SubsetResult.subset_sha256`; расхождение — ошибка,
    а не «почти правильный» артефакт.

    Args:
        out_dir: каталог ``eval/datasets/rubq2`` (создаётся).
        paragraphs: исходный пул параграфов.
        result: результат :func:`eval.rubq.subset.build_subset`.
        raw_files_sha256: sha256 использованных raw-файлов (имя → хеш).
        seed/split/min_filler_chars/target_*: параметры для метаданных.

    Returns:
        Записанный ``subset_meta`` (обычный dict, сериализуемый в JSON).

    Raises:
        RubqSubsetError: строки не сходятся с ``result`` или канонический хеш
            не совпал.
    """
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    passage_rows = build_passage_rows(paragraphs, result)
    query_rows = build_query_rows(result, split=split)
    qrels_rows = build_qrels_rows(result)

    positive_rows = tuple(
        (str(row["query_id"]), str(row["passage_id"]), int(row["rel"]))
        for row in qrels_rows
        if int(row["rel"]) == 1
    )
    if set(positive_rows) != set(result.qrels):
        raise RubqSubsetError(
            "positive qrels rows do not match the canonical subset result"
        )

    passage_ids = [str(row["passage_id"]) for row in passage_rows]
    query_ids = [str(row["query_id"]) for row in query_rows]
    subset_sha256 = canonical_subset_sha256(passage_ids, query_ids, positive_rows)
    if subset_sha256 != result.subset_sha256:
        raise RubqSubsetError("canonical subset_sha256 mismatch")

    write_jsonl(target_dir / PASSAGES_FILE, passage_rows)
    write_jsonl(target_dir / QUERIES_FILE, query_rows)
    write_jsonl(target_dir / QRELS_FILE, qrels_rows)

    files_sha256 = {
        PASSAGES_FILE: sha256_file(target_dir / PASSAGES_FILE),
        QUERIES_FILE: sha256_file(target_dir / QUERIES_FILE),
        QRELS_FILE: sha256_file(target_dir / QRELS_FILE),
    }

    n_passages = len(passage_rows)
    n_gold = len(result.gold)
    total_chars = sum(int(row["n_chars"]) for row in passage_rows)
    pages = len({int(row["page_id"]) for row in passage_rows})
    meta: dict[str, Any] = {
        "dataset": DATASET_NAME,
        "source": {
            "repo": SOURCE_REPO,
            "ref": SOURCE_REF,
            "pinned_by": "sha256",
            "raw_base_url": SOURCE_RAW_BASE,
            "zenodo_doi": SOURCE_ZENODO_DOI,
            "files": {
                str(name): str(digest)
                for name, digest in sorted(raw_files_sha256.items())
            },
            "license": LICENSE_NAME,
            "license_source": LICENSE_SOURCE,
            "citation": CITATION,
        },
        "seed": seed,
        "split": split,
        "targets": {"queries": target_queries, "passages": target_passages},
        "counts": {
            "queries": len(query_rows),
            "passages": n_passages,
            "gold_passages": n_gold,
            "negatives": n_passages - n_gold,
            "qrels_rows": len(qrels_rows),
            "qrels_positive_rows": len(positive_rows),
            "hard_negatives": len(result.hard_negatives),
            "fillers": len(result.fillers),
            "pages": pages,
            "chars": total_chars,
            "est_tokens": int(round(EST_TOKENS_PER_PASSAGE * n_passages)),
            "gold_per_query": _gold_per_query(result),
            "usable_pool": result.usable_pool,
        },
        "filters": {
            "rejected": _rejected_counts(result),
            "min_filler_chars": min_filler_chars,
            "hard_negatives_truncated": result.hard_negatives_truncated,
        },
        "hash": {
            "subset_sha256": subset_sha256,
            "files_sha256": files_sha256,
            "canonical_form": CANONICAL_FORM,
        },
        "qrels_note": (
            "rel=1 для with_answer; явные rel=0 для all_related \\ with_answer; "
            "отсутствие пары = 0. Канонический subset_sha256 — по строкам rel=1."
        ),
        "query_ids": sorted(query_ids),
        "license_note": LICENSE_NOTE,
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tool": TOOL,
    }
    write_json(target_dir / META_FILE, meta)
    return meta
