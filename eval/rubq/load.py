"""Чтение и валидация артефактов подвыборки RuBQ 2.0.

``load_subset`` проверяет ровно те инварианты, которые обещает
``subset_meta.json`` (research-08 §5.4):

* ``files_sha256`` совпадают с фактическими байтами файлов;
* ``subset_sha256`` пересчитывается из данных (строки ``rel=1``) и совпадает;
* ``counts`` сходятся с содержимым файлов;
* у каждого запроса ≥1 положительная qrels-строка;
* все ``passage_id`` из qrels есть в корпусе, все ``query_id`` — в запросах;
* ``rel`` ∈ {0, 1}, пара ``(query_id, passage_id)`` не встречается дважды.

Любое расхождение — :class:`eval.errors.EvalDataError` (не «почти верный»
артефакт). Тексты в сообщениях об ошибках не печатаются.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from eval.errors import EvalDataError
from eval.io.jsonl import read_json, read_jsonl
from eval.rubq.io import (
    META_FILE,
    PASSAGES_FILE,
    QRELS_FILE,
    QUERIES_FILE,
    sha256_file,
)
from eval.rubq.subset import canonical_subset_sha256

__all__ = ["RubqSubset", "load_subset", "verify_subset"]

#: Ожидаемые ключи ``hash.files_sha256``.
_FILES: Final[tuple[str, ...]] = (PASSAGES_FILE, QUERIES_FILE, QRELS_FILE)


@dataclass(frozen=True, slots=True)
class RubqSubset:
    """Прочитанная и провалидированная подвыборка (иммутабельный снимок)."""

    meta: Mapping[str, Any]
    passages: tuple[Mapping[str, Any], ...]
    queries: tuple[Mapping[str, Any], ...]
    qrels: tuple[Mapping[str, Any], ...]

    @property
    def subset_sha256(self) -> str:
        return str(self.meta["hash"]["subset_sha256"])


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise EvalDataError(message)


def _as_mapping(value: object, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise EvalDataError(f"{name} must be a JSON object")
    return value


def _as_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise EvalDataError(f"{name} must be an integer")
    return value


def verify_subset(directory: Path) -> Mapping[str, Any]:
    """Проверяет артефакты в ``directory`` и возвращает ``subset_meta``.

    Raises:
        EvalDataError: файла нет, JSON/JSONL битый, хеши или счётчики не
            совпадают, qrels несогласован с корпусом/запросами.
    """
    target_dir = Path(directory)
    meta = _as_mapping(read_json(target_dir / META_FILE), META_FILE)
    passages = read_jsonl(target_dir / PASSAGES_FILE)
    queries = read_jsonl(target_dir / QUERIES_FILE)
    qrels = read_jsonl(target_dir / QRELS_FILE)

    # --- files_sha256 ---------------------------------------------------- #
    hash_block = _as_mapping(meta.get("hash"), "hash")
    declared_files = _as_mapping(hash_block.get("files_sha256"), "files_sha256")
    for name in _FILES:
        declared = declared_files.get(name)
        _require(isinstance(declared, str) and bool(declared), f"{name}: no sha256 in meta")
        actual = sha256_file(target_dir / name)
        _require(
            actual == declared,
            f"{name}: sha256 mismatch (files were modified after build)",
        )

    # --- идентификаторы -------------------------------------------------- #
    passage_ids: list[str] = []
    for row in passages:
        passage_id = row.get("passage_id")
        _require(
            isinstance(passage_id, str) and passage_id.isdigit(),
            f"{PASSAGES_FILE}: passage_id must be a decimal string",
        )
        passage_ids.append(passage_id)
    _require(
        len(set(passage_ids)) == len(passage_ids),
        f"{PASSAGES_FILE}: duplicate passage_id",
    )

    query_ids: list[str] = []
    for row in queries:
        query_id = row.get("query_id")
        _require(
            isinstance(query_id, str) and query_id.isdigit(),
            f"{QUERIES_FILE}: query_id must be a decimal string",
        )
        query_ids.append(query_id)
    _require(len(set(query_ids)) == len(query_ids), f"{QUERIES_FILE}: duplicate query_id")

    passage_set = set(passage_ids)
    query_set = set(query_ids)

    # --- qrels ----------------------------------------------------------- #
    pairs: set[tuple[str, str]] = set()
    positives: list[tuple[str, str, int]] = []
    negative_passages: set[str] = set()
    positives_by_query: dict[str, int] = {}
    for row in qrels:
        query_id = row.get("query_id")
        passage_id = row.get("passage_id")
        rel = row.get("rel")
        _require(
            isinstance(query_id, str) and query_id in query_set,
            f"{QRELS_FILE}: unknown query_id",
        )
        _require(
            isinstance(passage_id, str) and passage_id in passage_set,
            f"{QRELS_FILE}: passage_id is not in the corpus",
        )
        _require(
            isinstance(rel, int) and not isinstance(rel, bool) and rel in (0, 1),
            f"{QRELS_FILE}: rel must be 0 or 1",
        )
        pair = (query_id, passage_id)
        _require(pair not in pairs, f"{QRELS_FILE}: duplicate (query_id, passage_id)")
        pairs.add(pair)
        if rel == 1:
            positives.append((query_id, passage_id, 1))
            positives_by_query[query_id] = positives_by_query.get(query_id, 0) + 1
        else:
            negative_passages.add(passage_id)

    _require(
        len(positives_by_query) == len(query_set),
        f"{QRELS_FILE}: every query needs at least one rel=1 row",
    )

    # --- canonical subset_sha256 ----------------------------------------- #
    declared_subset = hash_block.get("subset_sha256")
    _require(isinstance(declared_subset, str), "hash.subset_sha256 must be a string")
    recomputed = canonical_subset_sha256(passage_ids, query_ids, positives)
    _require(
        recomputed == declared_subset,
        "subset_sha256 mismatch: ids/qrels do not match the declared subset",
    )

    # --- counts ---------------------------------------------------------- #
    counts = _as_mapping(meta.get("counts"), "counts")
    gold_passages = {passage_id for _, passage_id, _ in positives}
    expected = {
        "queries": len(queries),
        "passages": len(passages),
        "gold_passages": len(gold_passages),
        "negatives": len(passages) - len(gold_passages),
        "qrels_rows": len(qrels),
        "hard_negatives": len(negative_passages),
        "fillers": len(passages) - len(gold_passages) - len(negative_passages),
        "pages": len({int(row["page_id"]) for row in passages}),
        "chars": sum(len(str(row.get("text", ""))) for row in passages),
    }
    for name, value in expected.items():
        _require(
            _as_int(counts.get(name), f"counts.{name}") == value,
            f"counts.{name} mismatch",
        )

    declared_query_ids = meta.get("query_ids")
    _require(
        isinstance(declared_query_ids, list)
        and sorted(str(item) for item in declared_query_ids) == sorted(query_ids),
        "query_ids in meta do not match queries.jsonl",
    )
    return meta


def load_subset(directory: Path) -> RubqSubset:
    """Читает артефакты после :func:`verify_subset` (проверки обязательны).

    Raises:
        EvalDataError: см. :func:`verify_subset`.
    """
    target_dir = Path(directory)
    meta = verify_subset(target_dir)
    return RubqSubset(
        meta=meta,
        passages=read_jsonl(target_dir / PASSAGES_FILE),
        queries=read_jsonl(target_dir / QUERIES_FILE),
        qrels=read_jsonl(target_dir / QRELS_FILE),
    )
