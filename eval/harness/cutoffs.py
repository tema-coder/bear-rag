"""Срезы выдачи ``@k`` из готовых артефактов (E6-T2, REQ-8/REQ-9/REQ-10).

Владелец попросил две вещи **без повторного прогона**:

1. метрики при выдаче первых ``20`` хитов (recursive/token × hybrid/dense);
2. изменение метрик реранкера при выдаче ``10``/``5``/``3`` вместо 10.

Оба среза считаются из уже записанных артефактов:

* :func:`apply_retrieval_cutoffs` читает ``per_query.jsonl`` (хиты с рангами),
  дополняет ``run.json`` метриками ``@20`` и **дописывает** недостающие строки
  ``k=20`` в ``metrics.csv`` (существующие строки и ``per_query.jsonl``
  остаются байт-в-байт);
* :func:`apply_rerank_cutoffs` читает ``rerank.json`` (ранжирование каждого
  кандидата/повтора), пишет ``rerank_cutoffs.json`` + ``rerank_cutoffs.csv`` и
  добавляет агрегат ``rerank.by_cutoff`` в ``run.json``.

Срез ``k`` — только глубина уже полученного ранжирования: он не влияет на
``rerank_ms``/``total_ms`` (latency зависит от числа кандидатов ``c``, а не от
того, сколько хитов показать). Поэтому тайминги здесь не пересчитываются.

Модуль лёгкий: stdlib + :mod:`eval.metrics`/``eval.io``; тяжёлый ML-стек не
импортируется (TECH-4).
"""

from __future__ import annotations

import csv
import io
import os
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from eval.errors import EvalConfigError, EvalDataError
from eval.harness.parents import ParentIndex, _hits_from_record
from eval.io.jsonl import read_json, read_jsonl, write_json
from eval.metrics import (
    CorpusIndex,
    GoldQuestion,
    Hit,
    evaluate_parent,
    evaluate_retrieval,
)

__all__ = [
    "DEFAULT_RERANK_KS",
    "DEFAULT_RETRIEVAL_KS",
    "LATENCY_NOTE",
    "apply_rerank_cutoffs",
    "apply_retrieval_cutoffs",
    "parse_ks",
    "rerank_cutoff_payload",
    "retrieval_cutoff_payload",
]

#: Глубина retrieval-выдачи, добавленная запросом владельца (E6-T2).
DEFAULT_RETRIEVAL_KS: Final[tuple[int, ...]] = (20,)

#: Срезы реранкера: 10 (канон прогона) → 5 → 3.
DEFAULT_RERANK_KS: Final[tuple[int, ...]] = (10, 5, 3)

#: Пометка про latency, общая для артефактов и отчёта.
LATENCY_NOTE: Final[str] = (
    "срез k меняет только глубину выдачи; rerank_ms/total_ms не "
    "пересчитываются, потому что latency зависит от числа кандидатов c, "
    "а не от того, сколько хитов показать"
)

#: Колонки ``metrics.csv`` (long-format прогона E3).
_METRICS_CSV_HEADER: Final[tuple[str, ...]] = (
    "mode",
    "scope",
    "metric",
    "k",
    "value",
    "n",
)

#: Колонки ``rerank_cutoffs.csv``.
_RERANK_CSV_HEADER: Final[tuple[str, ...]] = (
    "candidate",
    "k",
    "repeat",
    "questions",
    "ndcg",
    "recall",
    "mrr",
    "precision",
)


def parse_ks(values: str | Sequence[int]) -> tuple[int, ...]:
    """Разбирает ``--top-k``: ``"10,5,3"`` → ``(10, 5, 3)``.

    Порядок сохраняется (первое вхождение), дубликаты убираются: повторный
    срез не должен удваивать точки.

    Raises:
        EvalConfigError: пустой список, нецелое или неположительное значение.
    """
    if isinstance(values, str):
        raw: list[Any] = [part.strip() for part in values.split(",") if part.strip()]
        try:
            items: list[int] = [int(part) for part in raw]
        except ValueError as exc:
            raise EvalConfigError(
                f"top-k must be a comma-separated list of ints; got {values!r}"
            ) from exc
    else:
        items = []
        for value in values:
            if isinstance(value, bool) or not isinstance(value, int):
                raise EvalConfigError(f"k must be int; got {value!r}")
            items.append(value)
    if not items:
        raise EvalConfigError("top-k must not be empty")
    unique: list[int] = []
    for k in items:
        if k <= 0:
            raise EvalConfigError(f"k must be positive; got {k}")
        if k not in unique:
            unique.append(k)
    return tuple(unique)


def _questions_and_hits(
    rows: Iterable[Mapping[str, Any]], *, source: str
) -> tuple[tuple[GoldQuestion, ...], dict[str, tuple[Hit, ...]]]:
    """Эталоны и хиты из журнала одного режима/точки.

    Строки ``per_query.jsonl`` и ``rerank.json`` несут ``question_id``,
    ``document_id``, ``parent_ids``, ``answer_span`` и ``hits`` — этого
    достаточно, чтобы восстановить :class:`GoldQuestion` без ``labels.jsonl``.
    """
    gold: list[GoldQuestion] = []
    hits_by_question: dict[str, tuple[Hit, ...]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise TypeError(f"{source} rows must be mappings")
        question_id = row.get("question_id")
        if not isinstance(question_id, str) or not question_id.strip():
            raise EvalDataError(f"{source} row has no question_id")
        if question_id in hits_by_question:
            raise EvalDataError(
                f"duplicate question_id {question_id!r} in {source}"
            )
        document_id = row.get("document_id")
        parent_ids = row.get("parent_ids")
        answer_span = row.get("answer_span", "")
        gold.append(
            GoldQuestion(
                question_id=question_id,
                document_id=document_id,  # type: ignore[arg-type]
                parent_ids=tuple(parent_ids or ()),  # type: ignore[arg-type]
                answer_span=str(answer_span or ""),
            )
        )
        hits_by_question[question_id] = _hits_from_record(row)
    return tuple(gold), hits_by_question


def retrieval_cutoff_payload(
    run: Mapping[str, Any],
    rows: Iterable[Mapping[str, Any]],
    parent_index: ParentIndex,
    *,
    ks: Sequence[int] = DEFAULT_RETRIEVAL_KS,
) -> dict[str, Any]:
    """Считает retrieval/parent-метрики ``@k`` по журналу прогона (чистая логика).

    Args:
        run: ``run.json`` прогона (читается, не изменяется).
        rows: строки ``per_query.jsonl`` (все режимы).
        parent_index: снимок корпуса из артефактов E2.
        ks: срезы (по умолчанию ``20``).

    Returns:
        Новый словарь ``{"ks": [...], "source": "per_query.jsonl",
        "modes": {mode: {"questions": n, "retrieval": {...}, "parent": {...}}}}``.
    """
    if not isinstance(parent_index, ParentIndex):
        raise TypeError(
            f"parent_index must be ParentIndex; got {type(parent_index).__name__}"
        )
    cutoff_ks = tuple(ks)
    for k in cutoff_ks:
        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            raise EvalConfigError(f"k must be a positive int; got {k!r}")
    snapshot = tuple(rows)
    present = {
        str(row.get("mode"))
        for row in snapshot
        if isinstance(row, Mapping) and row.get("mode") is not None
    }
    modes = [
        str(mode) for mode in (run.get("modes") or []) if str(mode) in present
    ]
    modes.extend(sorted(present - set(modes)))

    payload_modes: dict[str, Any] = {}
    for mode in modes:
        mode_rows = [row for row in snapshot if row.get("mode") == mode]
        gold, hits_by_question = _questions_and_hits(
            mode_rows, source=f"per_query.jsonl[{mode}]"
        )
        retrieval = evaluate_retrieval(
            gold,
            hits_by_question,
            parent_index.corpus,
            ks=cutoff_ks,
            ndcg_ks=cutoff_ks,
            mrr_ks=cutoff_ks,
        ).flat()
        parent = evaluate_parent(
            gold,
            hits_by_question,
            parent_index.corpus,
            {},
            ks=cutoff_ks,
        ).flat()
        payload_modes[mode] = {
            "questions": len(gold),
            "retrieval": retrieval,
            "parent": parent,
        }
    return {
        "ks": list(cutoff_ks),
        "source": "per_query.jsonl",
        "modes": payload_modes,
    }


def _split_metric(name: str) -> tuple[str, int | None]:
    """``"ndcg@20"`` → ``("ndcg", 20)``; имя без ``@`` — ``(name, None)``."""
    base, _, raw = name.partition("@")
    if not raw:
        return name, None
    try:
        return base, int(raw)
    except ValueError:  # pragma: no cover - flat() всегда даёт ``name@k``
        return name, None


def _cutoff_csv_rows(payload: Mapping[str, Any]) -> list[tuple[Any, ...]]:
    """Строки ``metrics.csv`` для новых срезов (в порядке mode/scope/metric)."""
    ks = {int(k) for k in payload.get("ks") or ()}
    rows: list[tuple[Any, ...]] = []
    modes = payload.get("modes") or {}
    if not isinstance(modes, Mapping):
        return rows
    for mode in sorted(modes):
        values = modes[mode]
        if not isinstance(values, Mapping):
            continue
        questions = int(values.get("questions") or 0)
        for scope, key in (("retrieval", "retrieval"), ("parent", "parent")):
            metrics = values.get(key) or {}
            if not isinstance(metrics, Mapping):
                continue
            scopes = "overall"
            for name in sorted(metrics):
                metric, cutoff = _split_metric(str(name))
                if cutoff is None or cutoff not in ks:
                    continue
                rows.append(
                    (mode, scopes, metric, cutoff, float(metrics[name]), questions)
                )
    return rows


def _atomic_write_text(path: Path, text: str) -> None:
    """Атомарная запись UTF-8: читатель видит старую или новую версию целиком."""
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


def _append_metrics_rows(
    path: Path, rows: Sequence[Sequence[Any]]
) -> tuple[int, list[tuple[str, str, str, str]]]:
    """Дописывает в ``metrics.csv`` только отсутствующие строки ``@k``.

    Существующая шапка и строки сохраняются как есть (idempotent): повторный
    вызов не плодит дубликаты. Возвращает число добавленных строк и их ключи.
    """
    target = Path(path)
    existing_text = (
        target.read_text(encoding="utf-8") if target.is_file() else ""
    )
    parsed = list(csv.reader(io.StringIO(existing_text)))
    parsed = [row for row in parsed if row]
    header = tuple(parsed[0]) if parsed else _METRICS_CSV_HEADER
    body = parsed[1:]
    known = {(row[0], row[1], row[2], str(row[3])) for row in body if len(row) >= 4}
    fresh: list[tuple[Any, ...]] = []
    fresh_keys: list[tuple[str, str, str, str]] = []
    for row in sorted(rows, key=lambda item: tuple(str(part) for part in item[:4])):
        key = (str(row[0]), str(row[1]), str(row[2]), str(row[3]))
        if key in known:
            continue
        known.add(key)
        fresh.append(tuple(row))
        fresh_keys.append(key)
    if not fresh:
        return 0, []
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(header)
    for row in body:
        writer.writerow(row)
    for row in fresh:
        writer.writerow(row)
    _atomic_write_text(target, buffer.getvalue())
    return len(fresh), fresh_keys


def _merge_mode_overall(
    existing: Any, mode_payload: Mapping[str, Any]
) -> dict[str, Any]:
    """Объединяет overall метрики: старые значения приоритетнее новых."""
    old = dict(existing) if isinstance(existing, Mapping) else {}
    old_overall = dict(old.get("overall") or {})
    merged_overall = {**dict(mode_payload), **old_overall}
    return {
        **old,
        "overall": merged_overall,
        "questions": old.get("questions", mode_payload.get("questions", 0)),
    }


def _updated_run(
    run: Mapping[str, Any], payload: Mapping[str, Any]
) -> dict[str, Any]:
    """Новый ``run.json`` с метриками ``@k`` (вход не мутируется)."""
    metrics = dict(run.get("metrics") or {})
    retrieval = dict(metrics.get("retrieval") or {})
    parent = dict(metrics.get("parent") or {})
    modes = payload.get("modes") or {}
    if isinstance(modes, Mapping):
        for mode, values in modes.items():
            if not isinstance(values, Mapping):
                continue
            retrieval[mode] = _merge_mode_overall(
                retrieval.get(mode), values.get("retrieval") or {}
            )
            parent[mode] = _merge_mode_overall(
                parent.get(mode), values.get("parent") or {}
            )
    return {
        **run,
        "metrics": {**metrics, "retrieval": retrieval, "parent": parent},
    }


def apply_retrieval_cutoffs(
    run_dir: Path,
    *,
    datasets_dir: Path,
    ks: Sequence[int] = DEFAULT_RETRIEVAL_KS,
) -> dict[str, Any]:
    """Дополняет прогон retrieval-метриками ``@k`` без повторного поиска.

    Читаются ``run.json``/``per_query.jsonl`` и ``chunks/*.<chunker>.json``.
    ``per_query.jsonl`` не изменяется; ``metrics.csv`` дописывается только
    отсутствующими строками ``@k``; ``run.json`` получает
    ``metrics.retrieval[mode].overall`` и ``metrics.parent[mode].overall``.

    Raises:
        EvalDataError: нет ``run.json``/``per_query.jsonl`` или нет ``chunker``.
        EvalConfigError: некорректный ``k``.
    """
    run_path = Path(run_dir)
    run = read_json(run_path / "run.json")
    if not isinstance(run, Mapping):
        raise EvalDataError("run.json must be an object")
    chunker = run.get("chunker")
    if not isinstance(chunker, str) or not chunker:
        raise EvalDataError("run.json is missing chunker")
    rows = read_jsonl(run_path / "per_query.jsonl")
    parent_index = ParentIndex.from_chunks_dir(
        Path(datasets_dir) / "chunks", chunker
    )
    payload = retrieval_cutoff_payload(run, rows, parent_index, ks=ks)
    updated = _updated_run(run, payload)
    write_json(run_path / "run.json", updated)
    added, keys = _append_metrics_rows(
        run_path / "metrics.csv", _cutoff_csv_rows(payload)
    )
    return {
        "run_id": str(run.get("run_id") or run_path.name),
        "chunker": chunker,
        "ks": payload["ks"],
        "modes": payload["modes"],
        "metrics_csv_rows_added": added,
        "metrics_csv_keys_added": keys,
        "run": updated,
    }


def _validate_rerank_records(
    rerank: Mapping[str, Any],
) -> tuple[tuple[int, ...], dict[tuple[int, int], list[Mapping[str, Any]]]]:
    """Группирует записи ``rerank.json`` по ``(candidate, repeat)``."""
    candidates_raw = rerank.get("candidates") or ()
    candidates: list[int] = []
    for value in candidates_raw:
        if isinstance(value, bool) or not isinstance(value, int):
            raise EvalDataError(f"rerank candidate must be int; got {value!r}")
        if value not in candidates:
            candidates.append(value)
    records = rerank.get("records")
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
        raise EvalDataError("rerank.json is missing records list")
    grouped: dict[tuple[int, int], list[Mapping[str, Any]]] = {}
    for record in records:
        if not isinstance(record, Mapping):
            raise EvalDataError("rerank record must be an object")
        candidate = record.get("candidate")
        repeat = record.get("repeat")
        if (
            isinstance(candidate, bool)
            or not isinstance(candidate, int)
            or isinstance(repeat, bool)
            or not isinstance(repeat, int)
        ):
            raise EvalDataError("rerank record has invalid candidate/repeat")
        grouped.setdefault((candidate, repeat), []).append(record)
    return tuple(candidates), grouped


def rerank_cutoff_payload(
    rerank: Mapping[str, Any],
    corpus_index: CorpusIndex,
    *,
    ks: Sequence[int] = DEFAULT_RERANK_KS,
) -> dict[str, Any]:
    """Считает ``nDCG@k/Recall@k/MRR@k/Precision@k`` по ``rerank.json``.

    Точка = кандидат × срез ``k`` × повтор; метрики — macro по вопросам
    (знаменатель ``min(k, len(hits))`` для precision, ``IDCG`` по
    ``min(k, N_rel)``). ``by_candidate_k`` — среднее по повторам.
    """
    cutoff_ks = tuple(ks)
    for k in cutoff_ks:
        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            raise EvalConfigError(f"k must be a positive int; got {k!r}")
    if not isinstance(corpus_index, CorpusIndex):
        raise TypeError(
            f"corpus_index must be CorpusIndex; got {type(corpus_index).__name__}"
        )
    candidates, grouped = _validate_rerank_records(rerank)
    points: list[dict[str, Any]] = []
    for candidate in candidates:
        repeats = sorted(repeat for cand, repeat in grouped if cand == candidate)
        for repeat in repeats:
            records = grouped[(candidate, repeat)]
            gold, hits_by_question = _questions_and_hits(
                records, source=f"rerank.json[c={candidate},r={repeat}]"
            )
            for k in cutoff_ks:
                metrics = evaluate_retrieval(
                    gold,
                    hits_by_question,
                    corpus_index,
                    ks=(k,),
                    ndcg_ks=(k,),
                    mrr_ks=(k,),
                ).flat()
                points.append(
                    {
                        "candidate": candidate,
                        "k": k,
                        "repeat": repeat,
                        "questions": len(gold),
                        "ndcg": float(metrics[f"ndcg@{k}"]),
                        "recall": float(metrics[f"recall@{k}"]),
                        "mrr": float(metrics[f"mrr@{k}"]),
                        "precision": float(metrics[f"precision@{k}"]),
                    }
                )

    aggregates: list[dict[str, Any]] = []
    for candidate in candidates:
        for k in cutoff_ks:
            subset = [
                point
                for point in points
                if point["candidate"] == candidate and point["k"] == k
            ]
            aggregates.append(
                {
                    "candidate": candidate,
                    "k": k,
                    "points": len(subset),
                    "repeats": len({point["repeat"] for point in subset}),
                    "questions": max(
                        (int(point["questions"]) for point in subset), default=0
                    ),
                    "ndcg": _mean([point["ndcg"] for point in subset]),
                    "recall": _mean([point["recall"] for point in subset]),
                    "mrr": _mean([point["mrr"] for point in subset]),
                    "precision": _mean(
                        [point["precision"] for point in subset]
                    ),
                }
            )
    return {
        "run_id": rerank.get("run_id"),
        "stage": "rerank_cutoffs",
        "source": "rerank.json",
        "note": LATENCY_NOTE,
        "candidates": list(candidates),
        "top_k": list(cutoff_ks),
        "questions": [str(value) for value in (rerank.get("questions") or ())],
        "points": points,
        "by_candidate_k": aggregates,
    }


def _mean(values: Sequence[float]) -> float:
    """Среднее; пустая последовательность — 0.0."""
    return sum(values) / len(values) if values else 0.0


def _write_rerank_csv(path: Path, points: Sequence[Mapping[str, Any]]) -> None:
    """Пишет ``rerank_cutoffs.csv`` (кандидат × k × повтор)."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(_RERANK_CSV_HEADER)
    for point in points:
        writer.writerow([point.get(column, "") for column in _RERANK_CSV_HEADER])
    _atomic_write_text(Path(path), buffer.getvalue())


def apply_rerank_cutoffs(
    run_dir: Path,
    *,
    datasets_dir: Path,
    ks: Sequence[int] = DEFAULT_RERANK_KS,
) -> dict[str, Any]:
    """Считает срезы реранкера из ``rerank.json`` и пишет новые артефакты.

    ``rerank.json``/``per_query.jsonl`` не изменяются. Создаются
    ``rerank_cutoffs.json`` и ``rerank_cutoffs.csv``; в ``run.json``
    добавляется агрегат ``rerank.by_cutoff`` (latency не пересчитывается).
    """
    run_path = Path(run_dir)
    run = read_json(run_path / "run.json")
    if not isinstance(run, Mapping):
        raise EvalDataError("run.json must be an object")
    rerank = read_json(run_path / "rerank.json")
    if not isinstance(rerank, Mapping):
        raise EvalDataError("rerank.json must be an object")
    chunker = rerank.get("chunker") or run.get("chunker")
    if not isinstance(chunker, str) or not chunker:
        raise EvalDataError("rerank.json is missing chunker")
    parent_index = ParentIndex.from_chunks_dir(
        Path(datasets_dir) / "chunks", chunker
    )
    payload = rerank_cutoff_payload(rerank, parent_index.corpus, ks=ks)
    payload = {**payload, "run_id": run.get("run_id") or payload.get("run_id")}
    write_json(run_path / "rerank_cutoffs.json", payload)
    _write_rerank_csv(run_path / "rerank_cutoffs.csv", payload["points"])
    section = dict(run.get("rerank") or {})
    updated = {
        **run,
        "rerank": {
            **section,
            "cutoffs": payload["top_k"],
            "by_cutoff": payload["by_candidate_k"],
            "latency_note": LATENCY_NOTE,
        },
        "rerank_cutoffs_artifact": "rerank_cutoffs.json",
    }
    write_json(run_path / "run.json", updated)
    return {
        **payload,
        "run": updated,
        "artifacts": {
            "json": str(run_path / "rerank_cutoffs.json"),
            "csv": str(run_path / "rerank_cutoffs.csv"),
        },
    }
