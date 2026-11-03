"""RuBQ 2.0: детерминированная подвыборка 200 запросов / 5 000 параграфов.

Алгоритм — research-08 §4 (перенос кода §4.3 без изменения порядка операций).
Воспроизводимость держится на трёх правилах:

* порядок задаёт ``sha256("<seed>:<role>:<uid>")`` (лексикографически по hex);
* tie-break — **числовой** ``uid`` (не строковый: ``"10" < "9"``);
* никаких ``random``/``hash()``/итераций по ``set`` и порядка строк файла.

Семантика релевантности (research-08 §3):

* ``with_answer`` — золотые параграфы, ``rel=1``;
* ``all_related \\ with_answer`` — hard negatives, ``rel=0`` (в qrels пишутся
  явно в :mod:`eval.rubq.io`; канонический хеш, как и в research-08 §4.8,
  считается по строкам ``rel=1``);
* остальное в пуле — филлеры (easy negatives).

Входные объекты не мутируются: ``build_subset`` только читает ``paragraphs``
и ``questions`` и возвращает замороженный :class:`SubsetResult`
(AGENTS.md п.7).
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final

from eval.errors import EvalError

__all__ = [
    "MIN_FILLER_CHARS",
    "PART_SEPARATOR",
    "SEED",
    "TARGET_PASSAGES",
    "TARGET_QUERIES",
    "RubqSubsetError",
    "SubsetResult",
    "build_subset",
    "canonical_subset_sha256",
    "gold_uids",
    "h",
    "normalize_query",
    "normalize_uid",
    "related_uids",
]

#: Фиксированный seed подвыборки (REQ-14).
SEED: Final[int] = 42

#: Целевое число запросов в подвыборке (REQ-12).
TARGET_QUERIES: Final[int] = 200

#: Целевое число параграфов в корпусе (REQ-12).
TARGET_PASSAGES: Final[int] = 5000

#: Минимальная длина текста **филлера** (research-08 §4.5). Золотые и hard
#: negatives не фильтруются по длине.
MIN_FILLER_CHARS: Final[int] = 50

#: Разделитель частей хеша — как в ``eval/miracl/subset.py`` (research-08 §4.2).
PART_SEPARATOR: Final[str] = ":"

_CYRILLIC = re.compile(r"[А-Яа-яЁё]")
_NFC_WS = re.compile(r"\s+")


class RubqSubsetError(EvalError):
    """Доменная ошибка сборки подвыборки RuBQ 2.0.

    Поднимается вместо молчаливого уменьшения целей: недобор пригодных
    вопросов/филлеров, дубли ``uid``, невозможность набрать 5 000 параграфов
    (research-08 §4.7, REQ-12).
    """


def h(*parts: object) -> str:
    """SHA-256 от частей, соединённых ``:`` (research-08 §4.2)."""
    joined = PART_SEPARATOR.join(str(part) for part in parts)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def normalize_query(text: str) -> str:
    """NFC + схлопывание пробелов + ``strip`` (research-08 §3.3 F2/F5)."""
    return _NFC_WS.sub(" ", unicodedata.normalize("NFC", text)).strip()


def canonical_subset_sha256(
    passage_ids: Sequence[str],
    query_ids: Sequence[str],
    qrels_rows: Sequence[tuple[str, str, int]],
) -> str:
    """Канонический ``subset_sha256`` (research-08 §4.8).

    Формат совместим с ``eval/miracl/subset.py``::

        sorted(passage_ids) + "\\x00" + sorted(query_ids) + "\\x00"
        + sorted("qid\\tpid\\trel")

    ``passage_ids``/``query_ids`` сортируются как **строки**: ``"10" < "9"``.
    Для канонического хеша передаются только строки ``rel=1`` — так
    контрольное значение research-08 §4.8 остаётся воспроизводимым, даже
    если в ``qrels.jsonl`` пишутся явные ``rel=0`` (hard negatives).
    """
    canon = (
        "\n".join(sorted(str(value) for value in passage_ids))
        + "\x00"
        + "\n".join(sorted(str(value) for value in query_ids))
        + "\x00"
        + "\n".join(sorted(f"{q}\t{p}\t{int(r)}" for q, p, r in qrels_rows))
    )
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class SubsetResult:
    """Результат детерминированной сборки (иммутабельный снимок).

    ``questions`` — выбранные записи вопросов в порядке хеш-сортировки.
    ``gold``/``hard_negatives``/``fillers`` — непересекающиеся множества
    ``uid`` параграфов; их объединение — корпус подвыборки.
    ``qrels`` — только строки ``rel=1`` (канонический хеш research-08 §4.8).
    ``rejected`` — счётчики отбраковки F1–F5.
    """

    questions: tuple[Mapping[str, Any], ...]
    gold: tuple[int, ...]
    hard_negatives: tuple[int, ...]
    fillers: tuple[int, ...]
    qrels: tuple[tuple[str, str, int], ...]
    rejected: Mapping[str, int]
    subset_sha256: str
    hard_negatives_truncated: int
    usable_pool: int


def normalize_uid(value: object) -> int:
    """``uid`` вопроса/параграфа — целое (строковые цифры допускаются)."""
    if isinstance(value, bool):
        raise RubqSubsetError("uid must be an integer, not bool")
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        return int(value)
    raise RubqSubsetError(f"uid must be an integer; got {type(value).__name__}")


def gold_uids(question: Mapping[str, Any]) -> list[int]:
    """``paragraphs_uids.with_answer`` → список целых ``uid``."""
    paragraphs = question.get("paragraphs_uids")
    if not isinstance(paragraphs, Mapping):
        raise RubqSubsetError("question has no paragraphs_uids mapping")
    raw = paragraphs.get("with_answer", ())
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise RubqSubsetError("with_answer must be a list of uids")
    return [normalize_uid(value) for value in raw]


def related_uids(question: Mapping[str, Any]) -> list[int]:
    """``paragraphs_uids.all_related`` → список целых ``uid``."""
    paragraphs = question.get("paragraphs_uids")
    if not isinstance(paragraphs, Mapping):
        raise RubqSubsetError("question has no paragraphs_uids mapping")
    raw = paragraphs.get("all_related", ())
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise RubqSubsetError("all_related must be a list of uids")
    return [normalize_uid(value) for value in raw]


def build_subset(
    paragraphs: Sequence[Mapping[str, Any]],
    questions: Sequence[Mapping[str, Any]],
    *,
    seed: int = SEED,
    split: str = "dev",
    target_queries: int = TARGET_QUERIES,
    target_passages: int = TARGET_PASSAGES,
    min_filler_chars: int = MIN_FILLER_CHARS,
) -> SubsetResult:
    """Собирает детерминированную подвыборку (research-08 §4.3).

    Порядок операций строгий: фильтр вопросов → выбор ``target_queries`` →
    золотые → hard negatives → филлеры. Изменение порядка/формул меняет
    ``subset_sha256`` и запрещено до фиксации baseline.

    Args:
        paragraphs: пул параграфов (``uid``, ``ru_wiki_pageid``, ``text``).
        questions: вопросы (``uid``, ``question_text``, ``paragraphs_uids``,
            ``tags``, ``answer_text``).
        seed: seed хеш-порядка (по умолчанию 42).
        split: метка split для метаданных (``dev``).
        target_queries: сколько запросов выбрать.
        target_passages: сколько параграфов должно быть в корпусе.
        min_filler_chars: минимальная длина текста филлера.

    Returns:
        Замороженный :class:`SubsetResult`.

    Raises:
        RubqSubsetError: дубли ``uid``, недобор пригодных вопросов/филлеров,
            невозможность набрать целевое число параграфов.
    """
    if target_queries <= 0 or target_passages <= 0:
        raise RubqSubsetError("targets must be positive")
    if min_filler_chars < 0:
        raise RubqSubsetError("min_filler_chars must be non-negative")

    pool: dict[int, Mapping[str, Any]] = {}
    for paragraph in paragraphs:
        uid = normalize_uid(paragraph.get("uid"))
        if uid in pool:
            raise RubqSubsetError(f"duplicate paragraph uid: {uid}")
        pool[uid] = paragraph

    # --- F1..F5: фильтр вопросов ---------------------------------------- #
    rejected: Counter[str] = Counter()
    by_text: dict[str, Mapping[str, Any]] = {}
    for question in questions:
        gold = gold_uids(question)
        if not gold:
            rejected["no_with_answer"] += 1
            continue
        text = normalize_query(str(question.get("question_text", "")))
        if not text:
            rejected["empty_text"] += 1
            continue
        if not _CYRILLIC.search(text):
            rejected["not_ru"] += 1
            continue
        if any(uid not in pool for uid in gold):
            rejected["gold_missing"] += 1
            continue
        key = text.lower()
        if key in by_text:
            rejected["duplicate_text"] += 1
            if normalize_uid(question.get("uid")) < normalize_uid(
                by_text[key].get("uid")
            ):
                by_text[key] = question
            continue
        by_text[key] = question

    usable = list(by_text.values())
    if len(usable) < target_queries:
        raise RubqSubsetError(
            f"only {len(usable)} usable questions, need {target_queries}"
        )

    # --- выбор запросов -------------------------------------------------- #
    selected = sorted(
        usable,
        key=lambda question: (
            h(seed, "q", question.get("uid")),
            normalize_uid(question.get("uid")),
        ),
    )[:target_queries]
    qids = [normalize_uid(question.get("uid")) for question in selected]

    # --- золотые и hard negatives --------------------------------------- #
    gold: set[int] = set()
    hard: set[int] = set()
    for question in selected:
        gold |= set(gold_uids(question))
        hard |= set(related_uids(question))
    hard -= gold

    if len(gold) > target_passages:
        raise RubqSubsetError(
            f"gold passages {len(gold)} exceed target {target_passages}"
        )

    truncated = 0
    budget_hard = target_passages - len(gold)
    if len(hard) > budget_hard:
        ordered_hard = sorted(hard, key=lambda uid: (h(seed, "n", uid), uid))
        truncated = len(hard) - budget_hard
        hard = set(ordered_hard[:budget_hard])

    # --- филлеры --------------------------------------------------------- #
    need = target_passages - len(gold) - len(hard)
    candidates = [
        uid
        for uid, paragraph in pool.items()
        if uid not in gold
        and uid not in hard
        and len(str(paragraph.get("text", "")).strip()) >= min_filler_chars
    ]
    candidates.sort(key=lambda uid: (h(seed, "p", uid), uid))
    if len(candidates) < need:
        raise RubqSubsetError(
            f"not enough fillers: {len(candidates)} < {need} "
            f"(min_filler_chars={min_filler_chars})"
        )
    fillers = set(candidates[:need])

    passages = gold | hard | fillers
    if len(passages) != target_passages:
        raise RubqSubsetError(
            f"passage count {len(passages)} != {target_passages}"
        )

    qrels = tuple(
        sorted(
            (str(normalize_uid(question.get("uid"))), str(uid), 1)
            for question in selected
            for uid in set(gold_uids(question))
        )
    )
    subset_sha256 = canonical_subset_sha256(
        [str(uid) for uid in passages],
        [str(qid) for qid in qids],
        qrels,
    )
    return SubsetResult(
        questions=tuple(selected),
        gold=tuple(sorted(gold)),
        hard_negatives=tuple(sorted(hard)),
        fillers=tuple(sorted(fillers)),
        qrels=qrels,
        rejected=MappingProxyType(dict(rejected)),
        subset_sha256=subset_sha256,
        hard_negatives_truncated=truncated,
        usable_pool=len(usable),
    )
