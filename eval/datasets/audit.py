"""Аудит эталонов владельцем: выборка 10% и согласие с judge (REQ-26).

Аудит — ручной шаг: харнесс только детерминированно выбирает вопросы и
считает согласие. Никаких LLM-вызовов и сети.

* :func:`sample_audit` — ``ceil(fraction × N)`` вопросов (минимум 1) с
  фиксированным ``seed=42``; порядок результата стабилен
  ``(document_id, question_id)``, поэтому повторный запуск даёт тот же набор;
* ``labels_audit.jsonl`` — строки
  ``{question_id, auditor, verdict, comment, audited_at, audit_version,
  sample_seed, source_sha256}``. Шаблон пишется с ``auditor="owner"``,
  пустыми ``verdict``/``comment``/``audited_at``; существующие вердикты при
  повторной генерации сохраняются;
* :func:`version_audit_rows` дописывает поля версионирования к строкам
  старого формата, не меняя вердикты;
* :func:`audit_agreement` — доля ``agree`` среди строк с вердиктом
  ``agree|disagree|fix`` (``fix`` — расхождение). Пустой набор аудита даёт
  ``0.0``; вызывающий отличает «не аудировано» через
  :func:`audited_count` и не помечает прогон ``labels_unreliable``;
* :func:`audit_summary` — сводка с проверкой полноты выборки (10% принятых,
  seed=42, без дублей) для ``labels.audit.*`` в ``run.json``.

Порог :data:`AUDIT_AGREEMENT_THRESHOLD` (0.9) — REQ-26: ниже него
:attr:`eval.datasets.validate.ValidationReport.labels_unreliable` = ``True``.
"""

from __future__ import annotations

import hashlib
import math
import random
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from eval.datasets.labels import Label
from eval.errors import EvalDataError
from eval.io.jsonl import read_jsonl, write_jsonl

__all__ = [
    "AUDIT_AGREEMENT_THRESHOLD",
    "AUDIT_AUDITOR",
    "AUDIT_FRACTION",
    "AUDIT_SAMPLE_SEED",
    "AUDIT_VERDICTS",
    "AUDIT_VERSION",
    "audit_agreement",
    "audit_source_sha256",
    "audit_summary",
    "audit_template",
    "audited_count",
    "load_audit",
    "sample_audit",
    "sample_size",
    "version_audit_rows",
    "write_audit_template",
    "write_versioned_audit",
]

#: Порог согласия REQ-26: расхождение >10% (согласие <0.9) — пересмотр промпта.
AUDIT_AGREEMENT_THRESHOLD: Final[float] = 0.9

#: Кто проводит ручной аудит (REQ-26 — владелец).
AUDIT_AUDITOR: Final[str] = "owner"

#: Допустимые вердикты аудита. ``fix`` считается расхождением.
AUDIT_VERDICTS: Final[tuple[str, ...]] = ("agree", "disagree", "fix")

#: Доля выборки аудита REQ-26 (10% принятых эталонов).
AUDIT_FRACTION: Final[float] = 0.10

#: Seed воспроизводимой выборки аудита (REQ-14/REQ-26).
AUDIT_SAMPLE_SEED: Final[int] = 42

#: Версия формата ``labels_audit.jsonl`` (REQ-26). Новые поля аддитивны.
AUDIT_VERSION: Final[str] = "1"

#: Ключи строки ``labels_audit.jsonl`` (версия 1). Версия 0 — без последних
#: трёх полей; такие строки читаются и дополняются :func:`version_audit_rows`.
AUDIT_FIELDS: Final[tuple[str, ...]] = (
    "question_id",
    "auditor",
    "verdict",
    "comment",
    "audited_at",
    "audit_version",
    "sample_seed",
    "source_sha256",
)

#: Поля версионирования, которые дописываются к строкам старого формата.
AUDIT_VERSION_FIELDS: Final[tuple[str, ...]] = (
    "audit_version",
    "sample_seed",
    "source_sha256",
)

_SHA256_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{64}$")


def sample_size(total: int, fraction: float = 0.10) -> int:
    """Размер выборки: ``ceil(fraction × total)``, минимум 1 для непустого входа.

    Args:
        total: число принятых эталонов.
        fraction: доля выборки в ``(0, 1]`` (REQ-26 — 0.10).

    Returns:
        ``0`` для ``total <= 0``, иначе ``max(1, ceil(total × fraction))``.

    Raises:
        TypeError: ``total`` не int или ``fraction`` не число.
        ValueError: ``fraction`` вне ``(0, 1]``.
    """
    if isinstance(total, bool) or not isinstance(total, int):
        raise TypeError("total must be int")
    if isinstance(fraction, bool) or not isinstance(fraction, (int, float)):
        raise TypeError("fraction must be a number")
    value = float(fraction)
    if not 0.0 < value <= 1.0:
        raise ValueError("fraction must be in (0, 1]")
    if total <= 0:
        return 0
    return max(1, math.ceil(total * value))


def sample_audit(
    labels: Iterable[Label], fraction: float = 0.10, seed: int = 42
) -> tuple[Label, ...]:
    """Детерминированная выборка для ручного аудита (REQ-26).

    Вопросы сортируются по ``(document_id, question_id)`` до сэмплирования:
    результат не зависит от порядка файла. ``random.Random(seed).sample``
    воспроизводим между процессами при том же Python.

    Args:
        labels: принятые эталоны.
        fraction: доля выборки (по умолчанию 10%).
        seed: seed генератора (REQ-26/REQ-14 — 42).

    Returns:
        Кортеж выбранных эталонов в порядке ``(document_id, question_id)``;
        пустой вход — пустой кортеж.

    Raises:
        TypeError: элемент не :class:`Label` или ``seed`` не int.
    """
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be int")
    ordered = sorted(
        labels, key=lambda label: (label.document_id, label.question_id)
    )
    for label in ordered:
        if not isinstance(label, Label):
            raise TypeError(
                "labels must contain Label; "
                f"got {type(label).__name__}"
            )
    size = sample_size(len(ordered), fraction)
    if size == 0:
        return ()
    picked = random.Random(seed).sample(ordered, size)
    return tuple(
        sorted(picked, key=lambda label: (label.document_id, label.question_id))
    )


def audit_template(
    labels: Iterable[Label],
    *,
    seed: int = AUDIT_SAMPLE_SEED,
    source_sha256: str | None = None,
) -> tuple[dict[str, Any], ...]:
    """Пустой шаблон строк аудита для выбранных вопросов (REQ-26).

    ``verdict``/``comment``/``audited_at`` пусты — их заполняет владелец.
    Поля версионирования добавляются только при явном ``source_sha256``:
    вызов без него сохраняет формат версии 0 (обратная совместимость).
    """
    if source_sha256 is not None:
        _check_sha256(source_sha256, where="source_sha256")
    rows: list[dict[str, Any]] = []
    for label in labels:
        if not isinstance(label, Label):
            raise TypeError(
                "labels must contain Label; "
                f"got {type(label).__name__}"
            )
        row: dict[str, Any] = {
            "question_id": label.question_id,
            "auditor": AUDIT_AUDITOR,
            "verdict": "",
            "comment": "",
            "audited_at": "",
        }
        if source_sha256 is not None:
            row.update(
                {
                    "audit_version": AUDIT_VERSION,
                    "sample_seed": seed,
                    "source_sha256": source_sha256,
                }
            )
        rows.append(row)
    return tuple(rows)


def audited_count(audit_rows: Iterable[Mapping[str, Any]]) -> int:
    """Сколько строк аудита заполнено (вердикт из :data:`AUDIT_VERDICTS`).

    Raises:
        TypeError: строка не mapping.
    """
    count = 0
    for row in audit_rows:
        if not isinstance(row, Mapping):
            raise TypeError(
                "audit rows must be mappings; "
                f"got {type(row).__name__}"
            )
        if row.get("verdict") in AUDIT_VERDICTS:
            count += 1
    return count


def audit_agreement(audit_rows: Iterable[Mapping[str, Any]]) -> float:
    """Доля ``agree`` среди заполненных строк аудита (REQ-26).

    Строки с пустым/неизвестным вердиктом (шаблон) игнорируются. ``fix``
    считается расхождением. Если аудированных строк нет, возвращается ``0.0``
    (значение неопределено); вызывающий проверяет :func:`audited_count`,
    прежде чем поднимать флаг ``labels_unreliable``.

    Raises:
        TypeError: строка не mapping.
    """
    rows = tuple(audit_rows)
    total = audited_count(rows)
    if total == 0:
        return 0.0
    agree = sum(1 for row in rows if row.get("verdict") == "agree")
    return agree / total


def _check_sha256(value: object, *, where: str) -> str:
    """Проверяет 64 lowercase hex; возвращает значение как ``str``."""
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        raise EvalDataError(f"{where} must be 64 lowercase hex characters")
    return value


def audit_source_sha256(path: Path) -> str:
    """sha256 файла эталонов, к которому относится аудит (REQ-26).

    Читает файл потоково: крупный ``labels.jsonl`` не загружается целиком.

    Raises:
        OSError: файла нет/нет доступа.
    """
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest()


def version_audit_rows(
    audit_rows: Iterable[Mapping[str, Any]],
    *,
    source_sha256: str,
    seed: int = AUDIT_SAMPLE_SEED,
    audit_version: str = AUDIT_VERSION,
) -> tuple[dict[str, Any], ...]:
    """Дописывает поля версионирования, не меняя вердикты (REQ-26).

    Строки старого формата дополняются ``audit_version``, ``sample_seed`` и
    ``source_sha256``. Уже заполненные поля сохраняются; их несовместимость с
    текущей выборкой/файлом эталонов — :class:`EvalDataError`.

    Args:
        audit_rows: строки ``labels_audit.jsonl`` (не мутируются).
        source_sha256: sha256 ``labels.jsonl`` (см. :func:`audit_source_sha256`).
        seed: seed выборки (по умолчанию 42).
        audit_version: версия формата.

    Returns:
        Новые dict в исходном порядке; входные строки не изменяются.

    Raises:
        TypeError: строка не mapping.
        EvalDataError: несовместимые/битые поля версионирования.
    """
    digest = _check_sha256(source_sha256, where="source_sha256")
    rows: list[dict[str, Any]] = []
    for row in audit_rows:
        if not isinstance(row, Mapping):
            raise TypeError(
                "audit rows must be mappings; "
                f"got {type(row).__name__}"
            )
        existing_version = row.get("audit_version")
        if existing_version is not None and existing_version != audit_version:
            raise EvalDataError(
                "audit_version mismatch: "
                f"expected {audit_version!r}, got {existing_version!r}"
            )
        existing_seed = row.get("sample_seed")
        if existing_seed is not None and existing_seed != seed:
            raise EvalDataError(
                "sample_seed mismatch: "
                f"expected {seed!r}, got {existing_seed!r}"
            )
        existing_digest = row.get("source_sha256")
        if existing_digest is not None:
            _check_sha256(existing_digest, where="audit source_sha256")
            if existing_digest != digest:
                raise EvalDataError(
                    "audit source_sha256 does not match labels.jsonl: "
                    f"expected {digest}, got {existing_digest}"
                )

        rows.append(
            {
                **row,
                "audit_version": audit_version,
                "sample_seed": seed,
                "source_sha256": digest,
            }
        )
    return tuple(rows)


def write_versioned_audit(
    path: Path,
    audit_rows: Iterable[Mapping[str, Any]],
    *,
    source_sha256: str,
    seed: int = AUDIT_SAMPLE_SEED,
) -> int:
    """Пишет ``labels_audit.jsonl`` с полями версионирования (REQ-26).

    Порядок строк сохраняется; вердикты не перезаписываются. Файл пишется
    только вызывающей командой (``audit-report --write-audit``).

    Returns:
        Число записанных строк.

    Raises:
        TypeError/EvalDataError: см. :func:`version_audit_rows`.
    """
    rows = version_audit_rows(
        audit_rows, source_sha256=source_sha256, seed=seed
    )
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    return write_jsonl(target, rows)


def _validate_audit_metadata(
    rows: Iterable[Mapping[str, Any]], *, seed: int
) -> None:
    """Проверяет единообразие полей версионирования, если они есть.

    Формат версии 0 (без полей) допустим: ``audit_summary`` сохраняет
    обратную совместимость. Если поле присутствует, оно должно совпадать во
    всех строках и с текущей выборкой.
    """
    versions: set[object] = set()
    seeds: set[object] = set()
    digests: set[object] = set()
    for row in rows:
        if "audit_version" in row:
            versions.add(row["audit_version"])
        if "sample_seed" in row:
            seeds.add(row["sample_seed"])
        if "source_sha256" in row:
            digests.add(row["source_sha256"])
    if versions and versions != {AUDIT_VERSION}:
        raise EvalDataError(
            "audit rows have incompatible audit_version values"
        )
    if seeds and seeds != {seed}:
        raise EvalDataError(
            f"audit rows have sample_seed other than {seed}"
        )
    for digest in digests:
        _check_sha256(digest, where="audit source_sha256")


def audit_summary(
    labels: Iterable[Label],
    audit_rows: Iterable[Mapping[str, Any]],
    *,
    seed: int = AUDIT_SAMPLE_SEED,
    fraction: float = AUDIT_FRACTION,
) -> dict[str, Any]:
    """Сводка аудита 10% принятых эталонов (REQ-26).

    Выборка пересчитывается детерминированно (:func:`sample_audit`, seed=42)
    и сверяется с ``audit_rows``: пропуск, дубль, лишняя строка или пустой
    вердикт — :class:`EvalDataError` с перечнем ``question_id``. Это защищает
    от отчёта «agreement=1.0» по пустому/частичному аудиту.

    Args:
        labels: эталоны (не мутируются); учитываются только ``accept``.
        audit_rows: строки ``labels_audit.jsonl`` (не мутируются).
        seed: seed выборки (REQ-14/REQ-26 — 42).
        fraction: доля выборки (REQ-26 — 10%).

    Returns:
        ``{sampled, agreed, disagreed, agreement, sample_seed, reliable}``;
        ``fix`` считается расхождением, ``reliable = agreement >= 0.9``.

    Raises:
        TypeError: элемент ``labels`` не :class:`Label`/строка не mapping.
        EvalDataError: выборка неполная, содержит дубли/лишние строки,
            пустые вердикты или несовместимые поля версионирования.
    """
    all_labels = tuple(labels)
    for label in all_labels:
        if not isinstance(label, Label):
            raise TypeError(
                "labels must contain Label; "
                f"got {type(label).__name__}"
            )
    accepted = tuple(
        label for label in all_labels if label.judge_verdict == "accept"
    )

    expected = sample_audit(accepted, fraction=fraction, seed=seed)
    expected_ids = [label.question_id for label in expected]
    expected_set = set(expected_ids)

    rows: list[Mapping[str, Any]] = []
    seen: dict[str, Mapping[str, Any]] = {}
    duplicates: list[str] = []
    for row in audit_rows:
        if not isinstance(row, Mapping):
            raise TypeError(
                "audit rows must be mappings; "
                f"got {type(row).__name__}"
            )
        question_id = row.get("question_id")
        if not isinstance(question_id, str) or not question_id.strip():
            raise EvalDataError("audit row is missing question_id")
        if question_id in seen:
            duplicates.append(question_id)
        seen[question_id] = row
        rows.append(row)

    if duplicates:
        raise EvalDataError(
            "audit rows contain duplicates: " + ", ".join(sorted(set(duplicates)))
        )
    missing = [question_id for question_id in expected_ids if question_id not in seen]
    if missing:
        raise EvalDataError(
            "audit sample is incomplete, missing question_id: "
            + ", ".join(missing)
        )
    extra = sorted(set(seen) - expected_set)
    if extra:
        raise EvalDataError(
            "audit rows are outside the 10% sample: " + ", ".join(extra)
        )
    unaudited = [
        question_id
        for question_id in expected_ids
        if seen[question_id].get("verdict") not in AUDIT_VERDICTS
    ]
    if unaudited:
        raise EvalDataError(
            "audit sample is incomplete, no verdict for question_id: "
            + ", ".join(unaudited)
        )

    _validate_audit_metadata(rows, seed=seed)

    sampled = len(expected_ids)
    agreed = sum(
        1
        for question_id in expected_ids
        if seen[question_id].get("verdict") == "agree"
    )
    disagreed = sampled - agreed
    agreement = agreed / sampled if sampled else 1.0
    return {
        "sampled": sampled,
        "agreed": agreed,
        "disagreed": disagreed,
        "agreement": agreement,
        "sample_seed": seed,
        "reliable": agreement >= AUDIT_AGREEMENT_THRESHOLD,
    }


def load_audit(path: Path) -> tuple[Mapping[str, Any], ...]:
    """Читает ``labels_audit.jsonl``; отсутствие файла — пустой кортеж.

    Raises:
        EvalDataError: файл не UTF-8/битый JSON (из ``read_jsonl``).
    """
    target = Path(path)
    if not target.is_file():
        return ()
    return read_jsonl(target)


def write_audit_template(
    path: Path,
    labels: Iterable[Label],
    *,
    seed: int = AUDIT_SAMPLE_SEED,
    source_sha256: str | None = None,
) -> int:
    """Пишет ``labels_audit.jsonl``: шаблон + сохранённые вердикты.

    Существующие строки переиспользуются по ``question_id``: повторный запуск
    не стирает ручной аудит. Строки, которых нет в текущей выборке,
    отбрасываются — файл всегда соответствует актуальному набору эталонов.
    При ``source_sha256`` строки дополняются полями версионирования
    (REQ-26), вердикты не меняются.

    Args:
        path: целевой JSONL.
        labels: выбранные вопросы (см. :func:`sample_audit`).
        seed: seed выборки для ``sample_seed``.
        source_sha256: sha256 ``labels.jsonl``; ``None`` — формат версии 0.

    Returns:
        Число записанных строк.

    Raises:
        TypeError: элемент не :class:`Label`.
        EvalDataError: запись не удалась или поля версионирования битые.
    """
    if source_sha256 is not None:
        _check_sha256(source_sha256, where="source_sha256")
    existing: dict[str, Mapping[str, Any]] = {}
    target = Path(path)
    if target.is_file():
        try:
            for row in read_jsonl(target):
                question_id = row.get("question_id")
                if isinstance(question_id, str) and question_id:
                    existing[question_id] = row
        except EvalDataError:
            existing = {}

    ordered = sorted(
        labels, key=lambda label: (label.document_id, label.question_id)
    )
    rows: list[Mapping[str, Any]] = []
    for label in ordered:
        if not isinstance(label, Label):
            raise TypeError(
                "labels must contain Label; "
                f"got {type(label).__name__}"
            )
        row = existing.get(label.question_id)
        if row is None:
            row = {
                "question_id": label.question_id,
                "auditor": AUDIT_AUDITOR,
                "verdict": "",
                "comment": "",
                "audited_at": "",
            }
        if source_sha256 is not None:
            rows.extend(
                version_audit_rows(
                    (row,), source_sha256=source_sha256, seed=seed
                )
            )
        else:
            rows.append(row)
    target.parent.mkdir(parents=True, exist_ok=True)
    return write_jsonl(target, rows)
