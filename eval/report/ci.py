"""Bootstrap CI95 локальных метрик из ``per_query.jsonl`` (REQ-13, AC-6).

Отчёт E4 обязан печатать доверительные интервалы для Recall@10, nDCG@10,
ParentRecall@10 и AnswerContainment@10. В ``run.json`` E3 хранятся только
macro-средние, поэтому CI считается заново по **тем же** per-query значениям:

* retrieval — :func:`eval.metrics.retrieval.recall_at_k` и
  :func:`~eval.metrics.retrieval.ndcg_at_k` с индексом корпуса из E2;
* parent — :func:`eval.metrics.parent.parent_recall_at_k` и
  :func:`~eval.metrics.parent.answer_containment_at_k`.

Среднее по per-query значениям совпадает с ``run.json`` (macro-среднее), а
границы CI считает детерминированный percentile bootstrap
(:mod:`eval.metrics.bootstrap`, seed=42). Модуль лёгкий: без Qdrant и ML-стека.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Final

from eval.datasets.labels import Label
from eval.metrics import GoldQuestion, Hit
from eval.metrics.bootstrap import BOOTSTRAP_N, BOOTSTRAP_SEED, bootstrap_ci
from eval.metrics.parent import (
    answer_containment_at_k,
    parent_recall_at_k,
)
from eval.metrics.retrieval import ndcg_at_k, recall_at_k

__all__ = ["CI_METRICS", "CI_K", "local_ci95"]

#: Глубина, для которой отчёт печатает CI (REQ-13).
CI_K: Final[int] = 10

#: Метрики CI95 в порядке отчёта (локальный корпус, не RuBQ).
CI_METRICS: Final[tuple[str, ...]] = (
    f"recall@{CI_K}",
    f"ndcg@{CI_K}",
    f"parent_recall@{CI_K}",
    f"answer_containment@{CI_K}",
)


def _hits_from_row(row: Mapping[str, Any]) -> tuple[Hit, ...]:
    """Хиты строки ``per_query.jsonl`` → :class:`Hit` (1-based rank).

    Повторяет границу харнесса (``eval.harness.parents``): текст документа в
    журнале не хранится, поэтому модель восстанавливается только из ID/ранга.
    """
    raw_hits = row.get("hits") or ()
    if isinstance(raw_hits, (str, bytes)) or not isinstance(raw_hits, Sequence):
        return ()
    hits: list[Hit] = []
    for raw in raw_hits:
        if not isinstance(raw, Mapping):
            continue
        hits.append(
            Hit(
                chunk_id=raw["chunk_id"],
                document_id=raw["document_id"],
                parent_id=raw.get("parent_id"),
                rank=raw["rank"],
            )
        )
    return tuple(hits)


def _gold(labels: Iterable[Label]) -> dict[str, GoldQuestion]:
    """``question_id → GoldQuestion`` по принятым эталонам (без мутации входа)."""
    return {
        label.question_id: GoldQuestion(
            question_id=label.question_id,
            document_id=label.document_id,
            parent_ids=label.parent_ids,
            answer_span=label.answer_span,
        )
        for label in labels
    }


def local_ci95(
    rows: Sequence[Mapping[str, Any]],
    labels: Iterable[Label],
    parent_index: Any,
    *,
    modes: Sequence[str] | None = None,
    k: int = CI_K,
    n: int = BOOTSTRAP_N,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[dict[str, Any], ...]:
    """Считает CI95 локальных метрик по журналу прогона.

    Args:
        rows: строки ``per_query.jsonl`` (только чтение).
        labels: принятые эталоны прогона (``judge_verdict == "accept"``).
        parent_index: :class:`eval.harness.parents.ParentIndex` — источник
            текстов родителей и индекса корпуса для ``N_rel`` в nDCG.
        modes: режимы отчёта; ``None`` — все режимы из ``rows`` в порядке
            первого появления.
        k: глубина метрик (по умолчанию 10).
        n: число bootstrap-ресемплов.
        seed: seed bootstrap (детерминизм, REQ-14).

    Returns:
        Кортеж строк ``{"mode", "metric", "value", "lo", "hi", "n", "k"}``.
        ``value`` — среднее per-query значений (совпадает с ``run.json``).
        Пустой вход даёт пустой кортеж, а не исключение.
    """
    gold = _gold(labels)
    mode_order: list[str] = []
    for row in rows:
        mode = row.get("mode")
        if isinstance(mode, str) and mode not in mode_order:
            mode_order.append(mode)
    selected = [str(mode) for mode in (modes or mode_order)]

    texts = {
        unit: parent_index.parent_text(unit.document_id, unit.parent_id)
        for question in gold.values()
        for unit in question.units
    }

    result: list[dict[str, Any]] = []
    for mode in selected:
        values: dict[str, list[float]] = {metric: [] for metric in CI_METRICS}
        for row in rows:
            if row.get("mode") != mode:
                continue
            question_id = row.get("question_id")
            if not isinstance(question_id, str) or question_id not in gold:
                continue
            question = gold[question_id]
            hits = _hits_from_row(row)
            values[f"recall@{k}"].append(recall_at_k(hits, question, k))
            values[f"ndcg@{k}"].append(
                ndcg_at_k(hits, question, k, parent_index.corpus)
            )
            values[f"parent_recall@{k}"].append(
                parent_recall_at_k(hits, question, k)
            )
            values[f"answer_containment@{k}"].append(
                answer_containment_at_k(hits, question, k, texts)
            )
        for metric in CI_METRICS:
            metric_values = values[metric]
            if not metric_values:
                continue
            mean, lo, hi = bootstrap_ci(metric_values, n=n, seed=seed)
            result.append(
                {
                    "mode": mode,
                    "metric": metric,
                    "value": mean,
                    "lo": lo,
                    "hi": hi,
                    "n": len(metric_values),
                    "k": k,
                }
            )
    return tuple(result)
