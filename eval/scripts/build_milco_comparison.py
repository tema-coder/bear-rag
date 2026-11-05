"""Сборка сводной матрицы E7-T3 (6 конфигураций MILCO) из артефактов.

Скрипт только читает ``eval/results/<run_id>/`` и пересчитывает метрики из
``per_query.jsonl`` (см. :mod:`eval.report.comparison`). Конфигурации 1–2 —
опубликованные артефакты E3/E5/E6 (recursive, коллекция ``535e18db``), 3–4 —
sparse-only E7-T3 (``not_prod_path``), 5–6 — hybrid E7-T3.

Пример::

    python eval/scripts/build_milco_comparison.py
    python eval/scripts/build_milco_comparison.py --out eval/results
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Final

#: ``eval/scripts/build_milco_comparison.py`` → ``eval`` → корень репозитория.
_REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from eval.config import EVAL_ROOT  # noqa: E402
from eval.harness.retrieval import load_corpus_index  # noqa: E402
from eval.report.comparison import (  # noqa: E402
    ConfigSpec,
    build_comparison,
    write_comparison,
)

#: Матрица E7-T3: порядок и источники зафиксированы в task-файле.
CONFIGS: Final[tuple[ConfigSpec, ...]] = (
    ConfigSpec(
        config="1",
        label="Qwen dense (baseline)",
        mode="dense_only",
        run_id="20261104T133045Z-535e18db",
    ),
    ConfigSpec(
        config="2",
        label="Qwen + opensearch (current)",
        mode="hybrid",
        run_id="20261104T133045Z-535e18db",
    ),
    ConfigSpec(
        config="3",
        label="MILCO-300 sparse-only",
        mode="sparse_only",
        run_id="20261105T195523Z-ddb0157a",
    ),
    ConfigSpec(
        config="4",
        label="MILCO-650 sparse-only",
        mode="sparse_only",
        run_id="20261105T195545Z-51983a78",
    ),
    ConfigSpec(
        config="5",
        label="Qwen + MILCO-300 hybrid",
        mode="hybrid",
        run_id="20261105T195615Z-ddb0157a",
    ),
    ConfigSpec(
        config="6",
        label="Qwen + MILCO-650 hybrid",
        mode="hybrid",
        run_id="20261105T195649Z-51983a78",
    ),
)


def main(argv: list[str] | None = None) -> int:
    """Собирает ``milco_comparison.csv``/``.json`` и печатает победителей."""
    parser = argparse.ArgumentParser(prog="build_milco_comparison")
    parser.add_argument(
        "--results",
        type=Path,
        default=EVAL_ROOT / "results",
        help="каталог прогонов (default: eval/results)",
    )
    parser.add_argument(
        "--datasets",
        type=Path,
        default=EVAL_ROOT / "datasets" / "local",
        help="каталог chunks/ (default: eval/datasets/local)",
    )
    parser.add_argument(
        "--chunker",
        default="recursive",
        help="конфиг чанкинга (default: recursive)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=EVAL_ROOT / "results",
        help="куда писать сводку (default: eval/results)",
    )
    args = parser.parse_args(argv)

    corpus_index = load_corpus_index(args.datasets / "chunks", args.chunker)
    payload = build_comparison(
        CONFIGS,
        results_dir=args.results,
        corpus_index=corpus_index,
        chunker=args.chunker,
    )
    csv_path, json_path = write_comparison(payload, args.out)

    for row in payload["configs"]:
        metrics = row["metrics"]
        latency = row["latency_ms"]
        print(
            f"{row['config']}. {row['label']}: "
            f"R@10={metrics.get('recall@10', 0):.3f} "
            f"R@20={metrics.get('recall@20', 0):.3f} "
            f"nDCG@10={metrics.get('ndcg@10', 0):.3f} "
            f"nDCG@20={metrics.get('ndcg@20', 0):.3f} "
            f"MRR@20={metrics.get('mrr@20', 0):.3f} "
            f"parent@10={metrics.get('parent_recall@10', 0):.3f} "
            f"p50={latency.get('total_p50_ms', 0):.1f}ms "
            f"p95={latency.get('total_p95_ms', 0):.1f}ms"
        )
    for name, winner in payload["winners"].items():
        if winner is not None:
            print(
                f"winner {name}: config={winner['config']} "
                f"nDCG@10={winner['ndcg@10']:.4f} "
                f"R@10={winner['recall@10']:.4f} "
                f"p95={winner['total_p95_ms']:.1f}ms"
            )
    print(f"comparison → {csv_path} , {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
