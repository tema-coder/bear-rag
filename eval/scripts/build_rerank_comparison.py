"""Сборка сводки «до/после» реранка MILCO (E7-T5) из готовых артефактов.

Читает только ``eval/results/<run_id>/`` (``rerank_cutoffs.csv`` и
``run.json``), ничего не перезапускает и не перезаписывает артефакты прогонов.
Пишет ``eval/results/rerank_milco_comparison.{csv,json}``.

Пример::

    python eval/scripts/build_rerank_comparison.py
    python eval/scripts/build_rerank_comparison.py --out eval/results
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Final

#: ``eval/scripts/build_rerank_comparison.py`` → ``eval`` → корень репозитория.
_REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from eval.config import EVAL_ROOT  # noqa: E402
from eval.report.rerank_comparison import (  # noqa: E402
    RerankSpec,
    build_rerank_comparison,
    write_rerank_comparison,
)

#: Порядок и источники зафиксированы в task-файле E7-T5.
#: Failed attempts (CUDA OOM) в сводку не входят.
CONFIGS: Final[tuple[RerankSpec, ...]] = (
    RerankSpec(
        label="Qwen + opensearch (baseline E4-T3)",
        run_id="20261104T053916Z-535e18db",
        mode="baseline",
    ),
    RerankSpec(
        label="Qwen + MILCO-300 hybrid",
        run_id="20261106T005334Z-ddb0157a",
    ),
    RerankSpec(
        label="Qwen + MILCO-650 hybrid",
        run_id="20261106T014533Z-51983a78",
    ),
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results",
        type=Path,
        default=EVAL_ROOT / "results",
        help="каталог результатов (default: eval/results)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="каталог сводки (default: --results)",
    )
    args = parser.parse_args(argv)

    payload = build_rerank_comparison(CONFIGS, args.results)
    csv_path, json_path = write_rerank_comparison(
        payload, args.out or args.results
    )
    print(
        f"rerank comparison ok: rows={len(payload['rows'])} "
        f"ks={payload['ks']} → {csv_path}, {json_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
