"""E7-T5: сводка «до/после» реранка MILCO из готовых артефактов.

Проверки offline: ``rerank_cutoffs.csv``/``run.json`` создаются в ``tmp_path``
с известными числами; сводка обязана вернуть их без пересчёта и посчитать
дельты к baseline. Интеграционная проверка на реальных артефактах выполняется
только если прогоны E7-T5 есть на диске (``eval/results`` gitignored).
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any

import pytest

from eval.errors import EvalDataError
from eval.io.jsonl import write_json
from eval.report.rerank_comparison import (
    CSV_NAME,
    JSON_NAME,
    RerankSpec,
    build_rerank_comparison,
    comparison_csv,
    comparison_json,
    write_rerank_comparison,
)

_HEADER = (
    "candidate,k,repeat,questions,ndcg,recall,mrr,precision\n"
)


def _cutoffs(
    values: dict[tuple[int, int], tuple[float, float, float, float]],
) -> str:
    buffer = io.StringIO()
    buffer.write(_HEADER)
    for (candidate, k), (ndcg, recall, mrr, precision) in sorted(values.items()):
        for repeat in (1, 2, 3):
            buffer.write(
                f"{candidate},{k},{repeat},20,{ndcg},{recall},{mrr},{precision}\n"
            )
    return buffer.getvalue()


def _run_payload(
    *,
    candidate_points: dict[int, tuple[float, float, float, float]],
    run_id: str,
    peak_rss_mb: float = 4900.0,
) -> dict[str, Any]:
    by_candidate = [
        {
            "candidate": candidate,
            "rerank_p50_ms": latency[0],
            "rerank_p95_ms": latency[1],
            "total_p50_ms": latency[2],
            "total_p95_ms": latency[3],
            "ndcg_10": 0.0,
            "recall_10": 0.0,
        }
        for candidate, latency in candidate_points.items()
    ]
    return {
        "run_id": run_id,
        "status": "ok",
        "by_candidate": by_candidate,
        "repeats_used": 3,
        "budget_guard": {"triggered": False, "repeats_used": 3},
        "peak_rss_mb": peak_rss_mb,
    }


def _write_run(
    root: Path,
    run_id: str,
    cutoffs: dict[tuple[int, int], tuple[float, float, float, float]],
    latency: dict[int, tuple[float, float, float, float]],
) -> None:
    run_dir = root / run_id
    run_dir.mkdir(parents=True)
    (run_dir / "rerank_cutoffs.csv").write_text(
        _cutoffs(cutoffs), encoding="utf-8"
    )
    write_json(
        run_dir / "run.json",
        _run_payload(candidate_points=latency, run_id=run_id),
    )


_BASE_CUTOFFS = {
    (20, 10): (0.2, 0.7, 0.31, 0.18),
    (20, 5): (0.21, 0.5, 0.27, 0.2),
    (20, 3): (0.22, 0.4, 0.24, 0.21),
    (30, 10): (0.19, 0.6, 0.28, 0.17),
    (30, 5): (0.18, 0.3, 0.23, 0.16),
    (30, 3): (0.18, 0.25, 0.22, 0.18),
}
_MILCO_CUTOFFS = {
    (20, 10): (0.19, 0.6, 0.28, 0.17),
    (20, 5): (0.18, 0.3, 0.23, 0.16),
    (20, 3): (0.23, 0.35, 0.25, 0.22),
}
_LATENCY = {
    20: (8400.0, 11700.0, 8600.0, 12200.0),
    30: (12800.0, 18000.0, 13000.0, 18500.0),
}


def _specs() -> tuple[RerankSpec, ...]:
    return (
        RerankSpec(label="baseline", run_id="run-base", mode="baseline"),
        RerankSpec(label="milco", run_id="run-milco"),
    )


def test_build_comparison_reads_artifacts_and_deltas(tmp_path: Path) -> None:
    _write_run(tmp_path, "run-base", _BASE_CUTOFFS, _LATENCY)
    _write_run(tmp_path, "run-milco", _MILCO_CUTOFFS, _LATENCY)

    payload = build_rerank_comparison(_specs(), tmp_path)

    assert payload["ks"] == [10, 5, 3]
    assert payload["candidates"] == [20]
    assert payload["baseline"] == {"label": "baseline", "run_id": "run-base"}
    rows = payload["rows"]
    assert [(row["configuration"], row["candidate"], row["k"]) for row in rows] == [
        ("baseline", 20, 10),
        ("baseline", 20, 5),
        ("baseline", 20, 3),
        ("milco", 20, 10),
        ("milco", 20, 5),
        ("milco", 20, 3),
    ]
    milco = {(row["candidate"], row["k"]): row for row in rows if row["run_id"] == "run-milco"}
    # Три значения сверяются ровно с тем, что лежит в rerank_cutoffs.csv.
    assert milco[(20, 10)]["ndcg"] == pytest.approx(0.19, abs=1e-9)
    assert milco[(20, 5)]["recall"] == pytest.approx(0.3, abs=1e-9)
    assert milco[(20, 3)]["mrr"] == pytest.approx(0.25, abs=1e-9)
    assert milco[(20, 10)]["delta_ndcg"] == pytest.approx(-0.01, abs=1e-9)
    assert milco[(20, 10)]["delta_recall"] == pytest.approx(-0.1, abs=1e-9)
    assert milco[(20, 3)]["delta_ndcg"] == pytest.approx(0.01, abs=1e-9)
    assert milco[(20, 10)]["rerank_p50_ms"] == pytest.approx(8400.0, abs=1e-9)
    assert milco[(20, 10)]["repeats_used"] == 3
    assert milco[(20, 10)]["questions"] == 20
    baseline_rows = [row for row in rows if row["run_id"] == "run-base"]
    assert all(row["delta_ndcg"] == 0.0 for row in baseline_rows)


def test_comparison_csv_and_json_are_deterministic(tmp_path: Path) -> None:
    _write_run(tmp_path, "run-base", _BASE_CUTOFFS, _LATENCY)
    _write_run(tmp_path, "run-milco", _MILCO_CUTOFFS, _LATENCY)
    payload = build_rerank_comparison(_specs(), tmp_path)

    csv_path, json_path = write_rerank_comparison(payload, tmp_path)
    assert csv_path.name == CSV_NAME
    assert json_path.name == JSON_NAME
    assert csv_path.read_text(encoding="utf-8") == comparison_csv(payload)
    assert json_path.read_text(encoding="utf-8") == comparison_json(payload)

    with csv_path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 6
    assert rows[0]["configuration"] == "baseline"
    assert rows[0]["k"] == "10"
    assert json.loads(json_path.read_text(encoding="utf-8"))["rows"] == payload["rows"]


def test_missing_cutoffs_raise(tmp_path: Path) -> None:
    _write_run(tmp_path, "run-base", _BASE_CUTOFFS, _LATENCY)
    (tmp_path / "run-milco").mkdir()
    write_json(tmp_path / "run-milco" / "run.json", _run_payload(
        candidate_points=_LATENCY, run_id="run-milco"
    ))
    with pytest.raises(EvalDataError, match="rerank cutoffs"):
        build_rerank_comparison(_specs(), tmp_path)


def test_no_common_candidates_raises(tmp_path: Path) -> None:
    _write_run(tmp_path, "run-base", _BASE_CUTOFFS, _LATENCY)
    other = {
        (50, 10): (0.2, 0.7, 0.3, 0.2),
        (50, 5): (0.2, 0.6, 0.3, 0.2),
        (50, 3): (0.2, 0.5, 0.3, 0.2),
    }
    _write_run(tmp_path, "run-milco", other, {50: (1.0, 2.0, 3.0, 4.0)})
    with pytest.raises(EvalDataError, match="no common candidates"):
        build_rerank_comparison(_specs(), tmp_path)


def test_real_e7t5_artifacts_match_csv() -> None:
    """Интеграция: 3 значения реальной сводки совпадают с ``rerank_cutoffs.csv``."""
    from eval.config import EVAL_ROOT
    from eval.scripts.build_rerank_comparison import CONFIGS

    results = EVAL_ROOT / "results"
    if not all((results / spec.run_id / "rerank_cutoffs.csv").is_file() for spec in CONFIGS):
        pytest.skip("E7-T5 artifacts are absent (eval/results is gitignored)")

    payload = build_rerank_comparison(CONFIGS, results)
    rows = {
        (row["run_id"], row["candidate"], row["k"]): row
        for row in payload["rows"]
    }
    for spec, candidate, k in (
        (CONFIGS[1], 20, 10),
        (CONFIGS[1], 50, 3),
        (CONFIGS[2], 20, 5),
    ):
        csv_path = results / spec.run_id / "rerank_cutoffs.csv"
        with csv_path.open(encoding="utf-8", newline="") as stream:
            source = [
                row
                for row in csv.DictReader(stream)
                if int(row["candidate"]) == candidate and int(row["k"]) == k
            ]
        assert source
        expected_ndcg = sum(float(row["ndcg"]) for row in source) / len(source)
        assert rows[(spec.run_id, candidate, k)]["ndcg"] == pytest.approx(
            expected_ndcg, abs=1e-6
        )
