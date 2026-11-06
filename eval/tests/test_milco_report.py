"""E7-T6: сводный MILCO-отчёт — секции и сверка чисел с артефактами.

Тесты offline: синтетическое дерево ``eval/results`` в ``tmp_path`` проверяет
загрузчик и CLI; интеграционная проверка на реальных артефактах E7-T2…T5
выполняется только если они есть на диске (``eval/results`` gitignored).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pytest

from eval.cli import main
from eval.config import EVAL_ROOT
from eval.io.jsonl import read_json, write_json
from eval.report.milco import (
    FAILED_ATTEMPTS,
    INDEX_RUN_IDS,
    MILCO_REPORT_NAME,
    REQUIRED_SECTIONS,
    RUBQ_RUN_IDS,
    WARM_RUN_IDS,
    MilcoInputs,
    load_milco_inputs,
    milco_publish_path,
    milco_report_date,
    render_milco_report,
)

_RESULTS = EVAL_ROOT / "results"


def _metrics(**overrides: float) -> dict[str, float]:
    values = {
        "recall@10": 0.72,
        "recall@20": 0.83,
        "ndcg@10": 0.197879,
        "ndcg@20": 0.214198,
        "mrr@10": 0.364532,
        "mrr@20": 0.372546,
        "precision@10": 0.156,
        "precision@20": 0.126,
        "parent_recall@10": 0.665,
        "parent_recall@20": 0.785,
    }
    values.update(overrides)
    return values


def _latency(**overrides: float) -> dict[str, float]:
    values = {
        "total_p50_ms": 135.982,
        "total_p95_ms": 145.512,
        "samples": 100.0,
    }
    values.update(overrides)
    return values


def _comparison() -> dict[str, Any]:
    return {
        "chunker": "recursive",
        "queries": 100,
        "winner_criterion": "max nDCG@10",
        "configs": [
            {
                "config": "2",
                "label": "Qwen + opensearch (current)",
                "mode": "hybrid",
                "run_id": "20260101T000000Z-aaaaaaaa",
                "collection": "rag_eval_" + "a" * 64,
                "not_prod_path": False,
                "metrics": _metrics(),
                "latency_ms": _latency(),
            },
            {
                "config": "5",
                "label": "Qwen + MILCO-300 hybrid",
                "mode": "hybrid",
                "run_id": "20260101T000001Z-bbbbbbbb",
                "collection": "rag_eval_" + "b" * 64,
                "not_prod_path": False,
                "metrics": {
                    **_metrics(),
                    "ndcg@10": 0.251745,
                    "recall@10": 0.78,
                },
                "latency_ms": _latency(total_p50_ms=195.702, total_p95_ms=211.713),
            },
        ],
        "winners": {
            "hybrid": {
                "config": "5",
                "label": "Qwen + MILCO-300 hybrid",
                "ndcg@10": 0.251745,
                "recall@10": 0.78,
            },
            "sparse_only": None,
        },
    }


def _rerank() -> dict[str, Any]:
    return {
        "baseline": {"label": "baseline", "run_id": "20260101T000002Z-cccccccc"},
        "rows": [
            {
                "configuration": "baseline",
                "run_id": "20260101T000002Z-cccccccc",
                "candidate": 20,
                "k": 10,
                "ndcg": 0.196648,
                "recall": 0.7,
                "mrr": 0.312262,
                "precision": 0.18,
                "delta_ndcg": 0.0,
                "delta_recall": 0.0,
                "rerank_p50_ms": 8476.79,
                "rerank_p95_ms": 11816.934,
                "total_p50_ms": 8612.493,
                "total_p95_ms": 12090.825,
            },
            {
                "configuration": "Qwen + MILCO-300 hybrid",
                "run_id": "20260101T000001Z-bbbbbbbb",
                "candidate": 50,
                "k": 3,
                "ndcg": 0.238268,
                "recall": 0.4,
                "mrr": 0.3167,
                "precision": 0.2333,
                "delta_ndcg": 0.020392,
                "delta_recall": 0.05,
                "rerank_p50_ms": 21183.494,
                "rerank_p95_ms": 27625.058,
                "total_p50_ms": 21504.3,
                "total_p95_ms": 28106.879,
            },
        ],
    }


def _rubq_payload(
    *,
    run_id: str,
    sparse_model: str,
    mode: str = "hybrid",
    metrics: dict[str, float] | None = None,
    nested: bool = True,
) -> dict[str, Any]:
    section: dict[str, Any] = {
        "run_id": run_id,
        "mode": mode,
        "sparse_model": sparse_model,
        "sparse_revision": "local-f2dcb75387b6",
        "subset_sha256": "2773c50d" + "0" * 56,
        "metrics": metrics
        or {
            "recall@10": 0.965,
            "recall@50": 1.0,
            "ndcg@10": 0.792104,
            "mrr@10": 0.801581,
        },
        "ci95": {
            "recall@10": {"lo": 0.94, "hi": 0.99, "value": 0.965},
            "ndcg@10": {"lo": 0.756, "hi": 0.8291, "value": 0.7921},
            "mrr@10": {"lo": 0.7588, "hi": 0.8456, "value": 0.8016},
        },
        "timings": {"p50_ms": 193.744, "p95_ms": 216.022},
        "peak_rss_mb": 4905.0,
        "cold_duration_s": 894.0,
    }
    if nested:
        return {"run_id": run_id, "stage": "rubq", "rubq": section}
    return section


def _index_payload(
    *, run_id: str, alias: str, cold: bool, indexed: int, duration: float | None
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "sparse_model": f"/models/milco_{alias}",
        "sparse_revision": f"local-{alias}",
        "sparse_device": "cpu",
        "sparse_dtype": "float32",
        "embedder_model": "Qwen/Qwen3-Embedding-0.6B",
        "embedding_device": "cuda",
        "embedding_dtype": "float16",
        "config_hash": alias * 8,
        "collection_name": f"rag_eval_{alias}",
        "chunks_total": 5996,
        "indexed": indexed,
        "cold": cold,
        "cold_duration_s": duration if cold else None,
        "warm_duration_s": None if cold else duration,
        "peak_rss_mb": 4789.5,
        "weights": {
            "embedding": {"weights_sha256": "e" * 64},
            "sparse": {"weights_sha256": "f" * 64},
        },
    }


def _preflight(alias: str) -> dict[str, Any]:
    return {
        "model_alias": alias,
        "model_name": alias,
        "model_path": f"/models/milco_{alias}",
        "device": "cuda:0",
        "load_seconds": 6.639,
        "peak_vram_mb": 1345.7,
        "peak_rss_mb": 2660.2,
        "structure": [{"name": "pytorch_model.bin", "size_bytes": 1024 * 1024}],
    }


def _write(path: Path, payload: Any) -> None:
    """Пишет JSON, создавая родительские каталоги (синтетическое дерево)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, payload)


def _write_tree(root: Path) -> Path:
    """Синтетическое дерево артефактов со всеми путями загрузчика."""
    root.mkdir(parents=True, exist_ok=True)
    _write(root / "milco_comparison.json", _comparison())
    _write(root / "rerank_milco_comparison.json", _rerank())
    _write(
        root / "milco_index_facts.json",
        {
            "models": {
                "300m": {
                    "vectors_size_bytes": 58514704,
                    "payloads_size_bytes": 5044608,
                    "terms": {
                        "mean": 1005.56,
                        "median": 941,
                        "min": 25,
                        "max": 4349,
                    },
                },
                "650m": {
                    "vectors_size_bytes": 51872586,
                    "payloads_size_bytes": 5044992,
                    "terms": {
                        "mean": 797.98,
                        "median": 800,
                        "min": 20,
                        "max": 5527,
                    },
                },
            }
        },
    )
    _write(root / "milco_preflight_300m.json", _preflight("300m"))
    _write(root / "milco_preflight_650m.json", _preflight("650m"))

    rubq_payloads = (
        _rubq_payload(
            run_id=RUBQ_RUN_IDS[0],
            sparse_model="opensearch-project/opensearch-neural-sparse-encoding",
            metrics={
                "recall@10": 0.95,
                "recall@50": 0.98,
                "ndcg@10": 0.757691,
                "mrr@10": 0.77001,
            },
        ),
        _rubq_payload(run_id=RUBQ_RUN_IDS[1], sparse_model="/models/milco_300m"),
        _rubq_payload(run_id=RUBQ_RUN_IDS[2], sparse_model="/models/milco_650m"),
        _rubq_payload(
            run_id=RUBQ_RUN_IDS[3],
            sparse_model="/models/milco_650m",
            mode="sparse_only",
            nested=False,
        ),
    )
    for run_id, payload in zip(RUBQ_RUN_IDS, rubq_payloads, strict=True):
        _write(root / run_id / "run.json", payload)

    for index, run_id in enumerate(INDEX_RUN_IDS):
        alias = "300m" if index == 0 else "650m"
        _write(
            root / run_id / "run.json",
            _index_payload(
                run_id=run_id, alias=alias, cold=True, indexed=5996, duration=3034.5
            ),
        )
    for index, run_id in enumerate(WARM_RUN_IDS):
        alias = "300m" if index == 0 else "650m"
        _write(
            root / run_id / "run.json",
            _index_payload(
                run_id=run_id, alias=alias, cold=False, indexed=0, duration=0.457
            ),
        )
    return root


def _inputs_from_disk(root: Path) -> MilcoInputs:
    return load_milco_inputs(root)


def test_all_required_sections_present(tmp_path: Path) -> None:
    inputs = _inputs_from_disk(_write_tree(tmp_path / "results"))
    report = render_milco_report(inputs)

    for section in REQUIRED_SECTIONS:
        assert f"## {section}" in report
    assert "# Сводный отчёт MILCO (E7)" in report


def test_report_numbers_match_synthetic_artifacts(tmp_path: Path) -> None:
    root = _write_tree(tmp_path / "results")
    report = render_milco_report(_inputs_from_disk(root))

    assert "0.2517" in report  # nDCG@10 победителя из comparison.json
    assert "0.1979" in report  # baseline opensearch
    assert "0.2383" in report  # nDCG k=3 из rerank
    assert "+0.0204" in report  # дельта rerank
    assert "0.9650" in report  # R@10 RuBQ 300m
    assert "0.9400" in report and "0.9900" in report  # CI95 R@10


def test_failed_attempts_marked_and_excluded(tmp_path: Path) -> None:
    root = _write_tree(tmp_path / "results")
    report = render_milco_report(_inputs_from_disk(root))

    for run_id in FAILED_ATTEMPTS:
        assert run_id in report
    assert "в сравнение не входят" in report
    assert "not_prod_path" in report


def test_publish_path_uses_max_run_date(tmp_path: Path) -> None:
    inputs = _inputs_from_disk(_write_tree(tmp_path / "results"))

    assert milco_report_date(inputs) == "2026-11-05"
    published = milco_publish_path(inputs, repo_root=tmp_path)
    assert published == tmp_path / "docs" / "eval" / "2026-11-05-milco.md"


def test_cli_renders_milco_report(tmp_path: Path) -> None:
    root = _write_tree(tmp_path / "results")

    code = main(["report", "--milco", "--results", str(root)])

    assert code == 0
    report = (root / MILCO_REPORT_NAME).read_text(encoding="utf-8")
    for section in REQUIRED_SECTIONS:
        assert f"## {section}" in report


def test_cli_requires_run_id_without_milco(tmp_path: Path) -> None:
    code = main(["report", "--results", str(tmp_path)])
    assert code == 2


def test_report_is_deterministic(tmp_path: Path) -> None:
    root = _write_tree(tmp_path / "results")
    inputs = _inputs_from_disk(root)
    assert render_milco_report(inputs) == render_milco_report(inputs)


# ---------------------------------------------------------------------------
# Интеграция с реальными артефактами E7 (пропускается, если их нет на диске).
# ---------------------------------------------------------------------------


def _skip_without_artifacts() -> None:
    required = (
        _RESULTS / "milco_comparison.json",
        _RESULTS / "rerank_milco_comparison.json",
        *(_RESULTS / run_id / "run.json" for run_id in RUBQ_RUN_IDS),
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        pytest.skip(f"E7 artifacts are not available: {missing}")


def _report_line(report: str, prefix: str) -> str:
    for line in report.splitlines():
        if line.startswith(prefix):
            return line
    raise AssertionError(f"report has no line starting with {prefix!r}")


def test_real_report_matches_comparison_csv() -> None:
    _skip_without_artifacts()
    inputs = load_milco_inputs(_RESULTS)
    report = render_milco_report(inputs)

    with (_RESULTS / "milco_comparison.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        rows = list(csv.DictReader(stream))
    assert rows
    for row in rows:
        line = _report_line(
            report, f"| {row['config']} | {row['label']} | {row['mode']} |"
        )
        for key in ("recall@10", "recall@20", "ndcg@10", "ndcg@20"):
            assert f"| {float(row[key]):.3f} |" in line, (row["config"], key)
        assert f"| {float(row['total_p95_ms']):.1f} |" in line


def test_real_report_matches_rerank_csv() -> None:
    _skip_without_artifacts()
    inputs = load_milco_inputs(_RESULTS)
    report = render_milco_report(inputs)

    with (_RESULTS / "rerank_milco_comparison.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        rows = list(csv.DictReader(stream))
    assert rows
    for row in rows:
        line = _report_line(
            report,
            f"| {row['configuration']} | {row['candidate']} | {row['k']} |",
        )
        assert f"| {float(row['ndcg']):.4f} |" in line
        assert f"{float(row['total_p95_ms']):.1f}" in line
        assert f"{float(row['delta_ndcg']):+.4f}" in line


def test_real_report_matches_rubq_run_json() -> None:
    _skip_without_artifacts()
    inputs = load_milco_inputs(_RESULTS)
    report = render_milco_report(inputs)

    for run_id in RUBQ_RUN_IDS:
        run = read_json(_RESULTS / run_id / "run.json")
        section = run.get("rubq") if isinstance(run.get("rubq"), dict) else run
        metrics = section["metrics"]
        candidates = [
            item for item in report.splitlines() if run_id in item
        ]
        assert len(candidates) == 1, run_id
        line = candidates[0]
        assert f"| {float(metrics['recall@10']):.4f} |" in line
        assert f"| {float(metrics['ndcg@10']):.4f} |" in line
        assert f"| {float(metrics['mrr@10']):.4f} |" in line
        bounds = section["ci95"]["recall@10"]
        assert f"[{float(bounds['lo']):.4f}; {float(bounds['hi']):.4f}]" in line
