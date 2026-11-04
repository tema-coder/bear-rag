"""E4-T5: полный отчёт REQ-13 — 12 секций, RuBQ 2.0, реранк, CI95.

Тесты offline и на фикстурных артефактах: никакого Qdrant, весов и сети.
Проверяется, что отчёт не теряет секции без артефактов (печатает
«не выполнялось»), не смешивает RuBQ 2.0 с локальными метриками и печатает
все 9 точек реранка.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from eval.report.markdown import NOT_RUN_ARTIFACT, render_report
#: 12 секций REQ-13, которые обязательны в публикуемом отчёте E4.
E4_SECTIONS = (
    "Окружение",
    "Корпус",
    "Конфигурация",
    "Слой 1 — целостность",
    "Слой 2 — retrieval",
    "Слой 3 — достаточность контекста",
    "Реранк",
    "RuBQ 2.0",
    "CI 95%",
    "Разбивка по форматам",
    "Ошибки",
    "Стоимость",
    "Угрозы валидности",
)


def _run(**overrides: Any) -> dict[str, Any]:
    run: dict[str, Any] = {
        "run_id": "20261103T115754Z-535e18db",
        "chunker": "recursive",
        "config_hash": "a" * 64,
        "seed": 42,
        "embedder_model": "Qwen/Qwen3-Embedding-0.6B",
        "embedding_device": "cuda",
        "embedding_dtype": "float16",
        "sparse_model": "BAAI/bge-m3",
        "sparse_device": "cpu",
        "sparse_dtype": "float32",
        "documents": 20,
        "chunks_total": 5996,
        "questions": 100,
        "queries_failed": 0,
        "cold": True,
        "duration_s": 38.267,
        "warm_duration_s": None,
        "peak_rss_mb": 3246.51171875,
        "collection_name": "rag_eval_" + "b" * 64,
        "modes": ["hybrid", "dense_only"],
        "top_k": 20,
        "prefetch": 50,
        "rrf_k": 60,
        "failed_by_stage": {"extract": 1, "index": 1},
        "durations_ms": {"index": 1200.0, "retrieval": 800.0},
        "metrics": {
            "retrieval": {
                "hybrid": {
                    "overall": {
                        "recall@10": 0.7,
                        "ndcg@10": 0.19741498814100938,
                        "questions": 100,
                    },
                    "by_format": {
                        "pdf": {"questions": 3, "recall@10": 0.5},
                        "md": {"questions": 2, "recall@10": 1.0},
                    },
                },
                "dense_only": {
                    "overall": {
                        "recall@10": 0.77,
                        "ndcg@10": 0.2346008541582585,
                        "questions": 100,
                    },
                    "by_format": {
                        "pdf": {"questions": 3, "recall@10": 0.6},
                    },
                },
            },
            "parent": {
                "hybrid": {
                    "overall": {
                        "parent_recall@10": 0.6516666666666667,
                        "answer_containment@10": 0.6,
                        "questions": 100,
                    }
                },
                "dense_only": {
                    "overall": {
                        "parent_recall@10": 0.7233333333333333,
                        "answer_containment@10": 0.67,
                        "questions": 100,
                    }
                },
            },
        },
    }
    run.update(overrides)
    return run


def _rubq() -> dict[str, Any]:
    return {
        "dataset": "rubq2",
        "queries": 200,
        "usable_queries": 200,
        "queries_failed": 0,
        "indexed": 5000,
        "passages": 5000,
        "subset_sha256": "c" * 64,
        "collection": "rag_eval_rubq_" + "d" * 16,
        "config_hash": "e" * 64,
        "top_k": 50,
        "prefetch": 50,
        "embedder_model": "Qwen/Qwen3-Embedding-0.6B",
        "cold": True,
        "cold_duration_s": 1786.439,
        "warm_duration_s": None,
        "peak_rss_mb": 6662.0,
        "metrics": {
            "recall@10": 0.95,
            "recall@50": 0.98,
            "ndcg@10": 0.7576908081061253,
            "mrr@10": 0.7700099206349207,
            "hit_rate@50": 0.98,
        },
        "ci95": {
            "recall@10": {"value": 0.95, "lo": 0.92, "hi": 0.98},
            "ndcg@10": {
                "value": 0.7576908081061253,
                "lo": 0.7188709176662189,
                "hi": 0.7952211254513671,
            },
            "mrr@10": {
                "value": 0.7700099206349207,
                "lo": 0.7232539186507936,
                "hi": 0.8161499007936507,
            },
        },
        "note": "relative baseline, subset 200/5000",
    }


def _rerank() -> dict[str, Any]:
    table = []
    for candidate in (20, 30, 50):
        for repeat in (1, 2, 3):
            table.append(
                {
                    "candidate": candidate,
                    "repeat": repeat,
                    "samples": 20,
                    "rerank_p50_ms": 8000.0 + candidate + repeat,
                    "rerank_p95_ms": 11000.0 + candidate + repeat,
                    "total_p50_ms": 8100.0 + candidate + repeat,
                    "total_p95_ms": 11100.0 + candidate + repeat,
                    "ndcg_10": 0.19 + candidate / 1000,
                    "recall_10": 0.7,
                    "queries_failed": 0,
                }
            )
    return {
        "table": table,
        "by_candidate": [
            {
                "candidate": 20,
                "samples": 60,
                "rerank_p50_ms": 8476.79,
                "rerank_p95_ms": 11816.934,
                "total_p50_ms": 8612.493,
                "total_p95_ms": 12090.825,
                "ndcg_10": 0.196648,
                "recall_10": 0.7,
                "queries_failed": 0,
            }
        ],
        "budget_guard": {
            "budget_minutes": 110.0,
            "first_repeat_seconds": 892.497,
            "forecast_minutes": 44.625,
            "repeats_requested": 3,
            "repeats_used": 3,
            "triggered": False,
            "note": None,
        },
        "reranker": {
            "model_name": "Qwen/Qwen3-Reranker-0.6B",
            "provider": "qwen3",
            "device": "cuda",
            "dtype": "float16",
        },
        "top_k": 10,
        "prefetch": 50,
        "questions": [f"q_{index:03d}" for index in range(20)],
        "peak_rss_mb": 4790.926,
        "duration_s": 2800.408,
    }


def _ci95() -> tuple[dict[str, Any], ...]:
    return (
        {
            "mode": "hybrid",
            "metric": "recall@10",
            "value": 0.7,
            "lo": 0.61,
            "hi": 0.79,
            "n": 100,
            "k": 10,
        },
        {
            "mode": "hybrid",
            "metric": "ndcg@10",
            "value": 0.19741498814100938,
            "lo": 0.1522705995318623,
            "hi": 0.24740808518550225,
            "n": 100,
            "k": 10,
        },
    )


def _section(report: str, name: str) -> str:
    start = report.index(f"## {name}")
    rest = report[start + len(f"## {name}"):]
    end = rest.find("\n## ")
    return rest if end == -1 else rest[:end]


def _full_report() -> str:
    return render_report(
        _run(),
        title="Eval run 20261103T115754Z-535e18db",
        rubq=_rubq(),
        rerank=_rerank(),
        ci95=_ci95(),
        failures=(
            {
                "stage": "extract",
                "error_type": "document_parse_error",
                "message": "DocumentParseError: corrupted XML file",
            },
        ),
    )


def test_all_e4_sections_present() -> None:
    report = _full_report()
    for name in E4_SECTIONS:
        assert f"## {name}" in report


def test_rubq_is_separate_with_relative_baseline_banner() -> None:
    section = _section(_full_report(), "RuBQ 2.0")

    assert "relative baseline, subset" in section
    assert "не сравнивать с официальным лидербордом RuBQ" in section
    assert "| recall@10 | 0.950000 |" in section
    assert "| recall@50 | 0.980000 |" in section
    assert "| ndcg@10 | 0.757691 |" in section
    assert "| mrr@10 | 0.770010 |" in section
    assert "| usable_queries | 200 |" in section
    assert "| indexed | 5000 |" in section
    # Локальные метрики в этой секции не появляются.
    assert "0.700000" not in section


def test_rerank_table_has_nine_points() -> None:
    section = _section(_full_report(), "Реранк")
    lines = section.splitlines()
    start = lines.index(
        "| candidate | repeat | samples | rerank p50, ms | rerank p95, ms | "
        "total p50, ms | total p95, ms | nDCG@10 | Recall@10 | queries_failed |"
    )
    rows = []
    for line in lines[start + 2:]:
        if not line.startswith("|"):
            break
        rows.append(line)

    assert len(rows) == 9
    assert {row.split("|")[1].strip() for row in rows} == {"20", "30", "50"}
    assert {row.split("|")[2].strip() for row in rows} == {"1", "2", "3"}
    assert "repeats_used | 3" in section
    assert "triggered | нет" in section


def test_rerank_two_repeats_has_ac6_note() -> None:
    rerank = _rerank()
    rerank["budget_guard"] = {
        **rerank["budget_guard"],
        "repeats_used": 2,
    }
    rerank["table"] = [
        row for row in rerank["table"] if row["repeat"] <= 2
    ]
    section = _section(
        render_report(_run(), title="Eval run x", rerank=rerank), "Реранк"
    )
    assert "Повторов: 2 из 3" in section
    assert "Пометка AC-6" in section


def test_ci95_section_prints_bounds() -> None:
    section = _section(_full_report(), "CI 95%")
    assert "| hybrid | recall@10 | 0.700000 | 0.610000 | 0.790000 | 100 |" in section
    assert "| hybrid | ndcg@10 | 0.197415 |" in section


def test_peak_rss_mb_present_in_cost_section() -> None:
    section = _section(_full_report(), "Стоимость")
    assert "| peak_rss_mb | 3246.51 |" in section
    assert "| RuBQ 2.0 | 6662.00 |" in section
    assert "| реранк | 4790.93 |" in section


def test_missing_artifacts_render_not_run_instead_of_crashing() -> None:
    report = render_report({"run_id": "no-artifacts"}, title="Eval run none")
    for name in ("Реранк", "RuBQ 2.0", "CI 95%"):
        assert NOT_RUN_ARTIFACT in _section(report, name)


def test_numbers_match_run_json() -> None:
    run = _run()
    report = _full_report()

    assert f"| Документов | {run['documents']} |" in report
    assert f"| Чанков | {run['chunks_total']} |" in report
    assert f"| config_hash | {run['config_hash']} |" in report
    for mode in ("hybrid", "dense_only"):
        for value in run["metrics"]["retrieval"][mode]["overall"].values():
            if isinstance(value, float):
                assert f"{value:.6f}" in report
        for value in run["metrics"]["parent"][mode]["overall"].values():
            if isinstance(value, float):
                assert f"{value:.6f}" in report
    assert f"{run['peak_rss_mb']:.2f}" in report


def test_failures_section_groups_by_stage_and_truncates() -> None:
    long_message = "x" * 500
    report = render_report(
        _run(),
        title="Eval run x",
        failures=(
            {
                "stage": "extract",
                "error_type": "document_parse_error",
                "message": long_message,
            },
        ),
    )
    section = _section(report, "Ошибки")
    assert "| extract | 1 |" in section
    assert "| index | 1 |" in section
    assert "x" * 200 not in section
    assert "..." in section


def test_validity_lists_risks_and_f03() -> None:
    section = _section(_full_report(), "Угрозы валидности")
    for marker in (
        "RISK-1",
        "RISK-2",
        "RISK-5",
        "RISK-6",
        "RISK-8",
        "RISK-13",
        "F-03",
    ):
        assert marker in section
    assert "relative baseline" in section


def _write_run(run_dir: Path, run: Mapping[str, Any]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run.json").write_text(
        json.dumps(run), encoding="utf-8"
    )


def _warm_reproducibility_fixture() -> dict[str, Any]:
    return {
        "compared_run_id": "20261103T123738Z-535e18db",
        "metric_drift_pp": 0.0,
        "metrics_compared": 682,
        "stub_bitwise_equal": False,
        "tolerance_pp": 0.5,
        "within_tolerance": True,
    }


def test_reproducibility_section_uses_warm_pair(tmp_path: Path) -> None:
    from eval.cli import _warm_reproducibility

    main_run = _run()
    _write_run(tmp_path / "20261103T115754Z-535e18db", main_run)
    warm_run = _run(run_id="20261103T123944Z-535e18db", cold=None)
    warm_run["reproducibility"] = _warm_reproducibility_fixture()
    _write_run(tmp_path / "20261103T123944Z-535e18db", warm_run)

    found = _warm_reproducibility(tmp_path, main_run)

    assert found is not None
    assert found["source_run_id"] == "20261103T123944Z-535e18db"
    assert "source_run_id" not in warm_run["reproducibility"]  # без мутации

    report = render_report(
        main_run, title="Eval run main", reproducibility=found
    )
    section = _section(report, "Воспроизводимость")

    assert "| metric_drift_pp | 0.000000 |" in section
    assert "| metrics_compared | 682 |" in section
    assert "| tolerance_pp | 0.500000 |" in section
    assert "| within_tolerance | да |" in section
    assert "| source_run_id | 20261103T123944Z-535e18db |" in section
    assert "не измерялось" not in section


def test_reproducibility_not_measured_without_warm_pair(tmp_path: Path) -> None:
    from eval.cli import _warm_reproducibility

    main_run = _run()
    _write_run(tmp_path / "20261103T115754Z-535e18db", main_run)

    assert _warm_reproducibility(tmp_path, main_run) is None
    report = render_report(main_run, title="Eval run main")
    assert "не измерялось" in _section(report, "Воспроизводимость")


def test_local_ci95_bootstraps_per_query_values() -> None:
    from eval.datasets.labels import Label
    from eval.harness.parents import ParentIndex
    from eval.metrics import CorpusChunk
    from eval.report.ci import local_ci95

    chunks = (
        CorpusChunk(
            chunk_id="c1",
            document_id="d1",
            text="answer text",
            parent_id="h_1",
            chunk_order=0,
            sequence=0,
        ),
    )
    label = Label(
        question_id="q1",
        document_id="d1",
        parent_ids=("h_1",),
        question="question?",
        answer_span="answer",
        question_type="text",
        source_sha256="a" * 64,
        labeler_model="labeler",
        judge_model="judge",
        judge_verdict="accept",
        prompt_hash="b" * 64,
        created_at="2026-11-03T00:00:00+00:00",
    )
    rows = (
        {
            "question_id": "q1",
            "mode": "hybrid",
            "hits": [
                {
                    "chunk_id": "c1",
                    "document_id": "d1",
                    "parent_id": "h_1",
                    "rank": 1,
                }
            ],
        },
    )

    result = local_ci95(
        rows, (label,), ParentIndex.from_chunks(chunks), modes=["hybrid"]
    )
    assert {row["metric"] for row in result} == {
        "recall@10",
        "ndcg@10",
        "parent_recall@10",
        "answer_containment@10",
    }
    assert all(row["value"] == 1.0 for row in result)
    assert all(row["n"] == 1 for row in result)
    # Детерминизм bootstrap: повторный вызов даёт те же границы.
    assert result == local_ci95(
        rows, (label,), ParentIndex.from_chunks(chunks), modes=["hybrid"]
    )

