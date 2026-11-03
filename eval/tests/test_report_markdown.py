"""E3-T6b: секции отчёта из реальных артефактов (F-01/F-02/F-04/F-05).

Проверяется, что отчёт не подменяет данные smoke-заглушками:
«Разбивка по форматам» читается из ``metrics.retrieval[mode].by_format``,
«Угрозы валидности» строятся из ``run.json`` боевого прогона,
«Воспроизводимость» выводит drift warm-пары, «Слой 1» берётся из
``integrity_summary.json`` E2 или даёт честную ссылку на E2.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from eval.report.markdown import NOT_RUN, render_report


def _run(**overrides: Any) -> dict[str, Any]:
    run: dict[str, Any] = {
        "run_id": "20261103T115754Z-535e18db",
        "chunker": "recursive",
        "config_hash": "a" * 64,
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
        "failed_documents": ["330be406-ce72-5ded-bb3f-b335448acaf6"],
        "cold": True,
        "collection_name": "rag_eval_" + "b" * 64,
        "modes": ["hybrid", "dense_only"],
        "metrics": {
            "retrieval": {
                "hybrid": {
                    "overall": {"recall@10": 0.7, "questions": 100},
                    "by_format": {
                        "pdf": {"questions": 3, "recall@10": 0.5},
                        "md": {"questions": 2, "recall@10": 1.0},
                    },
                },
                "dense_only": {
                    "overall": {"recall@10": 0.77, "questions": 100},
                    "by_format": {
                        "pdf": {"questions": 3, "recall@10": 0.6},
                        "md": {"questions": 2, "recall@10": 0.9},
                    },
                },
            }
        },
    }
    run.update(overrides)
    return run


def _section(report: str, name: str) -> str:
    start = report.index(f"## {name}")
    rest = report[start + len(f"## {name}"):]
    end = rest.find("\n## ")
    return rest if end == -1 else rest[:end]


def test_by_format_reads_metrics_retrieval_by_mode() -> None:
    report = render_report(_run(), title="Eval run run-1")
    section = _section(report, "Разбивка по форматам")

    assert NOT_RUN not in section
    assert "#### hybrid" in section
    assert "#### dense_only" in section
    assert "| Метрика | md | pdf |" in section
    # Числа берутся из run.json без пересчёта.
    assert "| recall@10 | 1.000000 | 0.500000 |" in section
    assert "| questions | 2 | 3 |" in section


def test_by_format_falls_back_to_not_run_without_data() -> None:
    report = render_report({"run_id": "smoke"}, title="Smoke")
    section = _section(report, "Разбивка по форматам")
    assert NOT_RUN in section


def test_by_format_keeps_flat_smoke_fallback() -> None:
    run = {"retrieval": {"by_format": {"md": {"recall@10": 1.0}}}}
    report = render_report(run, title="Smoke")
    section = _section(report, "Разбивка по форматам")
    assert "- `md`: recall@10=1.000000" in section


def test_validity_threats_from_real_run_json() -> None:
    report = render_report(_run(), title="Eval run run-1")
    section = _section(report, "Угрозы валидности")

    assert "Qwen/Qwen3-Embedding-0.6B" in section
    assert "cuda/float16" in section
    assert "20 документов" in section
    assert "5996 чанков" in section
    assert "rag_eval_" + "b" * 64 in section
    assert "Stub-эмбеддер" not in section
    assert "3 синтетических Markdown-документа" not in section


def test_validity_threats_keep_smoke_text_for_stub() -> None:
    report = render_report(
        {"embedder_model": "stub", "documents": 3}, title="Smoke"
    )
    section = _section(report, "Угрозы валидности")
    assert "Stub-эмбеддер" in section
    assert "3 синтетических Markdown-документа" in section


def test_reproducibility_section_renders_drift() -> None:
    run = _run(
        reproducibility={
            "compared_run_id": "20261103T123738Z-535e18db",
            "metric_drift_pp": 0.0,
            "metrics_compared": 682,
            "tolerance_pp": 0.5,
            "within_tolerance": True,
            "stub_bitwise_equal": False,
        }
    )
    report = render_report(run, title="Eval run run-1")
    section = _section(report, "Воспроизводимость")

    assert "metric_drift_pp | 0.000000" in section
    assert "metrics_compared | 682" in section
    assert "tolerance_pp | 0.500000" in section
    assert "within_tolerance | да" in section
    assert "stub_bitwise_equal | нет" in section


def test_reproducibility_section_reports_not_measured() -> None:
    report = render_report(_run(reproducibility=None), title="Eval run run-1")
    assert "не измерялось" in _section(report, "Воспроизводимость")


def test_integrity_section_from_e2_summary() -> None:
    summary: Mapping[str, Any] = {
        "by_chunker": {
            "recursive": {
                "documents": 20,
                "chunks_total": 5996,
                "failed_documents": 1,
                "empty_chunks_share": 0.0012,
            }
        }
    }
    report = render_report(
        _run(), title="Eval run run-1", integrity_summary=summary
    )
    section = _section(report, "Слой 1 — целостность")

    assert "| Метрика | recursive |" in section
    assert "| chunks_total | 5996 |" in section
    assert "integrity_summary.json" in section


def test_integrity_section_links_to_e2_without_summary() -> None:
    report = render_report(_run(), title="Eval run run-1")
    section = _section(report, "Слой 1 — целостность")
    assert "integrity.csv" in section
    assert "E2" in section
