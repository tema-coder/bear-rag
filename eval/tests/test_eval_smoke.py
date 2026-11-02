"""AC-9: offline smoke-харнесс без сети, весов и Qdrant (<2 мин).

Тесты запускаются маркером ``eval_smoke``, пишут только в ``tmp_path`` и
жёстко запрещают сетевые вызовы: любая попытка ``socket.connect`` /
``socket.create_connection`` падает ``AssertionError``. Импорт ``eval`` и
прогон не должны поднимать ``torch``/``transformers``.
"""

from __future__ import annotations

import os
import socket
import sys
from pathlib import Path
from typing import Any

import pytest

from eval.harness.smoke import SMOKE_DOCUMENTS, run_smoke
from eval.io.jsonl import read_json, read_jsonl
from eval.report.markdown import REQUIRED_SECTIONS
from eval.runtime import OFFLINE_ENV

pytestmark = pytest.mark.eval_smoke

CORE_FIELDS = ("question_id", "rank", "chunk_id", "document_id", "parent_id")
SCORE_FIELDS = ("score", "dense_score", "sparse_score", "rrf_score")
TIMING_FIELDS = ("embedding_ms", "sparse_ms", "search_ms", "rerank_ms", "total_ms")
ARTIFACTS = ("run.json", "metrics.csv", "per_query.jsonl", "report.md")
HEAVY_MODULES = ("torch", "transformers")


def _forbid_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Любой сетевой вызов — это провал AC-9, а не таймаут."""

    def _fail(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("network access is forbidden in eval smoke")

    monkeypatch.setattr(socket.socket, "connect", _fail)
    monkeypatch.setattr(socket.socket, "connect_ex", _fail)
    monkeypatch.setattr(socket, "create_connection", _fail)


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Сетевой запрет для каждого теста модуля."""
    _forbid_network(monkeypatch)


def _hit_projection(row: dict[str, Any]) -> list[tuple[Any, ...]]:
    return [
        (
            hit["rank"],
            hit["chunk_id"],
            hit["document_id"],
            hit["parent_id"],
            hit["score"],
            hit["dense_score"],
            hit["sparse_score"],
            hit["rrf_score"],
        )
        for hit in row["hits"]
    ]


def test_smoke_creates_all_artifacts_and_report_sections(
    tmp_path: Path,
) -> None:
    out = tmp_path / "smoke"
    result = run_smoke(out)

    for name in ARTIFACTS:
        assert (out / name).is_file(), name

    run = read_json(out / "run.json")
    assert run == result.run
    assert run["run_id"] == result.run_id
    assert run["cold"] is True
    assert run["documents"] == len(SMOKE_DOCUMENTS) == 3
    assert run["questions"] == 3
    assert run["failures"] == []
    assert run["integrity"]["documents"] == 3
    assert run["retrieval"]["questions"] == 3
    assert run["parent"]["questions"] == 3
    assert run["chunks_total"] > 0
    assert run["peak_rss_mb"] > 0.0
    assert "python" in run["versions"]
    for package in ("qdrant-client", "numpy", "chonkie", "transformers", "torch"):
        assert package in run["versions"]

    # set_offline_env() реально выставил переменные (REQ-14, REQ-15).
    for key, value in OFFLINE_ENV.items():
        assert os.environ[key] == value

    # Отчёт — ровно 12 секций REQ-13, даже невыполненные помечены.
    report = (out / "report.md").read_text(encoding="utf-8")
    for section in REQUIRED_SECTIONS:
        assert f"## {section}" in report
    assert "не выполнялось (smoke)" in report

    # Числа в Markdown совпадают с run.json (2–3 контрольных поля).
    assert f"| Документов | {run['documents']} |" in report
    assert f"| Чанков | {run['chunks_total']} |" in report
    assert f"{run['peak_rss_mb']:.2f}" in report

    # Импорт eval и прогон не поднимают весовой стек.
    for module in HEAVY_MODULES:
        assert module not in sys.modules, module


def test_per_query_journal_has_hits_and_valid_timings(tmp_path: Path) -> None:
    out = tmp_path / "smoke"
    result = run_smoke(out)

    rows = read_jsonl(out / "per_query.jsonl")
    assert len(rows) == len(result.per_query) == 3
    assert [row["question_id"] for row in rows] == ["q-01", "q-02", "q-03"]

    for row in rows:
        assert row["hits"], f"question {row['question_id']} has no hits"
        for hit in row["hits"]:
            for field in CORE_FIELDS:
                assert field in hit, (row["question_id"], field)
            for field in SCORE_FIELDS:
                assert field in hit, (row["question_id"], field)
        timings = row["timings"]
        for field in TIMING_FIELDS:
            assert field in timings
            assert timings[field] >= 0.0
        assert timings["total_ms"] >= max(
            timings["embedding_ms"],
            timings["sparse_ms"],
            timings["search_ms"],
            timings["rerank_ms"],
        )


def test_two_runs_are_bitwise_reproducible_on_stub(tmp_path: Path) -> None:
    first = run_smoke(tmp_path / "first")
    second = run_smoke(tmp_path / "second")

    for field in ("integrity", "retrieval", "parent"):
        assert first.run[field] == second.run[field], field
    assert first.run["chunks_total"] == second.run["chunks_total"]

    first_rows = read_jsonl(tmp_path / "first" / "per_query.jsonl")
    second_rows = read_jsonl(tmp_path / "second" / "per_query.jsonl")
    assert [_hit_projection(row) for row in first_rows] == [
        _hit_projection(row) for row in second_rows
    ]


def test_cli_returns_zero_and_two(tmp_path: Path) -> None:
    from eval.cli import main

    out = tmp_path / "cli"
    assert main(["smoke", "--out", str(out)]) == 0
    assert (out / "run.json").is_file()

    not_a_dir = tmp_path / "file"
    not_a_dir.write_text("not a directory", encoding="utf-8")
    assert main(["smoke", "--out", str(not_a_dir)]) == 2
