"""Pure-тесты stand/runs: run.json, артефакты, секреты, сравнение (REQ-S14/S16)."""

from __future__ import annotations

import json
from uuid import uuid4

import pytest

from bear.domain.errors import ConfigurationError, NotFoundError, ValidationError
from stand import runs


def _run_id() -> str:
    return str(uuid4())


def _record(run_id: str, *, points: int = 3, updated_at: str = "2026-01-01T00:00:00+00:00"):
    return {
        "run_id": run_id,
        "tenant_id": "stand",
        "config": {"dense_model_id": "dense-ok", "sparse_model_id": "sparse-ok"},
        "config_hash": "a" * 64,
        "collection": "rag_stand_aaaaaaaaaaaaaaaa",
        "updated_at": updated_at,
        "document": {"document_id": str(uuid4()), "filename": "doc.md"},
        "index": {"points": points, "dimension": 64},
        "history": [],
    }


def test_run_json_write_read_list_delete(tmp_path):
    first = _run_id()
    second = _run_id()
    runs.save_run(_record(first, points=1, updated_at="2026-01-01T00:00:00+00:00"), tmp_path)
    runs.save_run(_record(second, points=2, updated_at="2026-02-01T00:00:00+00:00"), tmp_path)

    stored = runs.load_run(first, tmp_path)
    assert stored["run_id"] == first
    assert stored["collection"] == "rag_stand_aaaaaaaaaaaaaaaa"

    summaries = runs.list_runs(tmp_path)
    assert [item.run_id for item in summaries] == [second, first]
    assert summaries[0].points == 2
    assert summaries[0].document == "doc.md"

    assert runs.delete_run(first, tmp_path) is True
    assert runs.delete_run(first, tmp_path) is False
    assert [item.run_id for item in runs.list_runs(tmp_path)] == [second]


def test_run_id_must_be_uuid_and_cannot_escape(tmp_path):
    with pytest.raises(ConfigurationError):
        runs.normalize_run_id("../escape")
    with pytest.raises(ConfigurationError):
        runs.run_path("not-a-uuid", tmp_path)
    with pytest.raises(NotFoundError):
        runs.load_run(_run_id(), tmp_path)


def test_invalid_run_json_is_reported(tmp_path):
    run_id = _run_id()
    directory = runs.run_path(run_id, tmp_path)
    directory.mkdir(parents=True)
    (directory / runs.RUN_FILE).write_text("{not-json", encoding="utf-8")
    with pytest.raises(ValidationError):
        runs.load_run(run_id, tmp_path)
    # битый прогон не ломает список
    assert runs.list_runs(tmp_path) == ()


def test_secrets_are_removed_and_urls_redacted(tmp_path):
    run_id = _run_id()
    record = _record(run_id)
    record["config"].update(
        {
            "api_key": "super-secret",
            "password": "hunter2",
            "token_count": 42,
            "qdrant_url": "http://user:pass@localhost:6333/?api_key=leaked&x=1",
        }
    )
    record["nested"] = {"secret_key": "x", "token": "y", "token_count": 7}
    runs.save_run(record, tmp_path)

    stored = runs.load_run(run_id, tmp_path)
    assert "api_key" not in stored["config"]
    assert "password" not in stored["config"]
    assert stored["config"]["token_count"] == 42
    assert "pass" not in stored["config"]["qdrant_url"]
    assert stored["config"]["qdrant_url"].startswith("http://***@")
    assert "leaked" not in stored["config"]["qdrant_url"]
    assert "x=1" in stored["config"]["qdrant_url"]
    assert "secret_key" not in stored["nested"]
    assert "token" not in stored["nested"]
    assert stored["nested"]["token_count"] == 7


def test_nonfinite_scores_are_sanitized(tmp_path):
    run_id = _run_id()
    record = _record(run_id)
    record["score"] = float("nan")
    record["nested"] = [float("inf"), 1.5]
    runs.save_run(record, tmp_path)
    stored = runs.load_run(run_id, tmp_path)
    assert stored["score"] == 0.0
    assert stored["nested"] == [0.0, 1.5]
    # JSON валиден и без allow_nan
    json.dumps(stored, allow_nan=False)


def test_artifacts_roundtrip(tmp_path, chunk_factory):
    run_id = _run_id()
    runs.save_run(_record(run_id), tmp_path)
    runs.write_document(run_id, "# Title\n\ntext", tmp_path)
    assert runs.read_document(run_id, tmp_path) == "# Title\n\ntext"

    chunk = chunk_factory(1)
    runs.write_chunks(
        run_id,
        [
            {
                "sequence": chunk.sequence,
                "text": chunk.text,
                "chunk_id": chunk.id,
                "token_count": chunk.token_count,
            }
        ],
        tmp_path,
    )
    stored_chunks = runs.read_chunks(run_id, tmp_path)
    assert stored_chunks[0]["sequence"] == 1
    assert stored_chunks[0]["chunk_id"] == str(chunk.id)

    runs.write_report(run_id, "# Report", tmp_path)
    assert runs.read_report(run_id, tmp_path) == "# Report"

    runs.write_search(run_id, 2, {"query": "q2", "timings": {"total_ms": 5}}, tmp_path)
    runs.write_search(run_id, 1, {"query": "q1", "timings": {"total_ms": 1}}, tmp_path)
    assert runs.list_searches(run_id, tmp_path) == (1, 2)
    assert runs.read_search(run_id, 2, tmp_path)["query"] == "q2"
    with pytest.raises(ValidationError):
        runs.write_search(run_id, 0, {"query": "bad"}, tmp_path)
    with pytest.raises(NotFoundError):
        runs.read_search(run_id, 99, tmp_path)


def test_empty_artifacts_return_empty(tmp_path):
    run_id = _run_id()
    assert runs.read_document(run_id, tmp_path) == ""
    assert runs.read_report(run_id, tmp_path) == ""
    assert runs.read_chunks(run_id, tmp_path) == ()
    assert runs.list_searches(run_id, tmp_path) == ()
    assert runs.list_runs(tmp_path) == ()


def test_compare_runs_metrics_and_overlap(tmp_path):
    left = _record(_run_id(), points=10)
    right = _record(_run_id(), points=20)
    left_searches = [
        {"timings": {"total_ms": 10}, "results": [{"chunk_id": "c1"}, {"chunk_id": "c2"}]},
        {"timings": {"total_ms": 20}, "results": [{"chunk_id": "c1"}, {"chunk_id": "c2"}]},
        {"timings": {"total_ms": 30}, "results": [{"chunk_id": "c1"}, {"chunk_id": "c2"}]},
    ]
    right_searches = [
        {"timings": {"total_ms": 5}, "results": [{"chunk_id": "c2"}, {"chunk_id": "c3"}]},
    ]
    rows = {row.metric: row for row in runs.compare_runs(left, left_searches, right, right_searches)}
    assert rows["points"].left == 10 and rows["points"].right == 20
    assert rows["p50_ms"].left == 20
    assert rows["p95_ms"].left == 30
    assert rows["top10_overlap"].left == pytest.approx(1 / 3)
    assert rows["top10_overlap"].right == pytest.approx(1 / 3)


def test_compare_without_searches_returns_none(tmp_path):
    left = _record(_run_id())
    right = _record(_run_id())
    rows = {row.metric: row for row in runs.compare_runs(left, [], right, [])}
    assert rows["p50_ms"].left is None
    assert rows["top10_overlap"].left is None
