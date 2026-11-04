"""E4-T4: абляция ``hnsw_ef`` вне прод-пути (REQ-22, TECH-8) и ``peak_rss_mb``.

Тесты offline: клиент Qdrant — spy, эмбеддинги — заглушка. Проверяется, что
прямой ``query_points`` получает ровно ``hnsw_ef`` 64/128/``None``, артефакты
помечены ``not_prod_path: true``, метрики считает код E3, а ``peak_rss_mb``
печатается в отчёте (при отсутствии — «н/д»).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any

import pytest

from eval.harness import hnsw_ablation
from eval.harness.hnsw_ablation import NOT_PROD_PATH, run_hnsw_ablation
from eval.harness.retrieval import Query
from eval.metrics import CorpusChunk, CorpusIndex
from eval.report.markdown import render_report
from rag_parser.core.ports import RetrievalFilters

_DIGEST = "a" * 64
_COLLECTION = "rag_eval_" + _DIGEST


class _Embedding:
    """Dense-провайдер-заглушка: вектор фиксированной длины."""

    dimension = 4

    def embed_query(self, text: str) -> tuple[float, ...]:
        return (0.1, 0.2, 0.3, 0.4)


class _SpyClient:
    """Spy: записывает kwargs ``query_points`` и отдаёт готовые точки."""

    def __init__(self, points: list[Any]) -> None:
        self.calls: list[dict[str, Any]] = []
        self._points = points

    def query_points(self, collection: str, **kwargs: Any) -> Any:
        self.calls.append({"collection": collection, **kwargs})
        return SimpleNamespace(points=list(self._points))


def _query() -> Query:
    return Query(
        question_id="q-1",
        document_id="doc-1",
        question="hello",
        parent_ids=("h-1",),
        question_type="fact",
        answer_span="hello",
    )


def _points() -> list[SimpleNamespace]:
    """20 точек: релевантная (doc-1/h-1) стоит на ранге 15.

    Тогда ``recall@10 = 0``, ``recall@20 = 1`` — это проверяет, что метрики
    считаются для разных ``k`` тем же кодом E3.
    """
    points: list[SimpleNamespace] = []
    for rank in range(1, 21):
        if rank == 15:
            document_id, parent_id = "doc-1", "h-1"
        else:
            document_id, parent_id = "doc-2", "h-2"
        points.append(
            SimpleNamespace(
                id=f"point-{rank}",
                score=float(100 - rank),
                payload={
                    "chunk_id": f"chunk-{rank}",
                    "document_id": document_id,
                    "parent_id": parent_id,
                },
            )
        )
    return points


def _corpus_index() -> CorpusIndex:
    chunks = [
        CorpusChunk(
            chunk_id=f"chunk-{rank}",
            document_id="doc-1" if rank == 15 else "doc-2",
            parent_id="h-1" if rank == 15 else "h-2",
            text="x",
            chunk_order=rank,
            sequence=rank,
        )
        for rank in range(1, 21)
    ]
    return CorpusIndex.from_chunks(chunks)


def _index_run() -> dict[str, Any]:
    return {
        "run_id": "idx-1",
        "collection_name": _COLLECTION,
        "config_hash": _DIGEST,
        "chunker": "recursive",
        "embedder_model": "stub",
    }


def _filters() -> RetrievalFilters:
    return RetrievalFilters.scoped("session", "tenant", "space")


def _run(eval_config, client: _SpyClient, **overrides: Any):
    params: dict[str, Any] = {
        "stack": SimpleNamespace(embedding=_Embedding()),
        "client": client,
        "queries": (_query(),),
        "corpus_index": _corpus_index(),
        "index_run": _index_run(),
        "filters": _filters(),
        "results_dir": eval_config.paths.results,
        "run_id": "20261104T000000Z-aaaaaaaa",
        "now": datetime(2026, 11, 4, tzinfo=timezone.utc),
    }
    params.update(overrides)
    return run_hnsw_ablation(eval_config, **params)


def test_spy_receives_exactly_hnsw_ef_64_128_and_none(eval_config) -> None:
    client = _SpyClient(_points())
    _run(eval_config, client)

    assert len(client.calls) == 3
    received = [
        call["search_params"].hnsw_ef
        if call["search_params"] is not None
        else None
        for call in client.calls
    ]
    assert received == [64, 128, None]
    assert all("search_params" in call for call in client.calls)
    assert all(call["using"] == "dense" for call in client.calls)
    assert all(call["with_payload"] is True for call in client.calls)
    assert all(call["collection"] == _COLLECTION for call in client.calls)


def test_baseline_is_added_even_when_only_ef_given(eval_config) -> None:
    client = _SpyClient(_points())
    _run(eval_config, client, efs=[64])

    received = [
        call["search_params"].hnsw_ef
        if call["search_params"] is not None
        else None
        for call in client.calls
    ]
    assert received == [64, None]


def test_artifacts_mark_not_prod_path(eval_config) -> None:
    client = _SpyClient(_points())
    result = _run(eval_config, client)

    artifact = json.loads(
        (result.out_dir / "hnsw_ef.json").read_text(encoding="utf-8")
    )
    assert artifact["not_prod_path"] is True
    assert artifact["stage"] == "hnsw_ef_ablation"
    assert [variant["ef"] for variant in artifact["variants"]] == [64, 128, None]
    assert all(
        variant["not_prod_path"] is True for variant in artifact["variants"]
    )

    csv_text = (result.out_dir / "hnsw_ef.csv").read_text(encoding="utf-8")
    header = csv_text.splitlines()[0]
    assert header.startswith("not_prod_path,ef,label,")
    assert ",64," in csv_text
    assert ",128," in csv_text
    assert ",,server_default," in csv_text


def test_metrics_reuse_e3_code(eval_config, monkeypatch) -> None:
    calls: list[Any] = []
    original = hnsw_ablation.compute_mode_metrics

    def _spy(*args: Any, **kwargs: Any):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(hnsw_ablation, "compute_mode_metrics", _spy)
    result = _run(eval_config, _SpyClient(_points()))

    assert len(calls) == 3
    for variant in result.variants:
        assert variant["recall_10"] == 0.0
        assert variant["recall_20"] == 1.0


def test_peak_rss_mb_in_artifact_and_report(eval_config, monkeypatch) -> None:
    monkeypatch.setattr(hnsw_ablation, "peak_rss_mb", lambda: 123.456)
    result = _run(eval_config, _SpyClient(_points()))

    assert result.run["peak_rss_mb"] == 123.456
    artifact = json.loads(
        (result.out_dir / "hnsw_ef.json").read_text(encoding="utf-8")
    )
    report = render_report(
        result.run, title="Eval run ablation", hnsw_ablation=artifact
    )
    assert "| Пик RSS, МБ | 123.46 |" in report
    assert "## Абляция `hnsw_ef` (не прод-путь)" in report
    assert "| 64 | да |" in report
    assert "| server default | да |" in report


def test_report_renders_nd_when_peak_rss_missing() -> None:
    report = render_report({"run_id": "smoke"}, title="Smoke")
    assert "| Пик RSS, МБ | н/д |" in report
    assert "не выполнялось (абляция вне прод-пути)" in report


def test_not_prod_path_constant_is_true() -> None:
    assert NOT_PROD_PATH is True


def test_invalid_ef_is_rejected(eval_config) -> None:
    from eval.errors import EvalConfigError

    with pytest.raises(EvalConfigError):
        _run(eval_config, _SpyClient(_points()), efs=[0])
