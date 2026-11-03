"""AC-9: offline smoke-харнесс без сети, весов и Qdrant (<2 мин).

Тесты запускаются маркером ``eval_smoke``, пишут только в ``tmp_path`` и
жёстко запрещают сетевые вызовы: любая попытка ``socket.connect`` /
``socket.create_connection`` падает ``AssertionError``. Импорт ``eval`` и
прогон не должны поднимать ``torch``/``transformers``.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from eval.config import EvalConfig, config_hash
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
REPO_ROOT = Path(__file__).resolve().parents[2]

#: Прогон smoke в чистом процессе: ``sys.modules`` основного pytest-процесса
#: загрязнён сбором ``rag_parser/tests`` (torch импортируется до теста), а
#: проверять надо именно вклад харнесса (AC-9, REQ-17).
_SUBPROCESS_SMOKE = """
import sys
sys.path.insert(0, {root!r})
from pathlib import Path
from eval.harness.smoke import run_smoke

result = run_smoke(Path({out!r}))
heavy = [name for name in {heavy!r} if name in sys.modules]
if heavy:
    raise SystemExit("heavy modules loaded: " + ",".join(heavy))
print(result.run_id)
"""


def _heavy_modules_loaded() -> set[str]:
    """Тяжёлые модули, уже поднятые в текущем процессе."""
    return {name for name in HEAVY_MODULES if name in sys.modules}


def _run_smoke_in_clean_process(tmp_path: Path) -> subprocess.CompletedProcess[str]:
    """Запускает ``run_smoke`` в отдельном процессе и проверяет ``sys.modules``."""
    out = tmp_path / "subprocess-smoke"
    script = _SUBPROCESS_SMOKE.format(
        root=str(REPO_ROOT), out=str(out), heavy=list(HEAVY_MODULES)
    )
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["HF_HUB_OFFLINE"] = "1"
    return subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        cwd=str(tmp_path),
        env=env,
        timeout=120,
        check=False,
    )


def _report_metric(report: str, metric: str) -> float:
    """Число метрики из Markdown-таблицы отчёта (для сверки с ``run.json``)."""
    prefix = f"| {metric} | "
    for line in report.splitlines():
        if line.startswith(prefix):
            return float(line[len(prefix) :].removesuffix(" |"))
    raise AssertionError(f"metric {metric!r} not found in report")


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
    heavy_before = _heavy_modules_loaded()
    result = run_smoke(out)
    heavy_after = _heavy_modules_loaded()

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
    # G-5: чанкер покрывает весь Markdown — потерь слов быть не должно.
    assert run["integrity"]["text_coverage"] == 1.0
    assert run["integrity"]["header_coverage"] == 1.0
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

    # Отчёт содержит все обязательные секции, даже невыполненные помечены.
    report = (out / "report.md").read_text(encoding="utf-8")
    for section in REQUIRED_SECTIONS:
        assert f"## {section}" in report
    assert "не выполнялось (smoke)" in report

    # Числа в Markdown совпадают с run.json (2–3 контрольных поля).
    assert f"| Документов | {run['documents']} |" in report
    assert f"| Чанков | {run['chunks_total']} |" in report
    assert f"{run['peak_rss_mb']:.2f}" in report
    # Метрика в отчёте округлена, но сверяется с полной точностью run.json.
    assert _report_metric(report, "text_coverage") == pytest.approx(
        run["integrity"]["text_coverage"], abs=1e-6
    )
    assert _report_metric(report, "ndcg@5") == pytest.approx(
        run["retrieval"]["ndcg@5"], abs=1e-6
    )
    # В run.json — полная точность; округление только при рендере Markdown.
    raw_run = (out / "run.json").read_text(encoding="utf-8")
    assert repr(run["retrieval"]["ndcg@5"]) in raw_run
    assert run["retrieval"]["ndcg@5"] != float(
        f"{run['retrieval']['ndcg@5']:.6f}"
    )

    # Сам прогон не поднимает весовой стек: смотрим **дельту** вокруг
    # run_smoke, иначе тест зависит от других тестов (rag_parser импортирует
    # torch при сборе из корня — AC-9).
    assert heavy_after == heavy_before, heavy_after - heavy_before


def test_smoke_run_in_clean_process_does_not_import_heavy_stack(
    tmp_path: Path,
) -> None:
    """AC-9: полный прогон в чистом процессе не импортирует torch/transformers."""
    completed = _run_smoke_in_clean_process(tmp_path)
    assert completed.returncode == 0, (completed.stdout, completed.stderr)
    assert completed.stdout.strip()
    assert (tmp_path / "subprocess-smoke" / "run.json").is_file()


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
        components = (
            timings["embedding_ms"]
            + timings["sparse_ms"]
            + timings["search_ms"]
            + timings["rerank_ms"]
        )
        assert timings["total_ms"] >= components  # REQ-7: total >= sum


def test_two_runs_are_bitwise_reproducible_on_stub(tmp_path: Path) -> None:
    first = run_smoke(tmp_path / "first")
    second = run_smoke(tmp_path / "second")

    # Сравниваем файлы с диска, а не in-memory объекты: ``run_id``,
    # ``peak_rss_mb`` и тайминги зависят от запуска и исключаются явно.
    first_run = read_json(tmp_path / "first" / "run.json")
    second_run = read_json(tmp_path / "second" / "run.json")
    volatile = {"run_id", "peak_rss_mb", "durations_ms"}
    first_stable = {k: v for k, v in first_run.items() if k not in volatile}
    second_stable = {k: v for k, v in second_run.items() if k not in volatile}
    assert first_stable == second_stable
    assert first_run["config_hash"] == second_run["config_hash"]
    assert first_run["hash_inputs"] == second_run["hash_inputs"]
    assert first_run["versions"] == second_run["versions"]
    assert first_run["configuration"] == second_run["configuration"]

    for field in ("integrity", "retrieval", "parent"):
        assert first.run[field] == second.run[field], field
    assert first.run["chunks_total"] == second.run["chunks_total"]

    first_rows = read_jsonl(tmp_path / "first" / "per_query.jsonl")
    second_rows = read_jsonl(tmp_path / "second" / "per_query.jsonl")
    assert [_hit_projection(row) for row in first_rows] == [
        _hit_projection(row) for row in second_rows
    ]


def test_config_hash_reflects_actual_stub_stack(tmp_path: Path) -> None:
    """M-3: хеш smoke — от фактических провайдеров (stub/64), не от Qwen."""
    out = tmp_path / "hash"
    run_smoke(out)
    run = read_json(out / "run.json")

    hash_inputs = run["hash_inputs"]
    assert hash_inputs["EMBEDDING_MODEL_NAME"] == "stub"
    assert hash_inputs["EMBEDDING_DIM"] == "64"
    assert hash_inputs["SPARSE_MODEL_NAME"] == "stub"

    cfg = EvalConfig()
    assert run["config_hash"] == config_hash(
        cfg, hash_inputs, chunker=run["configuration"]["chunker"]
    )
    # Смена размерности меняет хеш (ключ кэша индекса, REQ-11/ADR-009).
    changed = config_hash(
        cfg,
        {**hash_inputs, "EMBEDDING_DIM": "128"},
        chunker=run["configuration"]["chunker"],
    )
    assert changed != run["config_hash"]
    # Хеш дефолтных Qwen-настроек не совпадает с фактическим stub-прогоном.
    assert config_hash(
        cfg, chunker=run["configuration"]["chunker"]
    ) != run["config_hash"]


def test_cli_returns_zero_and_two(tmp_path: Path) -> None:
    from eval.cli import main

    out = tmp_path / "cli"
    assert main(["smoke", "--out", str(out)]) == 0
    assert (out / "run.json").is_file()

    not_a_dir = tmp_path / "file"
    not_a_dir.write_text("not a directory", encoding="utf-8")
    assert main(["smoke", "--out", str(not_a_dir)]) == 2
