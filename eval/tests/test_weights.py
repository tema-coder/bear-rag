"""E5-T0b: отпечатки весов моделей (``weights_sha256``) и секция отчёта.

Тесты offline и на ``tmp_path``: HF-кэш эмулируется каталогами
``models--<org>--<name>/snapshots/<sha>/``, сеть не используется.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from eval.report.markdown import render_report
from eval.weights import model_weights, weights_fingerprint


def _repo_dir(cache: Path, model: str) -> Path:
    return cache / ("models--" + "--".join(model.split("/")))


def _make_snapshot(
    cache: Path,
    model: str,
    snapshot: str,
    files: dict[str, bytes],
    *,
    mtime: float | None = None,
) -> Path:
    path = _repo_dir(cache, model) / "snapshots" / snapshot
    path.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (path / name).write_bytes(content)
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


def _expected_digest(files: dict[str, bytes]) -> str:
    digest = hashlib.sha256()
    for name in sorted(files):
        digest.update(name.encode("utf-8"))
        digest.update(b"\x00")
        digest.update(hashlib.sha256(files[name]).hexdigest().encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _section(report: str, name: str) -> str:
    body = report.split(f"## {name}\n", 1)[1]
    return body.split("\n## ", 1)[0]


def test_weights_fingerprint_sha256_is_stable(tmp_path: Path) -> None:
    model = "org/dense-model"
    files = {
        "config.json": b"{}",
        "model.safetensors": b"x" * (1024 * 1024 + 7),
    }
    snapshot = _make_snapshot(tmp_path, model, "a" * 40, files)
    refs = _repo_dir(tmp_path, model) / "refs"
    refs.mkdir(parents=True, exist_ok=True)
    (refs / "main").write_text("a" * 40 + "\n", encoding="utf-8")

    first = weights_fingerprint(model, cache_dir=tmp_path)
    second = weights_fingerprint(model, cache_dir=tmp_path)

    assert first is not None and second is not None
    assert first["model"] == model
    assert first["snapshot"] == snapshot.name
    assert first["revision_ref"] == "a" * 40
    assert first["files"] == {
        name: hashlib.sha256(content).hexdigest()
        for name, content in files.items()
    }
    assert first["weights_sha256"] == _expected_digest(files)
    assert second["weights_sha256"] == first["weights_sha256"]


def test_weights_fingerprint_picks_latest_snapshot_by_mtime(
    tmp_path: Path,
) -> None:
    model = "org/dense-model"
    _make_snapshot(tmp_path, model, "zzz", {"w.bin": b"old"}, mtime=1_000.0)
    _make_snapshot(tmp_path, model, "aaa", {"w.bin": b"new"}, mtime=2_000.0)

    fingerprint = weights_fingerprint(model, cache_dir=tmp_path)

    assert fingerprint is not None
    assert fingerprint["snapshot"] == "aaa"
    assert fingerprint["files"]["w.bin"] == hashlib.sha256(b"new").hexdigest()


def test_weights_fingerprint_without_cache_returns_none(
    tmp_path: Path,
) -> None:
    with pytest.warns(RuntimeWarning):
        assert weights_fingerprint("org/absent", cache_dir=tmp_path) is None


def test_model_weights_skips_empty_names(tmp_path: Path) -> None:
    assert model_weights("", "", cache_dir=tmp_path) == {
        "embedding": None,
        "sparse": None,
    }


def test_report_has_weights_section(tmp_path: Path) -> None:
    _make_snapshot(
        tmp_path, "org/dense", "e" * 40, {"a.bin": b"dense", "b.json": b"{}"}
    )
    _make_snapshot(tmp_path, "org/sparse", "s" * 40, {"c.bin": b"sparse"})
    run: dict[str, Any] = {
        "run_id": "20261104T000000Z-aaaaaaaa",
        "embedder_model": "org/dense",
        "sparse_model": "org/sparse",
        "weights": model_weights("org/dense", "org/sparse", cache_dir=tmp_path),
    }

    report = render_report(run, title="Eval run x")
    section = _section(report, "Веса моделей")

    assert "| embedding | org/dense |" in section
    assert run["weights"]["embedding"]["weights_sha256"] in section
    assert "| sparse | org/sparse |" in section
    assert "| 2 |" in section  # число файлов dense-снапшота


def test_report_without_weights_prints_not_available() -> None:
    report = render_report(
        {"embedder_model": "org/dense", "sparse_model": "org/sparse"},
        title="Eval run x",
    )
    section = _section(report, "Веса моделей")
    assert "org/dense" in section
    assert "н/д" in section


def test_index_run_json_contains_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from eval.config import EvalConfig, EvalPaths
    from eval.store.collection import CollectionActuals
    from eval.store.index import _build_run

    cache = tmp_path / "hub"
    dense_files = {"model.safetensors": b"dense-weights"}
    sparse_files = {"idf.json": b"{}", "model.safetensors": b"sparse-weights"}
    _make_snapshot(cache, "org/dense", "d" * 40, dense_files)
    _make_snapshot(cache, "org/sparse", "s" * 40, sparse_files)
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(cache))

    datasets = tmp_path / "datasets"
    datasets.mkdir(parents=True)
    (datasets / "manifest.json").write_text("{}", encoding="utf-8")
    (datasets / "labels.jsonl").write_text("", encoding="utf-8")
    config = EvalConfig(
        paths=EvalPaths(root=tmp_path, datasets=datasets, results=tmp_path / "results")
    )
    dense_info = SimpleNamespace(
        model_name="org/dense",
        revision=None,
        device="cpu",
        dtype="float32",
        dimension=64,
    )
    sparse_info = SimpleNamespace(
        model_name="org/sparse",
        revision=None,
        device="cpu",
        dtype="float32",
    )
    stack = SimpleNamespace(
        embedding=SimpleNamespace(info=lambda: dense_info),
        sparse=SimpleNamespace(
            info=lambda: sparse_info,
            model_name="org/sparse",
            revision=None,
            device="cpu",
            dtype="float32",
        ),
        settings=SimpleNamespace(
            DEFAULT_TENANT_ID="t", DEFAULT_SPACE_ID="s", EMBEDDING_DIM=64
        ),
    )
    actual = CollectionActuals(
        name="rag_eval_" + "a" * 64,
        dim=64,
        distance="Cosine",
        sparse_present=True,
        sparse_modifier=None,
        hnsw_m=16,
        ef_construct=100,
        hnsw_ef=None,
        effective_ef=100,
        config_hash="a" * 64,
        metadata={},
        payload_indexes={},
        points_count=0,
        status="green",
        created_at=None,
        qdrant_server_version=None,
        local_mode=True,
    )

    run = _build_run(
        run_id="run-1",
        config=config,
        chunker="recursive",
        config_digest="a" * 64,
        collection=actual.name,
        cold=True,
        duration_s=1.0,
        documents_indexed=1,
        chunks_total=1,
        indexed=1,
        failed_documents=(),
        failures_total=0,
        actual=actual,
        stack=stack,
        session_id="eval-x",
        cleanup=False,
        isolation={},
    )

    assert run["weights"]["embedding"]["weights_sha256"] == _expected_digest(
        dense_files
    )
    assert run["weights"]["sparse"]["weights_sha256"] == _expected_digest(
        sparse_files
    )
