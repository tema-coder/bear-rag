"""Offline unit-тесты `stand.scripts.reset_state` (S0-T1).

Qdrant подменяется фейком через `client_factory`, сеть/веса/БД не нужны.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from stand.scripts import reset_state


class FakeClient:
    def __init__(self, collections: dict[str, SimpleNamespace]) -> None:
        self._collections = dict(collections)
        self.deleted: list[str] = []

    def get_collections(self) -> SimpleNamespace:
        return SimpleNamespace(
            collections=[SimpleNamespace(name=name) for name in self._collections]
        )

    def get_collection(self, name: str) -> SimpleNamespace:
        return self._collections[name]

    def delete_collection(self, name: str) -> None:
        self.deleted.append(name)
        self._collections.pop(name, None)


def collection(points: int) -> SimpleNamespace:
    return SimpleNamespace(
        points_count=points,
        config=SimpleNamespace(
            params=SimpleNamespace(
                vectors={"dense": object()},
                sparse_vectors={"sparse": object()},
            )
        ),
    )


def factory_for(fake: FakeClient):
    calls: list[Any] = []

    def factory(args: Any) -> FakeClient:
        calls.append(args)
        return fake

    factory.calls = calls  # type: ignore[attr-defined]
    return factory


class FakeStdin:
    def __init__(self, tty: bool, answer: str = "") -> None:
        self._tty = tty
        self._answer = answer

    def isatty(self) -> bool:
        return self._tty

    def readline(self) -> str:
        return self._answer


def test_default_is_dry_run_and_prints_totals(capsys: pytest.CaptureFixture[str]) -> None:
    fake = FakeClient(_eight_collections(total=35358))
    factory = factory_for(fake)

    code = reset_state.main([], client_factory=factory)

    out = capsys.readouterr().out
    assert code == 0
    assert "mode=dry-run" in out
    assert "TOTAL collections=8 points=35358 to_delete=8" in out
    assert "dry-run: nothing deleted" in out
    assert fake.deleted == []
    assert len(factory.calls) == 1  # type: ignore[attr-defined]


def test_prefix_and_keep_protect_rag_dev(capsys: pytest.CaptureFixture[str]) -> None:
    fake = FakeClient(
        {
            "rag_eval_a": collection(10),
            "rag_stand_b": collection(20),
            "rag_dev": collection(5),
            "rag_0123456789abcdef": collection(7),
        }
    )

    code = reset_state.main(
        ["--dry-run", "--prefix", "rag_eval_", "--keep", "rag_dev"],
        client_factory=factory_for(fake),
    )

    out = capsys.readouterr().out
    assert code == 0
    assert "rag_eval_a" in out and "delete" in _line(out, "rag_eval_a")
    assert "rag_dev" in out and _line(out, "rag_dev").endswith("keep")
    assert _line(out, "rag_stand_b").endswith("keep")
    assert _line(out, "rag_0123456789abcdef").endswith("keep")
    assert fake.deleted == []


def test_apply_deletes_only_selected(capsys: pytest.CaptureFixture[str]) -> None:
    fake = FakeClient(
        {
            "rag_eval_a": collection(10),
            "rag_stand_b": collection(20),
            "rag_dev": collection(5),
        }
    )

    code = reset_state.main(["--apply", "--yes"], client_factory=factory_for(fake))

    out = capsys.readouterr().out
    assert code == 0
    assert fake.deleted == ["rag_eval_a", "rag_stand_b"]
    assert "rag_dev" not in fake.deleted
    assert "deleted_collections=2" in out


def test_apply_without_confirmation_in_non_tty(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeClient({"rag_eval_a": collection(10)})
    monkeypatch.setattr(sys, "stdin", FakeStdin(tty=False))

    code = reset_state.main(["--apply"], client_factory=factory_for(fake))

    err = capsys.readouterr().err
    assert code == 2
    assert "--yes" in err
    assert fake.deleted == []


def test_apply_interactive_confirmation_yes(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeClient({"rag_eval_a": collection(10)})
    monkeypatch.setattr(sys, "stdin", FakeStdin(tty=True, answer="y\n"))

    code = reset_state.main(["--apply"], client_factory=factory_for(fake))

    assert code == 0
    assert fake.deleted == ["rag_eval_a"]


def test_qdrant_unavailable_returns_3(capsys: pytest.CaptureFixture[str]) -> None:
    def factory(args: Any) -> Any:
        raise RuntimeError("connection refused")

    code = reset_state.main(["--dry-run"], client_factory=factory)

    captured = capsys.readouterr()
    assert code == 3
    assert "Qdrant unavailable" in captured.err


def test_api_key_is_not_printed(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    sentinel = "sentinel-secret-value"
    monkeypatch.setenv("QDRANT_API_KEY", sentinel)
    fake = FakeClient({"rag_eval_a": collection(10)})

    code = reset_state.main(["--dry-run"], client_factory=factory_for(fake))

    captured = capsys.readouterr()
    assert code == 0
    assert sentinel not in captured.out
    assert sentinel not in captured.err


def test_delete_model_without_apply_is_error(capsys: pytest.CaptureFixture[str]) -> None:
    fake = FakeClient({})

    code = reset_state.main(
        ["--delete-model", "milco-650m"], client_factory=factory_for(fake)
    )

    err = capsys.readouterr().err
    assert code == 2
    assert "--apply" in err
    assert fake.deleted == []


def test_delete_model_missing_manifest_is_clear_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = reset_state.main(
        [
            "--apply",
            "--yes",
            "--delete-model",
            "milco-650m",
            "--models-manifest",
            str(tmp_path / "configs" / "models.yaml"),
            "--repo-root",
            str(tmp_path),
        ],
        client_factory=factory_for(FakeClient({})),
    )

    err = capsys.readouterr().err
    assert code == 2
    assert "manifest not found" in err
    assert "collection cleanup works without it" in err


def test_delete_model_local_path(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    weights = tmp_path / "milco_test"
    weights.mkdir()
    (weights / "model.safetensors").write_text("stub", encoding="utf-8")
    manifest = tmp_path / "models.yaml"
    manifest.write_text(
        "schema_version: 1\n"
        "models:\n"
        "  - id: milco-test\n"
        "    role: sparse\n"
        "    provider: milco\n"
        "    source: local_path\n"
        "    path: milco_test\n",
        encoding="utf-8",
    )
    fake = FakeClient({})

    code = reset_state.main(
        [
            "--apply",
            "--yes",
            "--delete-model",
            "milco-test",
            "--models-manifest",
            str(manifest),
            "--repo-root",
            str(tmp_path),
        ],
        client_factory=factory_for(fake),
    )

    out = capsys.readouterr().out
    assert code == 0
    assert not weights.exists()
    assert "deleted_model=milco-test" in out


def test_delete_model_rejects_non_local_source(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest = tmp_path / "models.yaml"
    manifest.write_text(
        "models:\n"
        "  - id: qwen3\n"
        "    role: dense\n"
        "    provider: hf_transformers\n"
        "    source: hf\n"
        "    path: some/where\n",
        encoding="utf-8",
    )

    code = reset_state.main(
        [
            "--apply",
            "--yes",
            "--delete-model",
            "qwen3",
            "--models-manifest",
            str(manifest),
            "--repo-root",
            str(tmp_path),
        ],
        client_factory=factory_for(FakeClient({})),
    )

    err = capsys.readouterr().err
    assert code == 2
    assert "not a local_path model" in err


def test_unknown_model_id_lists_known_ids(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest = tmp_path / "models.yaml"
    manifest.write_text("models:\n  - id: known-model\n", encoding="utf-8")

    code = reset_state.main(
        [
            "--apply",
            "--yes",
            "--delete-model",
            "nope",
            "--models-manifest",
            str(manifest),
            "--repo-root",
            str(tmp_path),
        ],
        client_factory=factory_for(FakeClient({})),
    )

    err = capsys.readouterr().err
    assert code == 2
    assert "unknown model id" in err
    assert "known-model" in err


def test_hf_report_is_read_only_and_skips_qdrant(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    hf_cache = tmp_path / "hub"
    (hf_cache / "models--org--model").mkdir(parents=True)
    (tmp_path / "milco_300m").mkdir()

    def factory(args: Any) -> Any:
        raise AssertionError("Qdrant must not be contacted for --hf-report")

    code = reset_state.main(
        [
            "--hf-report",
            "--hf-cache",
            str(hf_cache),
            "--repo-root",
            str(tmp_path),
        ],
        client_factory=factory,
    )

    out = capsys.readouterr().out
    assert code == 0
    assert "models--org--model" in out
    assert "milco_300m" in out
    assert "read-only" in out


def test_delete_runs_only_with_apply(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    runs_dir = tmp_path / "runs"
    (runs_dir / "run-1").mkdir(parents=True)
    (runs_dir / "run-2").mkdir()
    fake = FakeClient({})

    dry_code = reset_state.main(
        ["--dry-run", "--delete-runs", "--runs-dir", str(runs_dir)],
        client_factory=factory_for(fake),
    )
    assert dry_code == 0
    assert (runs_dir / "run-1").exists()

    apply_code = reset_state.main(
        ["--apply", "--yes", "--delete-runs", "--runs-dir", str(runs_dir)],
        client_factory=factory_for(fake),
    )

    out = capsys.readouterr().out
    assert apply_code == 0
    assert not (runs_dir / "run-1").exists()
    assert not (runs_dir / "run-2").exists()
    assert "deleted_runs=2" in out


def test_dry_run_and_apply_are_mutually_exclusive(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = reset_state.main(
        ["--dry-run", "--apply"], client_factory=factory_for(FakeClient({}))
    )

    assert code == 2
    assert "not allowed with argument" in capsys.readouterr().err


def _line(output: str, name: str) -> str:
    for line in output.splitlines():
        if line.startswith(name):
            return line
    raise AssertionError(f"{name!r} not found in output:\n{output}")


def _eight_collections(total: int) -> dict[str, SimpleNamespace]:
    base, remainder = divmod(total, 8)
    return {
        f"rag_eval_{index}": collection(base + (1 if index < remainder else 0))
        for index in range(8)
    }
