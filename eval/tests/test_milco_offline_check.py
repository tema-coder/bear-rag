"""E7-T1b: offline-проверка remote-code MILCO-300m (без torch и сети).

Проверяются: пины ревизий/sha256, «хороший/битый/отсутствующий» файл на
``tmp_path``, ранний ``status="unavailable"`` у preflight без кэша и то, что
новый путь не содержит сетевых вызовов. Реальный HF-кэш не читается.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from eval.harness import milco_offline_check
from eval.harness.milco_offline_check import (
    EXPECTED_REMOTE_CODE,
    check_offline_remote_code,
)
from eval.harness.milco_preflight import run_preflight
from eval.sparse_milco import canonical_milco_alias, is_milco_model

_FAKE_REPO = "Alibaba-NLP/new-impl"
_FAKE_REVISION = "a" * 40
_FAKE_FILE = "configuration.py"
_FAKE_CONTENT = b"# offline remote-code\n"


def _fake_spec() -> tuple[tuple[str, str, str, str], ...]:
    return (
        (
            _FAKE_REPO,
            _FAKE_REVISION,
            _FAKE_FILE,
            hashlib.sha256(_FAKE_CONTENT).hexdigest(),
        ),
    )


def _seed(root: Path, content: bytes = _FAKE_CONTENT) -> Path:
    path = (
        root
        / ("models--" + _FAKE_REPO.replace("/", "--"))
        / "snapshots"
        / _FAKE_REVISION
        / _FAKE_FILE
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


@pytest.fixture()
def fake_requirement(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        milco_offline_check,
        "OFFLINE_REMOTE_CODE_REQUIRED",
        {"300m": _fake_spec()},
    )


def test_expected_remote_code_is_pinned() -> None:
    assert len(EXPECTED_REMOTE_CODE) == 3
    revisions = {revision for _, revision, _, _ in EXPECTED_REMOTE_CODE}
    assert revisions == {
        "40ced75c3017eb27626c9d4ea981bde21a2662f4",
        "9bbca17d9273fd0d03d5725c7a4b0f6b45142062",
    }
    for repo, revision, name, sha256 in EXPECTED_REMOTE_CODE:
        assert repo in ("Alibaba-NLP/new-impl", "Alibaba-NLP/gte-multilingual-base")
        assert revision and name
        assert len(sha256) == 64
        int(sha256, 16)  # валидный hex


def test_good_file_has_expected_sha256(
    tmp_path: Path, fake_requirement: None
) -> None:
    _seed(tmp_path)

    report = check_offline_remote_code("300m", cache_dir=tmp_path)

    assert report["required"] is True
    assert report["ok"] is True
    assert report["problems"] == []
    assert report["cache_dir"] == str(tmp_path)
    record = report["files"][0]
    assert set(record) >= {
        "repo",
        "revision",
        "file",
        "sha256",
        "present",
        "sha256_ok",
    }
    assert record["present"] is True
    assert record["sha256_ok"] is True
    assert record["actual_sha256"] == record["sha256"]


def test_broken_file_is_reported(
    tmp_path: Path, fake_requirement: None
) -> None:
    _seed(tmp_path, content=b"tampered")

    report = check_offline_remote_code("300m", cache_dir=tmp_path)

    assert report["ok"] is False
    record = report["files"][0]
    assert record["present"] is True
    assert record["sha256_ok"] is False
    assert record["actual_sha256"] != record["sha256"]
    assert any("sha256" in problem for problem in report["problems"])


def test_missing_file_is_reported(
    tmp_path: Path, fake_requirement: None
) -> None:
    report = check_offline_remote_code("300m", cache_dir=tmp_path)

    assert report["ok"] is False
    record = report["files"][0]
    assert record["present"] is False
    assert record["sha256_ok"] is False
    assert record["actual_sha256"] is None
    assert any("отсутствует" in problem for problem in report["problems"])


def test_650m_does_not_require_remote_code(tmp_path: Path) -> None:
    report = check_offline_remote_code("650m", cache_dir=tmp_path)

    assert report["required"] is False
    assert report["ok"] is True
    assert report["files"] == []


def test_preflight_300m_missing_cache_is_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_requirement: None
) -> None:
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(tmp_path / "empty-hub"))
    model_dir = tmp_path / "milco_300m"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    out_dir = tmp_path / "out"

    report = run_preflight(str(model_dir), out_dir=out_dir)

    assert report["status"] == "unavailable"
    assert report["reason"] == "missing_offline_remote_code"
    assert report["offline_remote_code"]["ok"] is False
    assert report["offline_remote_code"]["problems"]
    assert report["load_seconds"] == 0.0
    assert "device" not in report
    written = json.loads(
        (out_dir / "milco_preflight_300m.json").read_text(encoding="utf-8")
    )
    assert written["reason"] == "missing_offline_remote_code"


def test_preflight_300m_missing_cache_does_not_import_torch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_requirement: None
) -> None:
    import subprocess
    import sys

    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(tmp_path / "empty-hub"))
    model_dir = tmp_path / "milco_300m"
    model_dir.mkdir()
    script = (
        "import sys\n"
        "from pathlib import Path\n"
        "from eval.harness.milco_preflight import run_preflight\n"
        "report = run_preflight(sys.argv[1], out_dir=Path(sys.argv[2]))\n"
        "assert report['status'] == 'unavailable', report['status']\n"
        "assert 'torch' not in sys.modules, 'torch imported'\n"
        "assert 'sentence_transformers' not in sys.modules\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script, str(model_dir), str(tmp_path / "out")],
        cwd=str(Path(__file__).resolve().parents[2]),
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


def test_aliases_for_300m_are_intact() -> None:
    assert canonical_milco_alias("300m") == "300m"
    assert canonical_milco_alias("milco_300m") == "300m"
    assert canonical_milco_alias("omai-research/milco-300m") == "300m"
    assert is_milco_model("milco_300m") is True


@pytest.mark.parametrize(
    "relative",
    [
        "harness/milco_offline_check.py",
        "harness/milco_preflight.py",
        "sparse_milco.py",
    ],
)
def test_offline_path_has_no_network_calls(relative: str) -> None:
    source = (Path(__file__).resolve().parents[1] / relative).read_text(
        encoding="utf-8"
    )
    for forbidden in (
        "import requests",
        "urllib",
        "hf_hub_download",
        "snapshot_download",
        "urlopen",
    ):
        assert forbidden not in source, f"{relative}: {forbidden}"
