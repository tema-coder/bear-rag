"""MILCO: remote-code/weights sha256 и offline-загрузка (REQ-M3, REQ-M10)."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import pytest

from bear.domain.errors import ConfigurationError
from bear.infrastructure.models.config import ModelRuntimeSettings
from bear.infrastructure.models.fingerprint import (
    remote_code_fingerprint,
    weights_fingerprint,
)
from bear.infrastructure.models.manifest import (
    REPO_ROOT,
    ModelManifest,
    load_manifest,
)
from bear.infrastructure.models.sparse_milco import MilcoSparseEncoder


def _build_model_dir(tmp_path: Path) -> Path:
    root = tmp_path / "milco_test"
    root.mkdir()
    (root / "milco.py").write_text("class MILCOModel:\n    pass\n", encoding="utf-8")
    (root / "pytorch_model.bin").write_bytes(b"fake-weights")
    (root / "config.json").write_text("{}", encoding="utf-8")
    return root


def _manifest_for(root: Path, *, weights_sha: str | None = None) -> ModelManifest:
    entry = {
        "id": "milco-test",
        "role": "sparse",
        "provider": "milco",
        "source": "local_path",
        "path": str(root),
        "dtype": "float32",
        "max_tokens": 128,
        "license": "unknown",
        "sha256": weights_sha or weights_fingerprint(root),
        "trust_remote_code": True,
        "remote_code_sha256": remote_code_fingerprint(root),
        "enabled": True,
    }
    return ModelManifest.model_validate({"schema_version": 1, "models": [entry]})


def test_remote_code_and_weights_fingerprints_are_deterministic(tmp_path: Path) -> None:
    root = _build_model_dir(tmp_path)

    code_before = remote_code_fingerprint(root)
    weights_before = weights_fingerprint(root)
    assert code_before == remote_code_fingerprint(root)
    assert weights_before == weights_fingerprint(root)
    # remote-code не входит в weights_fingerprint, но входит в свой отпечаток.
    (root / "extra.py").write_text("x = 1\n", encoding="utf-8")
    assert remote_code_fingerprint(root) != code_before
    assert weights_fingerprint(root) == weights_before


def test_verify_accepts_matching_remote_code(tmp_path: Path) -> None:
    root = _build_model_dir(tmp_path)
    encoder = MilcoSparseEncoder(_manifest_for(root).models[0])

    encoder.verify()

    assert encoder.remote_code_sha256() == remote_code_fingerprint(root)


def test_tampered_remote_code_is_rejected(tmp_path: Path) -> None:
    root = _build_model_dir(tmp_path)
    encoder = MilcoSparseEncoder(_manifest_for(root).models[0])
    (root / "milco.py").write_text("raise SystemExit('tampered')\n", encoding="utf-8")

    with pytest.raises(ConfigurationError, match="remote_code_sha256"):
        encoder.verify()


def test_weights_mismatch_is_rejected_when_enabled(tmp_path: Path) -> None:
    root = _build_model_dir(tmp_path)
    entry = _manifest_for(root, weights_sha="a" * 64).models[0]
    encoder = MilcoSparseEncoder(
        entry,
        ModelRuntimeSettings(verify_weights=True),
    )

    with pytest.raises(ConfigurationError, match="sha256"):
        encoder.verify()


def test_real_manifest_milco_hashes_are_pinned() -> None:
    manifest = load_manifest()
    for model_id in ("milco-300m", "milco-650m"):
        entry = manifest.get(model_id)
        assert entry is not None
        assert entry.sha256 != "internal"
        assert entry.remote_code_sha256 is not None
        assert len(entry.remote_code_sha256) == 64


INTEGRATION = os.environ.get("BEAR_MODEL_INTEGRATION") == "1"


@pytest.mark.integration
@pytest.mark.skipif(not INTEGRATION, reason="set BEAR_MODEL_INTEGRATION=1 to hash local weights")
def test_local_milco_fingerprints_match_manifest() -> None:
    manifest = load_manifest()
    for model_id, directory in (("milco-300m", "milco_300m"), ("milco-650m", "milco_650m")):
        root = REPO_ROOT / directory
        if not root.is_dir():
            pytest.skip(f"{directory} is absent")
        entry = manifest.get(model_id)
        assert entry is not None
        assert weights_fingerprint(root) == entry.sha256
        assert remote_code_fingerprint(root) == entry.remote_code_sha256


@pytest.mark.integration
@pytest.mark.skipif(not INTEGRATION, reason="set BEAR_MODEL_INTEGRATION=1 to load weights")
def test_resolve_dense_switch_changes_dimension_and_unloads() -> None:
    from bear.infrastructure.models.resolver import ModelResolver

    resolver = ModelResolver(load_manifest())
    qwen = resolver.resolve_dense("qwen3-embedding-0.6b")
    qwen_vector = asyncio.run(qwen.embed("hello"))
    assert len(qwen_vector) == 1024

    minilm = resolver.resolve_dense("minilm-l6-v2")
    minilm_vector = asyncio.run(minilm.embed("hello"))

    assert len(minilm_vector) == 384
    assert qwen.info().loaded is False
    assert minilm.info().loaded is True
