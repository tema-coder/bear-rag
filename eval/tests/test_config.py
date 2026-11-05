"""Тесты конфига: ``EvalConfig``, ``config_hash``, ``run_id`` (REQ-11, REQ-14)."""

from __future__ import annotations

import importlib.metadata
import json
import os
import subprocess
import sys
from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import eval.config as eval_config
from eval.config import (
    HASH_KEYS,
    EvalConfig,
    EvalPaths,
    canonical_json,
    collection_schema,
    config_hash,
    make_run_id,
    parser_version,
)
from eval.errors import EvalConfigError

#: ``eval/tests/test_config.py`` → ``eval/tests`` → ``eval`` → корень репозитория.
REPO_ROOT = Path(__file__).resolve().parents[2]

#: Секреты, которые не должны попадать в ``config_hash`` (Security NFR).
SECRET_VARS = {"HF_TOKEN": "hf-secret-value", "QDRANT_API_KEY": "qdrant-secret-value"}


def _subprocess_hash(env: dict[str, str] | None = None) -> str:
    """Считает ``config_hash`` в отдельном процессе и возвращает hex-строку."""
    script = (
        "import sys\n"
        f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
        "from eval.config import EvalConfig, config_hash\n"
        "print(config_hash(EvalConfig(), {}))\n"
    )
    process_env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"HF_TOKEN", "QDRANT_API_KEY"}
    }
    process_env["PYTHONPATH"] = str(REPO_ROOT)
    if env:
        process_env.update(env)
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=process_env,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


# --- EvalConfig -------------------------------------------------------------


def test_defaults_match_spec() -> None:
    config = EvalConfig()
    assert config.seed == 42
    assert config.chunkers == ("recursive", "token")
    assert config.chunk_size == 200
    assert config.overlap == 50
    assert config.top_k == 20
    assert config.prefetch == 50
    assert config.rrf_k == 60
    assert config.use_rerank is False
    assert config.max_rerank_candidates == (20, 30, 50)
    assert config.paths.root == eval_config.EVAL_ROOT
    assert config.paths.datasets == eval_config.EVAL_ROOT / "datasets" / "local"
    assert config.paths.results == eval_config.EVAL_ROOT / "results"
    assert config.labels_path == config.paths.datasets / "labels.jsonl"
    assert config.manifest_path == config.paths.datasets / "manifest.json"


def test_config_is_frozen() -> None:
    config = EvalConfig()
    with pytest.raises(FrozenInstanceError):
        config.seed = 1  # type: ignore[misc]


def test_config_normalizes_lists_to_tuples_without_mutating_input() -> None:
    chunkers = ["recursive"]
    candidates = [20, 30]
    config = EvalConfig(chunkers=chunkers, max_rerank_candidates=candidates)
    assert config.chunkers == ("recursive",)
    assert config.max_rerank_candidates == (20, 30)
    assert chunkers == ["recursive"]
    assert candidates == [20, 30]


def test_paths_accept_mapping() -> None:
    config = EvalConfig(
        paths={
            "root": Path("/tmp/eval"),
            "datasets": Path("/tmp/eval/datasets/local"),
            "results": Path("/tmp/eval/results"),
        }
    )
    assert isinstance(config.paths, EvalPaths)
    assert config.labels_path == Path("/tmp/eval/datasets/local/labels.jsonl")


def test_paths_must_be_eval_paths_or_mapping() -> None:
    with pytest.raises(EvalConfigError):
        EvalConfig(paths="/tmp/eval")  # type: ignore[arg-type]


def test_labels_and_manifest_follow_custom_paths(eval_paths) -> None:
    config = EvalConfig(paths=eval_paths)
    assert config.labels_path == eval_paths.datasets / "labels.jsonl"
    assert config.manifest_path == eval_paths.datasets / "manifest.json"


@pytest.mark.parametrize(
    "overrides",
    [
        {"seed": -1},
        {"chunkers": ()},
        {"chunkers": ("",)},
        {"chunk_size": 0},
        {"chunk_size": -10},
        {"overlap": -1},
        {"overlap": 200},
        {"top_k": 0},
        {"prefetch": 0},
        {"prefetch": 5, "top_k": 20},
        {"rrf_k": 0},
        {"max_rerank_candidates": ()},
        {"max_rerank_candidates": (0, 30)},
    ],
)
def test_invalid_config_raises(overrides: dict) -> None:
    with pytest.raises(EvalConfigError):
        EvalConfig(**overrides)


def test_config_error_is_value_error() -> None:
    """ТЗ требует ``ValueError`` для запрещённых значений."""
    assert issubclass(EvalConfigError, ValueError)
    with pytest.raises(ValueError):
        EvalConfig(chunk_size=0)


def test_use_rerank_must_be_bool() -> None:
    with pytest.raises(EvalConfigError):
        EvalConfig(use_rerank="no")  # type: ignore[arg-type]


# --- canonical_json ---------------------------------------------------------


def test_canonical_json_is_sorted_compact_utf8() -> None:
    assert canonical_json({"b": 1, "a": 2}) == b'{"a":2,"b":1}'
    assert canonical_json({"a": "ёж"}) == '{"a":"ёж"}'.encode()
    assert canonical_json([1, 2.5, None, False]) == b"[1,2.5,null,false]"
    assert canonical_json({}) == b"{}"


def test_canonical_json_is_deterministic() -> None:
    value = {"z": [1, 2, {"b": "ё", "a": None}], "a": True}
    assert canonical_json(value) == canonical_json(value)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_canonical_json_rejects_non_finite(bad: float) -> None:
    with pytest.raises(ValueError):
        canonical_json({"x": bad})
    with pytest.raises(ValueError):
        canonical_json([bad])


def test_canonical_json_rejects_unsupported_types() -> None:
    with pytest.raises(EvalConfigError):
        canonical_json({"x": object()})


# --- config_hash ------------------------------------------------------------


def test_collection_schema_contract() -> None:
    from rag_parser.infrastructure.vector_store.schema import PAYLOAD_KEYS

    assert collection_schema() == {
        "payload_keys": sorted(PAYLOAD_KEYS),
        "dense": "dense",
        "sparse": "sparse",
        "distance": "Cosine",
        "sparse_idf": False,
    }


def test_hash_payload_has_exactly_ten_tz_keys() -> None:
    payload = eval_config._hash_payload(EvalConfig(), {})
    assert len(payload) == 10
    assert tuple(sorted(payload)) == HASH_KEYS
    assert set(HASH_KEYS) == {
        "parser_version",
        "chunker",
        "chunk_size",
        "overlap",
        "embedder_model",
        "embedder_revision",
        "sparse_model",
        "sparse_revision",
        "embedding_dim",
        "collection_schema",
    }


def test_config_hash_is_sha256_hex() -> None:
    digest = config_hash(EvalConfig(), {})
    assert len(digest) == 64
    assert all(char in "0123456789abcdef" for char in digest)


def test_config_hash_is_stable_within_process() -> None:
    assert config_hash(EvalConfig(), {}) == config_hash(EvalConfig(), {})


def test_config_hash_is_stable_between_processes() -> None:
    in_process = config_hash(EvalConfig(), {})
    first = _subprocess_hash()
    second = _subprocess_hash()
    assert first == second == in_process


def test_config_hash_ignores_secrets() -> None:
    base = config_hash(EvalConfig(), {})
    swapped = {
        "HF_TOKEN": "another-hf-token",
        "QDRANT_API_KEY": "another-qdrant-key",
    }
    assert config_hash(EvalConfig(), SECRET_VARS) == base
    assert config_hash(EvalConfig(), swapped) == base
    payload = json.dumps(eval_config._hash_payload(EvalConfig(), SECRET_VARS))
    assert "hf-secret-value" not in payload
    assert "qdrant-secret-value" not in payload
    assert "HF_TOKEN" not in payload
    assert "QDRANT_API_KEY" not in payload


def test_config_hash_does_not_mutate_env_mapping() -> None:
    env = dict(SECRET_VARS, EMBEDDING_DIM="512")
    snapshot = dict(env)
    config_hash(EvalConfig(), env)
    assert env == snapshot


def test_config_hash_ignores_unrelated_env() -> None:
    base = config_hash(EvalConfig(), {})
    assert config_hash(EvalConfig(), {"UNRELATED": "x", "PATH": "/usr/bin"}) == base


def test_config_hash_changes_with_chunk_size() -> None:
    base = config_hash(EvalConfig(), {})
    assert config_hash(replace(EvalConfig(), chunk_size=400), {}) != base
    assert config_hash(replace(EvalConfig(), overlap=10), {}) != base
    assert config_hash(replace(EvalConfig(), chunkers=("token",)), {}) != base


@pytest.mark.parametrize(
    "env",
    [
        {"EMBEDDING_MODEL_NAME": "eval-test/not-a-real-embedder"},
        {"EMBEDDING_DIM": "512"},
        {"EMBEDDING_REVISION": "eval-test-revision"},
        {"SPARSE_MODEL_NAME": "eval-test/not-a-real-sparse"},
        {"SPARSE_REVISION": "eval-test-sparse-revision"},
    ],
)
def test_config_hash_changes_with_model_env(env: dict[str, str]) -> None:
    base = config_hash(EvalConfig(), {})
    assert config_hash(EvalConfig(), env) != base


def test_config_hash_differs_for_sparse_models() -> None:
    """E7-T2: opensearch / milco_300m / milco_650m → три разных ``config_hash``.

    Хеш уже включает ``SPARSE_MODEL_NAME``/``SPARSE_REVISION`` (REQ-11), поэтому
    три sparse-модели получают разные коллекции ``rag_eval_<hash>`` без правок
    хешера. Revision — ``local-<weights_sha256[:12]>`` локального снапшота.
    """
    variants = {
        "opensearch": {
            "SPARSE_MODEL_NAME": (
                "opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1"
            ),
            "SPARSE_REVISION": "main",
        },
        "milco_300m": {
            "SPARSE_MODEL_NAME": "milco_300m",
            "SPARSE_REVISION": "local-f2dcb75387b6",
        },
        "milco_650m": {
            "SPARSE_MODEL_NAME": "milco_650m",
            "SPARSE_REVISION": "local-94182ad48de5",
        },
    }
    digests = {
        name: config_hash(EvalConfig(), env) for name, env in variants.items()
    }
    assert len(set(digests.values())) == 3
    payloads = {
        name: eval_config._hash_payload(EvalConfig(), env)["sparse_model"]
        for name, env in variants.items()
    }
    assert payloads == {
        "opensearch": variants["opensearch"]["SPARSE_MODEL_NAME"],
        "milco_300m": "milco_300m",
        "milco_650m": "milco_650m",
    }


def test_config_hash_changes_with_collection_schema(monkeypatch) -> None:
    base = config_hash(EvalConfig(), {})
    patched = collection_schema()
    patched = {**patched, "payload_keys": [*patched["payload_keys"], "extra_key"]}
    monkeypatch.setattr(eval_config, "collection_schema", lambda: patched)
    assert config_hash(EvalConfig(), {}) != base


def test_config_hash_changes_with_single_chunker_argument() -> None:
    base = config_hash(EvalConfig(), {})
    recursive = config_hash(EvalConfig(), {}, chunker="recursive")
    token = config_hash(EvalConfig(), {}, chunker="token")
    assert len({base, recursive, token}) == 3


def test_config_hash_ignores_run_only_settings() -> None:
    """seed/top_k/prefetch/пути/rerank — не ключи ТЗ REQ-11."""
    base = config_hash(EvalConfig(), {})
    other_paths = EvalPaths(
        root=Path("/tmp/eval"),
        datasets=Path("/tmp/eval/datasets/local"),
        results=Path("/tmp/eval/results"),
    )
    changed = replace(
        EvalConfig(),
        seed=7,
        top_k=5,
        prefetch=10,
        rrf_k=100,
        use_rerank=True,
        max_rerank_candidates=(20,),
        paths=other_paths,
    )
    assert config_hash(changed, {}) == base


def test_config_hash_rejects_bad_input() -> None:
    with pytest.raises(EvalConfigError):
        config_hash({"seed": 42}, {})  # type: ignore[arg-type]


def test_config_hash_rejects_invalid_env_override() -> None:
    with pytest.raises(EvalConfigError):
        config_hash(EvalConfig(), {"EMBEDDING_DIM": "not-a-number"})


# --- run_id ----------------------------------------------------------------


def test_make_run_id_utc_seconds_and_hash_prefix() -> None:
    digest = "0123456789abcdef" * 4
    moment = datetime(2026, 11, 2, 3, 4, 5, tzinfo=timezone.utc)
    assert make_run_id(moment, digest) == "20261102T030405Z-01234567"


def test_make_run_id_drops_microseconds_and_converts_timezone() -> None:
    digest = "abcdef0123456789" * 4
    moment = datetime(2026, 11, 2, 6, 4, 5, 987654, tzinfo=timezone(timedelta(hours=3)))
    assert make_run_id(moment, digest) == "20261102T030405Z-abcdef01"


def test_make_run_id_treats_naive_datetime_as_utc() -> None:
    digest = "fedcba9876543210" * 4
    assert make_run_id(datetime(2026, 11, 2, 3, 4, 5), digest) == (
        "20261102T030405Z-fedcba98"
    )


@pytest.mark.parametrize("bad_hash", ["", "short", "zzzzzzzz", "0123"])
def test_make_run_id_rejects_bad_hash(bad_hash: str) -> None:
    with pytest.raises(EvalConfigError):
        make_run_id(datetime(2026, 11, 2, tzinfo=timezone.utc), bad_hash)


def test_make_run_id_rejects_non_datetime() -> None:
    with pytest.raises(EvalConfigError):
        make_run_id("2026-11-02", "0123456789abcdef")


# --- parser_version --------------------------------------------------------


def test_parser_version_falls_back_to_unversioned(monkeypatch) -> None:
    def missing(name: str) -> str:
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", missing)
    assert parser_version() == "unversioned"
    # Хеш не падает без метаданных пакета.
    assert len(config_hash(EvalConfig(), {})) == 64


def test_parser_version_reads_distribution_metadata(monkeypatch) -> None:
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "9.9.9")
    assert parser_version() == "9.9.9"
