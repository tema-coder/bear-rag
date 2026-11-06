"""Sparse-адаптеры: idf-query path и инварианты (REQ-M5)."""

from __future__ import annotations

import json
from pathlib import Path

from bear.infrastructure.models.manifest import ModelManifest
from bear.infrastructure.models.sparse_opensearch import (
    OpenSearchSparseEncoder,
    finalize_sparse,
)


class FakeTokenizer:
    def __call__(self, text: str, **kwargs: object) -> dict[str, list[int]]:
        return {"input_ids": [1, 2, 3]}

    def convert_ids_to_tokens(self, token_id: int) -> str:
        return {1: "▁alpha", 2: "beta", 3: "gamma"}[token_id]


def _encoder(tmp_path: Path) -> OpenSearchSparseEncoder:
    (tmp_path / "idf.json").write_text(
        json.dumps({"▁alpha": 2.0, "beta": 0.5, "gamma": 0.0}),
        encoding="utf-8",
    )
    entry = {
        "id": "sparse",
        "role": "sparse",
        "provider": "neural_sparse",
        "source": "local_path",
        "path": str(tmp_path),
        "dtype": "float32",
        "max_tokens": 128,
        "license": "Apache-2.0",
        "sha256": "a" * 64,
        "idf": True,
        "trust_remote_code": False,
        "enabled": True,
    }
    manifest = ModelManifest.model_validate({"schema_version": 1, "models": [entry]})
    encoder = OpenSearchSparseEncoder(manifest.models[0])
    encoder._tokenizer = FakeTokenizer()
    return encoder


def test_query_uses_idf_and_drops_zero_weights(tmp_path: Path) -> None:
    encoder = _encoder(tmp_path)

    vector = encoder._encode_query_sync("alpha beta gamma")

    assert vector.indices == (1, 2)
    assert vector.values == (2.0, 0.5)


def test_finalize_sparse_sorts_and_limits() -> None:
    vector = finalize_sparse({5: 1.0, 2: 3.0, 9: 2.0, 10: 0.0}, top_terms=2)

    assert vector.indices == (2, 9)
    assert vector.values == (3.0, 2.0)
    assert finalize_sparse({}, top_terms=2).indices == ()
