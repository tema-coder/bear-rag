"""Чистые helpers Qwen3-Reranker без весов (REQ-M6)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

from bear.infrastructure.models.manifest import ModelManifest
from bear.infrastructure.models.rerank_qwen3 import (
    ANSWER_SUFFIX,
    Qwen3Reranker,
    _answer_token_id,
    build_explicit_prompt,
    truncate_keeping_suffix,
)


def _reranker() -> Qwen3Reranker:
    entry = {
        "id": "rerank",
        "role": "rerank",
        "provider": "qwen3_reranker",
        "source": "local_path",
        "path": "/tmp/does-not-load",
        "dtype": "float32",
        "max_tokens": 2048,
        "license": "Apache-2.0",
        "sha256": "a" * 64,
        "trust_remote_code": False,
        "enabled": True,
    }
    manifest = ModelManifest.model_validate({"schema_version": 1, "models": [entry]})
    return Qwen3Reranker(manifest.models[0])


def test_explicit_prompt_has_markers_and_answer_suffix() -> None:
    prompt = build_explicit_prompt("q", "d", "instruct")

    assert "<Instruct>: instruct" in prompt
    assert "<Query>: q" in prompt
    assert "<Document>: d" in prompt
    assert prompt.endswith(ANSWER_SUFFIX)


def test_truncate_keeps_suffix_at_the_end() -> None:
    result = truncate_keeping_suffix([1, 2, 3, 4], [9, 10], max_tokens=4)

    assert result == [1, 2, 9, 10]
    assert result[-2:] == [9, 10]


def test_answer_token_id_uses_tokenizer_or_fallback() -> None:
    tokenizer = SimpleNamespace(
        convert_tokens_to_ids=lambda word: 42,
        unk_token_id=0,
    )
    assert _answer_token_id(tokenizer, "yes", fallback=9693) == 42

    unknown = SimpleNamespace(
        convert_tokens_to_ids=lambda word: 0,
        unk_token_id=0,
        encode=lambda word, add_special_tokens=False: [7],
    )
    assert _answer_token_id(unknown, "yes", fallback=9693) == 7


def test_empty_passages_do_not_load_model() -> None:
    reranker = _reranker()

    assert asyncio.run(reranker.rerank("query", [])) == []
    assert reranker.info().loaded is False
