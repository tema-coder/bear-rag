"""Live-интеграция dense-провайдера Qwen3 (нужны веса и сеть).

Запускается только по явному маркеру::

    pytest -m integration rag_parser/tests/integration/test_qwen3_provider_live.py

Если веса не найдены в локальном HF-кэше, модуль пропускается целиком
(AC-10: offline-прогон ``-m "not integration"`` не грузит модели).
"""

from __future__ import annotations

import math

import pytest

MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"

pytestmark = pytest.mark.integration


def _weights_available() -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache
    except Exception:  # pragma: no cover - huggingface_hub ставится с transformers
        return False
    required = ("config.json", "model.safetensors")
    for filename in required:
        cached = try_to_load_from_cache(MODEL_NAME, filename)
        if not isinstance(cached, str):
            return False
    return True


if not _weights_available():
    pytest.skip(
        f"weights for {MODEL_NAME} are not cached locally",
        allow_module_level=True,
    )

pytest.importorskip("torch")
pytest.importorskip("transformers")


@pytest.fixture(scope="module")
def provider():
    from rag_parser.core.config import settings
    from rag_parser.infrastructure.embeddings.qwen3.provider import (
        Qwen3EmbeddingProvider,
    )

    return Qwen3EmbeddingProvider(settings)


def _norm(vector) -> float:  # noqa: ANN001
    return math.sqrt(sum(value * value for value in vector))


def test_info_reports_not_loaded_before_first_use() -> None:
    from rag_parser.core.config import settings
    from rag_parser.infrastructure.embeddings.qwen3.provider import (
        Qwen3EmbeddingProvider,
    )

    fresh = Qwen3EmbeddingProvider(settings)
    info = fresh.info()

    assert info.loaded is False
    assert info.provider == "qwen3"
    assert info.role == "dense"


def test_embed_dimension_norm_and_loaded_flag(provider) -> None:
    vector = provider.embed("Область применения настоящего стандарта.")
    info = provider.info()

    assert len(vector) == 1024
    assert _norm(vector) == pytest.approx(1.0, abs=1e-4)
    assert info.dimension == 1024
    assert info.loaded is True
    assert info.device in {"cpu", "cuda"}


def test_embed_query_differs_from_embed(provider) -> None:
    text = "порядок сертификации продукции"
    assert provider.embed_query(text) != provider.embed(text)


def test_embed_batch_preserves_length(provider) -> None:
    texts = ["первый пассаж", "второй пассаж", "третий пассаж"]
    vectors = provider.embed_batch(texts)

    assert len(vectors) == len(texts)
    assert all(len(vector) == 1024 for vector in vectors)
    assert all(_norm(vector) == pytest.approx(1.0, abs=1e-4) for vector in vectors)
