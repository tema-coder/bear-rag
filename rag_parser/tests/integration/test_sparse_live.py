"""Live-интеграция learned-sparse энкодера (нужны веса и сеть).

Запускается только по явному маркеру::

    pytest -m integration rag_parser/tests/integration/test_sparse_live.py

Если веса дефолтной модели (Apache-2.0
``opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1``)
не найдены в локальном HF-кэше, модуль пропускается целиком: offline-прогон
``-m "not integration"`` не грузит модели (AC-4, REQ-10).
"""

from __future__ import annotations

import os

import pytest

MODEL_NAME = "opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1"

pytestmark = pytest.mark.integration


def _weights_available() -> bool:
    """M-01: ``.bin`` доступен только за явным флагом ``ALLOW_PICKLE_WEIGHTS=1``.

    ``transformers`` для ``pytorch_model.bin`` идёт через ``torch.load``, то
    есть по pickle-пути десериализации. Предпочтительный формат —
    ``model.safetensors``; pickle-веса считаются «доступными» только по
    явному opt-in, чтобы интеграционный прогон не подхватывал их молча.
    """
    try:
        from huggingface_hub import try_to_load_from_cache
    except Exception:  # pragma: no cover - huggingface_hub ставится с transformers
        return False
    if not isinstance(try_to_load_from_cache(MODEL_NAME, "config.json"), str):
        return False
    if isinstance(try_to_load_from_cache(MODEL_NAME, "model.safetensors"), str):
        return True
    if os.environ.get("ALLOW_PICKLE_WEIGHTS") == "1":
        return isinstance(try_to_load_from_cache(MODEL_NAME, "pytorch_model.bin"), str)
    return False


if not _weights_available():
    pytest.skip(
        f"weights for {MODEL_NAME} are not cached locally "
        "(safetensors required; set ALLOW_PICKLE_WEIGHTS=1 to allow .bin)",
        allow_module_level=True,
    )

pytest.importorskip("torch")
pytest.importorskip("transformers")


@pytest.fixture(scope="module")
def encoder():
    """Энкодер с дефолтными настройками (``SPARSE_PROVIDER=neural_sparse``)."""
    from rag_parser.core.config import settings
    from rag_parser.infrastructure.sparse.neural_sparse import NeuralSparseEncoder

    assert settings.SPARSE_PROVIDER == "neural_sparse"
    return NeuralSparseEncoder(settings, provider="neural_sparse")


def _assert_invariants(vector) -> None:  # noqa: ANN001
    assert len(vector.indices) == len(vector.values)
    assert list(vector.indices) == sorted(set(vector.indices))
    assert all(value > 0.0 for value in vector.values)
    assert len(vector.indices) <= 256


def test_info_reports_not_loaded_before_first_use() -> None:
    from rag_parser.core.config import settings
    from rag_parser.infrastructure.sparse.neural_sparse import NeuralSparseEncoder

    fresh = NeuralSparseEncoder(settings, provider="neural_sparse")
    info = fresh.info()

    assert info.loaded is False
    assert info.role == "sparse"
    assert info.provider == "neural_sparse"
    assert info.dimension is None
    assert info.max_tokens == settings.SPARSE_MAX_TOKENS


def test_encode_returns_non_empty_vector(encoder) -> None:
    vector = encoder.encode("Область применения настоящего стандарта.")

    assert vector.indices, "learned sparse должен давать непустой вектор"
    _assert_invariants(vector)
    assert encoder.info().loaded is True


def test_encode_batch_preserves_order_and_invariants(encoder) -> None:
    texts = [
        "Порядок сертификации продукции.",
        "Правила маркировки изделий.",
        "Сроки хранения документов.",
    ]
    vectors = encoder.encode_batch(texts)

    assert len(vectors) == len(texts)
    for vector in vectors:
        _assert_invariants(vector)
        assert vector.indices
    # Тексты разные — векторы не должны совпадать полностью.
    assert len({vector.indices for vector in vectors}) == len(texts)


def test_encode_query_uses_static_idf(encoder) -> None:
    vector = encoder.encode_query("порядок сертификации продукции")

    # Официальный query-энкодер опирается на idf.json: проверяем инварианты,
    # а не конкретные веса.
    _assert_invariants(vector)
