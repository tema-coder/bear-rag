"""Live-интеграция реранкера Qwen3 (нужны веса и сеть).

Запускается только по явному маркеру::

    pytest -m integration rag_parser/tests/integration/test_reranker_live.py

Если веса не найдены в локальном HF-кэше, модуль пропускается целиком
(AC-10: offline-прогон ``-m "not integration"`` не грузит модели).
"""

from __future__ import annotations

import pytest

MODEL_NAME = "Qwen/Qwen3-Reranker-0.6B"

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

QUERY = "Какой документ регулирует защиту персональных данных?"
RELEVANT = (
    "Федеральный закон о персональных данных регулирует обработку "
    "и защиту персональных данных граждан."
)
IRRELEVANT = "Инструкция по эксплуатации кофемашины: очистка, уход и декальцинация."


@pytest.fixture(scope="module")
def reranker():
    from rag_parser.core.config import settings
    from rag_parser.infrastructure.rerank.qwen3.provider import Qwen3Reranker

    return Qwen3Reranker(settings)


def test_info_reports_not_loaded_before_first_use() -> None:
    from rag_parser.core.config import settings
    from rag_parser.infrastructure.rerank.qwen3.provider import Qwen3Reranker

    fresh = Qwen3Reranker(settings)
    info = fresh.info()

    assert info.loaded is False
    assert info.provider == "qwen3"
    assert info.role == "rerank"
    assert info.dimension is None


def test_scores_shape_order_and_relevance(reranker) -> None:
    passages = [RELEVANT, IRRELEVANT, RELEVANT]

    scores = reranker.rerank(QUERY, passages)

    assert len(scores) == len(passages)
    assert all(0.0 <= score <= 1.0 for score in scores)
    # Порядок сохранён: одинаковые пассажи получают одинаковый скор.
    assert scores[0] == pytest.approx(scores[2], abs=1e-6)
    # На фиксированной тройке релевантный пассаж строго выше нерелевантного.
    assert scores[0] > scores[1]


def test_info_loaded_after_first_rerank(reranker) -> None:
    reranker.rerank(QUERY, [RELEVANT])

    info = reranker.info()
    assert info.loaded is True
    assert info.max_tokens is not None
    assert info.device in {"cpu", "cuda"}
