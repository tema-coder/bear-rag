"""Опциональный contract-тест на живом Qdrant (маркер ``integration``).

По умолчанию пропускается: сервер не обязателен. Включается
``BEAR_QDRANT_INTEGRATION=1``; URL — ``BEAR_QDRANT_URL`` (по умолчанию
``http://127.0.0.1:6333``). Коллекции не удаляются: используется уникальное
имя ``rag_stand_it_<hex>``, удаляются только точки документа в рамках
контракта.
"""

from __future__ import annotations

import asyncio
import os
from uuid import uuid4

import pytest
from qdrant_client import QdrantClient

from bear.infrastructure.vector.qdrant import QdrantVectorIndex
from bear.tests.contract.vector_index_contract import (
    make_spec,
    run_vector_index_contract,
)


@pytest.mark.integration
def test_qdrant_server_contract() -> None:
    if os.getenv("BEAR_QDRANT_INTEGRATION") != "1":
        pytest.skip("set BEAR_QDRANT_INTEGRATION=1 to run live Qdrant contract")

    client = QdrantClient(
        url=os.getenv("BEAR_QDRANT_URL", "http://127.0.0.1:6333"),
        timeout=5,
    )
    try:
        client.get_collections()
    except Exception:  # noqa: BLE001 - сервер не обязателен
        pytest.skip("Qdrant server is unavailable")

    collection = f"rag_stand_it_{uuid4().hex[:12]}"
    spec = make_spec(name=collection)
    index = QdrantVectorIndex(client, collection, spec)
    try:
        asyncio.run(run_vector_index_contract(index, spec))
    finally:
        client.close()
