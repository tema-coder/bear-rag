"""Адаптеры Infinity: dense/sparse embeddings и rerank (REQ-B11).

Один HTTP-клиент ``httpx.AsyncClient`` на адаптер. Таймауты и retries
задаются настройками; любой транспортный сбой, таймаут, 5xx и некорректный
ответ транслируются в ``ModelUnavailableError`` без URL, ключей и тела
ответа. Режимы ``BEAR_*_MODE`` выбираются в composition root без fallback.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from typing import Any

import httpx

from bear.domain.entities import ModelDescriptor, SparseVector
from bear.domain.errors import ModelUnavailableError

__all__ = [
    "InfinityEmbeddingProvider",
    "InfinityReranker",
    "InfinitySparseEncoder",
]

_MAX_ERROR_TEXT = 200


def _numbers(values: Any, *, field: str) -> list[float]:
    if not isinstance(values, (list, tuple)):
        raise ModelUnavailableError(f"invalid {field} in model response")
    try:
        return [float(value) for value in values]
    except (TypeError, ValueError) as exc:
        raise ModelUnavailableError(f"invalid {field} in model response") from exc


def _ordered_entries(payload: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    data = payload.get("data")
    if not isinstance(data, list) or not data:
        raise ModelUnavailableError("model response has no data")
    entries = [entry for entry in data if isinstance(entry, Mapping)]
    if len(entries) != len(data):
        raise ModelUnavailableError("model response has malformed data")
    if any("index" in entry for entry in entries):
        try:
            entries = sorted(entries, key=lambda item: int(item.get("index", 0)))
        except (TypeError, ValueError) as exc:
            raise ModelUnavailableError("model response has invalid index") from exc
    return entries


def _sparse_from_entry(entry: Mapping[str, Any]) -> SparseVector:
    raw = (
        entry.get("sparse")
        or entry.get("sparse_embedding")
        or entry.get("embedding")
        or entry.get("sparse_vector")
    )
    if isinstance(raw, Mapping):
        indices = raw.get("indices")
        values = raw.get("values")
        if indices is None or values is None:
            raise ModelUnavailableError("sparse response lacks indices/values")
        return SparseVector(
            indices=tuple(int(index) for index in indices),
            values=tuple(float(value) for value in values),
        )
    if isinstance(raw, (list, tuple)):
        pairs: list[tuple[int, float]] = []
        for item in raw:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise ModelUnavailableError("invalid sparse response format")
            pairs.append((int(item[0]), float(item[1])))
        return SparseVector(
            indices=tuple(index for index, _ in pairs),
            values=tuple(value for _, value in pairs),
        )
    raise ModelUnavailableError("model response has no sparse vector")


class _InfinityBase:
    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        model: str,
        descriptor: ModelDescriptor,
        timeout_s: float = 30.0,
        max_retries: int = 2,
        retry_backoff_s: float = 0.0,
    ) -> None:
        if not model.strip():
            raise ValueError("Infinity model name must be non-empty")
        self._client = client
        self._model = model
        self._descriptor = descriptor
        self._timeout = float(timeout_s)
        self._max_retries = int(max_retries)
        self._retry_backoff_s = float(retry_backoff_s)

    def info(self) -> ModelDescriptor:
        return self._descriptor

    async def _post(self, path: str, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        last_error: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                response = await self._client.post(
                    path,
                    json=dict(payload),
                    timeout=self._timeout,
                )
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = exc
                if attempt < self._max_retries:
                    await self._backoff()
                    continue
                raise ModelUnavailableError(
                    "model service is unavailable",
                    role=self._descriptor.role.value,
                    model_name=self._descriptor.id,
                ) from None

            status = int(response.status_code)
            if status >= 500 or status == 429:
                last_error = None
                if attempt < self._max_retries:
                    await self._backoff()
                    continue
                raise ModelUnavailableError(
                    "model service returned a server error",
                    role=self._descriptor.role.value,
                    model_name=self._descriptor.id,
                )
            if status >= 400:
                raise ModelUnavailableError(
                    "model service rejected the request",
                    role=self._descriptor.role.value,
                    model_name=self._descriptor.id,
                )
            try:
                body = response.json()
            except ValueError as exc:
                raise ModelUnavailableError(
                    "model service returned invalid JSON",
                    role=self._descriptor.role.value,
                    model_name=self._descriptor.id,
                ) from exc
            if not isinstance(body, Mapping):
                raise ModelUnavailableError(
                    "model service returned an invalid payload",
                    role=self._descriptor.role.value,
                    model_name=self._descriptor.id,
                )
            return body

        raise ModelUnavailableError(
            "model service is unavailable",
            role=self._descriptor.role.value,
            model_name=self._descriptor.id,
        ) from last_error

    async def _backoff(self) -> None:
        if self._retry_backoff_s > 0:
            await asyncio.sleep(self._retry_backoff_s)


class InfinityEmbeddingProvider(_InfinityBase):
    """Dense-эмбеддинги через ``POST /embeddings``."""

    async def embed(self, text: str) -> list[float]:
        vectors = await self.embed_batch([text])
        return vectors[0]

    async def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        source = tuple(str(text) for text in texts)
        if not source:
            return []
        body = await self._post(
            "/embeddings",
            {"model": self._model, "input": list(source)},
        )
        entries = _ordered_entries(body)
        if len(entries) != len(source):
            raise ModelUnavailableError(
                "model returned a wrong number of embeddings",
                role=self._descriptor.role.value,
                model_name=self._descriptor.id,
            )
        return [_numbers(entry.get("embedding"), field="embedding") for entry in entries]

    async def embed_query(self, text: str) -> list[float]:
        return await self.embed(text)


class InfinitySparseEncoder(_InfinityBase):
    """Sparse-кодировщик через ``POST /embeddings`` с флагом ``sparse``."""

    async def encode(self, text: str) -> SparseVector:
        vectors = await self.encode_batch([text])
        return vectors[0]

    async def encode_batch(self, texts: Sequence[str]) -> list[SparseVector]:
        source = tuple(str(text) for text in texts)
        if not source:
            return []
        body = await self._post(
            "/embeddings",
            {"model": self._model, "input": list(source), "sparse": True},
        )
        entries = _ordered_entries(body)
        if len(entries) != len(source):
            raise ModelUnavailableError(
                "model returned a wrong number of sparse vectors",
                role=self._descriptor.role.value,
                model_name=self._descriptor.id,
            )
        return [_sparse_from_entry(entry) for entry in entries]

    async def encode_query(self, text: str) -> SparseVector:
        return await self.encode(text)


class InfinityReranker(_InfinityBase):
    """Реранк пассажей через ``POST /rerank``."""

    async def rerank(self, query: str, passages: Sequence[str]) -> list[float]:
        documents = [str(passage) for passage in passages]
        if not documents:
            return []
        body = await self._post(
            "/rerank",
            {
                "model": self._model,
                "query": str(query),
                "documents": documents,
                "return_documents": False,
            },
        )
        results = body.get("results")
        if isinstance(results, list) and results:
            indexed: list[tuple[int, float]] = []
            for position, item in enumerate(results):
                if not isinstance(item, Mapping):
                    raise ModelUnavailableError("invalid rerank response")
                try:
                    index = int(item.get("index", position))
                    score = float(
                        item.get("relevance_score", item.get("score", 0.0))
                    )
                except (TypeError, ValueError) as exc:
                    raise ModelUnavailableError("invalid rerank response") from exc
                indexed.append((index, score))
            indexed.sort(key=lambda item: item[0])
            if len(indexed) != len(documents):
                raise ModelUnavailableError("rerank returned a wrong number of scores")
            return [score for _, score in indexed]

        scores = body.get("scores")
        if isinstance(scores, list):
            values = _numbers(scores, field="rerank scores")
            if len(values) != len(documents):
                raise ModelUnavailableError("rerank returned a wrong number of scores")
            return values

        raise ModelUnavailableError("model response has no rerank scores")
