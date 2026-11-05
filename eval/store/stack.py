"""Сборка eval-контура E3: реальные провайдеры + изолированное хранилище.

Отличие от :func:`eval.harness.composition.build_smoke_stack` только в
зависимостях: dense/sparse берутся из **продовых** фабрик
(``build_embedding_provider`` / ``build_sparse_encoder``), а хранилище —
``QdrantVectorStore`` с явными ``client``/``collection`` (коллекция
``rag_eval_<config_hash>``, а не ``rag_dev``).

``Settings`` — локальный объект: глобальный ``rag_parser.core.config.settings``
не читается и не мутируется (кроме внутреннего кэша прод-фабрики dense,
которая не принимает альтернативные настройки). Копия настроек с
``QDRANT_COLLECTION=<collection>`` нужна только для корректных логов
``IndexDocumentService`` и не влияет на адрес клиента.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from eval.errors import EvalConfigError
from eval.harness.composition import EvalStack
from rag_parser.application.index_document import IndexDocumentService
from rag_parser.application.search import SearchService
from rag_parser.core.config import Settings
from rag_parser.core.errors import ConfigurationError
from rag_parser.core.ports import (
    EmbeddingProvider,
    ModelInfo,
    Reranker,
    SparseEncoder,
    SparseVector,
    VectorStore,
)

__all__ = [
    "LazyEmbeddingProvider",
    "LazySparseEncoder",
    "build_eval_reranker",
    "build_eval_stack",
]


def _build_dense_provider(settings: Settings) -> EmbeddingProvider:
    """Dense-провайдер по локальным настройкам (ленивый вызов фабрики).

    ``stub`` строится из локальных ``settings`` (как в
    ``eval.harness.composition``), реальный провайдер — прод-фабрикой
    (она читает глобальный ``settings``; ENV в прогоне один).
    """
    provider = str(settings.EMBEDDING_PROVIDER)
    if provider == "stub":
        from rag_parser.infrastructure.embeddings.qwen3.stub import (
            StubEmbeddingProvider,
        )

        return StubEmbeddingProvider(settings)
    from rag_parser.infrastructure.embeddings.qwen3.factory import (
        build_embedding_provider,
    )

    return build_embedding_provider()


def _build_sparse_provider(settings: Settings) -> SparseEncoder:
    """Sparse-энкодер по локальным настройкам (импорт фабрики — при вызове).

    MILCO выбирается по имени/пути ``SPARSE_MODEL_NAME``
    (``300m``/``650m``/``milco_*``/``omai-research/milco-*``): адаптер
    :class:`eval.sparse_milco.MilcoSparseEncoder` не меняет прод-фабрику
    ``rag_parser``. Остальные имена идут прежним путём.
    """
    name = str(settings.SPARSE_MODEL_NAME)
    from eval.sparse_milco import MilcoSparseEncoder, is_milco_model

    if is_milco_model(name):
        return MilcoSparseEncoder(
            name,
            max_length=int(settings.SPARSE_MAX_TOKENS),
            batch_size=int(settings.SPARSE_BATCH_SIZE),
        )
    from rag_parser.infrastructure.sparse.factory import build_sparse_encoder

    return build_sparse_encoder(settings)


def build_eval_reranker(settings: Settings) -> Reranker:
    """Реранкер по локальным настройкам (веса грузятся на первом ``rerank``).

    ``stub`` строится из локальных ``settings`` (offline-тесты), реальный
    провайдер — прод-фабрикой ``build_reranker``. Конструктор не загружает
    модель, поэтому вызов безопасен и при ``use_rerank=False`` (REQ-25).
    """
    provider = str(settings.RERANKER_PROVIDER)
    if provider == "stub":
        from rag_parser.infrastructure.rerank.qwen3.stub import StubReranker

        return StubReranker(settings)
    from rag_parser.infrastructure.rerank.qwen3.factory import build_reranker

    return build_reranker()


def _dense_model_info(settings: Settings) -> ModelInfo:
    """``ModelInfo`` dense без загрузки весов и без создания провайдера.

    Нужен для валидации dense-кэша: ключ кэша строится из
    ``model_name``/``revision``/``dim``/``max_tokens``, и для полного кэша
    эти поля обязаны совпасть с записанными, не поднимая torch.
    """
    provider = str(settings.EMBEDDING_PROVIDER)
    if provider == "stub":
        model_name, revision = "stub", None
        device, dtype = "cpu", "float32"
    else:
        model_name = str(settings.EMBEDDING_MODEL_NAME)
        revision = str(settings.EMBEDDING_REVISION or "").strip() or None
        device = str(settings.EMBEDDING_DEVICE)
        dtype = str(settings.EMBEDDING_DTYPE)
    return ModelInfo(
        role="dense",
        provider=provider,
        model_name=model_name,
        revision=revision,
        dimension=int(settings.EMBEDDING_DIM),
        device=device,
        dtype=dtype,
        max_tokens=int(settings.EMBEDDING_MAX_TOKENS),
        loaded=False,
    )


def _sparse_model_info(settings: Settings) -> ModelInfo:
    """``ModelInfo`` sparse без загрузки весов (см. :func:`_dense_model_info`)."""
    provider = str(settings.SPARSE_PROVIDER)
    if provider == "stub":
        model_name, revision = "stub", None
    else:
        model_name = str(settings.SPARSE_MODEL_NAME)
        revision = str(settings.SPARSE_REVISION or "").strip() or None
    return ModelInfo(
        role="sparse",
        provider=provider,
        model_name=model_name,
        revision=revision,
        dimension=None,
        device="cpu",
        dtype="float32",
        max_tokens=int(settings.SPARSE_MAX_TOKENS),
        loaded=False,
    )


class LazyEmbeddingProvider(EmbeddingProvider):
    """Dense-провайдер, который создаётся только на первом эмбеддинге.

    ``dimension``/``info`` отвечают из ``Settings`` до загрузки: этого
    достаточно, чтобы прочитать полный dense-кэш и **не** импортировать
    torch на cold-прогоне RuBQ (E4-T2b, цель — пик RSS ≤ 4 GB).
    """

    def __init__(
        self,
        settings: Settings,
        builder: Callable[[], EmbeddingProvider] | None = None,
    ) -> None:
        self._settings = settings
        self._builder = builder
        self._inner: EmbeddingProvider | None = None

    def _ensure(self) -> EmbeddingProvider:
        if self._inner is None:
            self._inner = (
                self._builder()
                if self._builder is not None
                else _build_dense_provider(self._settings)
            )
        return self._inner

    @property
    def loaded(self) -> bool:
        """Создан ли реальный провайдер (для тестов/диагностики)."""
        return self._inner is not None

    @property
    def dimension(self) -> int:
        if self._inner is not None:
            return self._inner.dimension
        return int(self._settings.EMBEDDING_DIM)

    def embed(self, text: str) -> list[float]:
        return self._ensure().embed(text)

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        return self._ensure().embed_batch(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._ensure().embed_query(text)

    def info(self) -> ModelInfo:
        if self._inner is not None:
            return self._inner.info()
        return _dense_model_info(self._settings)


class LazySparseEncoder(SparseEncoder):
    """Sparse-энкодер, создаваемый только на первом кодировании (E4-T2b).

    ``info`` до загрузки отвечает из ``Settings``: sparse-кэш валидируется
    без поднятия модели.
    """

    def __init__(
        self,
        settings: Settings,
        builder: Callable[[], SparseEncoder] | None = None,
    ) -> None:
        self._settings = settings
        self._builder = builder
        self._inner: SparseEncoder | None = None

    def _ensure(self) -> SparseEncoder:
        if self._inner is None:
            self._inner = (
                self._builder()
                if self._builder is not None
                else _build_sparse_provider(self._settings)
            )
        return self._inner

    @property
    def loaded(self) -> bool:
        """Создан ли реальный энкодер (для тестов/диагностики)."""
        return self._inner is not None

    @property
    def model_name(self) -> str:
        return str(_sparse_model_info(self._settings).model_name)

    def encode(self, text: str) -> SparseVector:
        return self._ensure().encode(text)

    def encode_batch(self, texts: Sequence[str]) -> list[SparseVector]:
        return self._ensure().encode_batch(texts)

    def encode_query(self, text: str) -> SparseVector:
        return self._ensure().encode_query(text)

    def info(self) -> ModelInfo:
        if self._inner is not None:
            return self._inner.info()
        return _sparse_model_info(self._settings)


def _settings_for_collection(
    settings: Settings,
    collection: str,
    *,
    tenant_id: str | None = None,
    space_id: str | None = None,
) -> Settings:
    """Копия настроек с ``QDRANT_COLLECTION`` и явным скоупом.

    ``model_copy`` не перечитывает ENV и не валидирует заново; значения —
    обычные строки, поэтому копия безопасна. Исходный объект не мутируется.
    ``tenant_id``/``space_id`` нужны внешнему baseline (RuBQ: ``eval``/``rubq``),
    потому что ``IndexDocumentService`` читает их из ``Settings``.
    """
    update: dict[str, str] = {"QDRANT_COLLECTION": collection}
    if tenant_id is not None:
        update["DEFAULT_TENANT_ID"] = str(tenant_id)
    if space_id is not None:
        update["DEFAULT_SPACE_ID"] = str(space_id)
    try:
        return settings.model_copy(update=update)
    except AttributeError:  # pragma: no cover - не-pydantic тестовый дубль
        return settings


def build_eval_stack(
    settings: Settings,
    *,
    client: Any,
    collection: str,
    chunker: str,
    embedding: EmbeddingProvider | None = None,
    sparse: SparseEncoder | None = None,
    store: VectorStore | None = None,
    tenant_id: str | None = None,
    space_id: str | None = None,
    lazy: bool = False,
    reranker: Reranker | None = None,
) -> EvalStack:
    """Собирает ``IndexDocumentService``/``SearchService`` для eval-прогона.

    Args:
        settings: локальные настройки прогона (не глобальный синглтон).
        client: клиент Qdrant (server или ``:memory:`` в тестах).
        collection: каноничное имя ``rag_eval_*``.
        chunker: конфиг чанкинга; входит в ``config_hash`` и проверяется
            вызывающим, здесь только валидируется непустота.
        embedding: готовый dense-провайдер; ``None`` — прод-фабрика
            ``build_embedding_provider()``.
        sparse: готовый sparse-энкодер; ``None`` — прод-фабрика
            ``build_sparse_encoder(settings)``.
        store: готовое хранилище (spy/тесты); ``None`` — ``QdrantVectorStore``
            на переданных ``client``/``collection``.
        tenant_id: явный ``tenant_id`` payload/скоупа; ``None`` — значение
            из ``settings`` (прежнее поведение E3). RuBQ передаёт ``"eval"``.
        space_id: явный ``space_id``; ``None`` — из ``settings``. RuBQ — ``"rubq"``.
        lazy: не создавать провайдеры до первого использования (E4-T2b).
            Нужно cold-прогону RuBQ: при полном dense-кэше torch не
            импортируется, пока не начнётся реальное кодирование.
        reranker: готовый реранкер (E4-T3). ``None`` — без реранка: модель
            не создаётся и не загружается (REQ-25).

    ``session_id`` не входит в конструктор: он передаётся явно в
    ``IndexDocumentService.execute`` и ``SearchService.search`` (filters).

    Returns:
        :class:`EvalStack` с портами и use case-ами.

    Raises:
        ConfigurationError: пустой ``chunker`` или пустое имя коллекции.
    """
    if not isinstance(chunker, str) or not chunker:
        raise ConfigurationError("chunker must be a non-empty string")
    if not isinstance(collection, str) or not collection:
        raise ConfigurationError("collection must be a non-empty string")

    dense = embedding
    if dense is None:
        dense = (
            LazyEmbeddingProvider(settings)
            if lazy
            else _build_dense_provider(settings)
        )
    lexical = sparse
    if lexical is None:
        lexical = (
            LazySparseEncoder(settings)
            if lazy
            else _build_sparse_provider(settings)
        )

    local_settings = _settings_for_collection(
        settings, collection, tenant_id=tenant_id, space_id=space_id
    )
    vector_store = store
    if vector_store is None:
        from rag_parser.infrastructure.vector_store.qdrant import QdrantVectorStore

        vector_store = QdrantVectorStore(
            local_settings,
            client=client,
            collection=collection,
        )
    elif client is None:  # pragma: no cover - защита от неполного вызова
        raise EvalConfigError("client is required even with an injected store")

    return EvalStack(
        settings=local_settings,
        embedding=dense,
        sparse=lexical,
        store=vector_store,
        index_documents=IndexDocumentService(
            dense, lexical, vector_store, local_settings
        ),
        search=SearchService(
            dense, lexical, reranker, vector_store, local_settings
        ),
    )
