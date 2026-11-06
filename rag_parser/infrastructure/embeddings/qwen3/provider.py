"""Dense-провайдер ``Qwen/Qwen3-Embedding-0.6B`` на ``transformers``.

Реализация следует research-01 (§2) и контракту ``EmbeddingProvider``
(``core/ports.py``):

* ``AutoModel`` / ``AutoTokenizer``, без ``trust_remote_code``;
* last-token pooling по ``attention_mask`` (устойчив к обеим сторонам padding);
* L2-нормализация в ``float32`` (``F.normalize``);
* instruction-префикс только у :meth:`embed_query`, формат
  ``f"Instruct: {instruction}\\nQuery:{text}"`` — **без пробела** после ``Query:``;
* ленивая загрузка модели и ленивый импорт ``torch``/``transformers``
  (REQ-24, REQ-25);
* батчи по ``EMBEDDING_BATCH_SIZE``; при сбое батча сообщение содержит
  его номер и имя модели (REQ-20).

Модуль импортируется без установленных ``torch``/``transformers``: оба
импортируются только внутри :meth:`Qwen3EmbeddingProvider._load`.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any, List, Optional, Sequence

from rag_parser.core.config import Settings, settings as default_settings
from rag_parser.core.errors import ConfigurationError, ModelUnavailableError
from rag_parser.core.ports import EmbeddingProvider, ModelInfo
from rag_parser.infrastructure.hf_revision import (
    resolve_hf_revision,
    warn_mutable_ref,
)

logger = logging.getLogger(__name__)

__all__ = ["Qwen3EmbeddingProvider"]

_DENSE_ROLE = "dense"
_DENSE_PROVIDER = "qwen3"


def _is_local_model_dir(model_name: str) -> bool:
    """``True``, если ``EMBEDDING_MODEL_NAME`` — существующий каталог.

    Локальные веса (скачанные/смонтированные в стенд) грузятся без сети:
    ``local_files_only=True`` и без ``revision`` (A-4).
    """
    try:
        return Path(model_name).expanduser().is_dir()
    except OSError:  # pragma: no cover - защита от битого пути
        return False


def _resolve_device(settings: Settings, torch_module: Any) -> str:
    """``auto`` → ``cuda`` при доступной CUDA, иначе ``cpu``."""
    if settings.EMBEDDING_DEVICE != "auto":
        return str(settings.EMBEDDING_DEVICE)
    return "cuda" if torch_module.cuda.is_available() else "cpu"


def _resolve_dtype(settings: Settings, device: str) -> str:
    """``auto`` → fp16 на CUDA / fp32 на CPU; явное значение уважается.

    fp16 на CPU не поддерживается осмысленно и запрещён конфигурацией.
    """
    dtype = str(settings.EMBEDDING_DTYPE)
    if dtype == "auto":
        return "float16" if device == "cuda" else "float32"
    if dtype == "float16" and device == "cpu":
        raise ConfigurationError(
            "EMBEDDING_DTYPE=float16 is not supported on CPU; "
            "use EMBEDDING_DTYPE=float32 or EMBEDDING_DEVICE=cuda"
        )
    return dtype


def _last_token_pool(hidden: Any, attention_mask: Any, torch_module: Any) -> Any:
    """Last-token pooling из карточки Qwen3 (research-01 §2.2).

    При левом padding последний реальный токен — на позиции ``-1``; при
    правом — индекс считается как ``attention_mask.sum(-1) - 1``. Поэтому
    ``hidden[:, -1]`` без проверки стороны padding использовать нельзя.
    """
    left_padding = bool(
        (attention_mask[:, -1].sum() == attention_mask.shape[0]).item()
    )
    if left_padding:
        return hidden[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = hidden.shape[0]
    row_index = torch_module.arange(batch_size, device=hidden.device)
    return hidden[row_index, sequence_lengths]


class Qwen3EmbeddingProvider(EmbeddingProvider):
    """Dense-провайдер Qwen3 с ленивой потокобезопасной загрузкой."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self._settings = settings if settings is not None else default_settings
        self._lock = threading.Lock()
        self._tokenizer: Any = None
        self._model: Any = None
        self._device: Optional[str] = None
        self._dtype: Optional[str] = None
        self._dimension: Optional[int] = None
        # A-4: локальный каталог с весами не требует HF-сети и пина revision.
        self._local_model_path = _is_local_model_dir(self.model_name)
        # M-01: ENV-revision виден в info() ещё до загрузки весов; после
        # загрузки без ENV подставляется фактический commit hash из config.
        # I2-T7b: при HF_REQUIRE_PINNED_REVISION=1 пустой ENV — отказ старта
        # здесь, до любого обращения к HF Hub (единая точка проверки).
        if self._local_model_path:
            self._env_revision = None
        else:
            self._env_revision = resolve_hf_revision(
                self._settings,
                self._settings.EMBEDDING_REVISION,
                "EMBEDDING_REVISION",
                role=_DENSE_ROLE,
                model_name=self.model_name,
            )
        self._revision: Optional[str] = self._env_revision
        # Явно несовместимая пара device/dtype ловится на старте, до загрузки
        # весов: иначе ошибка всплыла бы только на первом запросе.
        if (
            str(self._settings.EMBEDDING_DTYPE) == "float16"
            and str(self._settings.EMBEDDING_DEVICE) == "cpu"
        ):
            raise ConfigurationError(
                "EMBEDDING_DTYPE=float16 is not supported on CPU; "
                "use EMBEDDING_DTYPE=float32 or EMBEDDING_DEVICE=cuda"
            )

    # ------------------------------------------------------------------ #
    # Контракт EmbeddingProvider
    # ------------------------------------------------------------------ #

    @property
    def dimension(self) -> int:
        # До загрузки — значение из ENV; после — фактический hidden_size.
        if self._dimension is not None:
            return self._dimension
        return int(self._settings.EMBEDDING_DIM)

    @property
    def model_name(self) -> str:
        return str(self._settings.EMBEDDING_MODEL_NAME)

    def embed(self, text: str) -> List[float]:
        """Эмбеддинг документа: без instruction-префикса."""
        return self._encode([text])[0]

    def embed_batch(self, texts: Sequence[str]) -> List[List[float]]:
        """Батчевый эмбеддинг документов; порядок = порядок входа."""
        return self._encode(texts)

    def embed_query(self, text: str) -> List[float]:
        """Асимметричный поисковый запрос с instruction-префиксом.

        Официальный формат Qwen — без пробела после ``Query:``
        (research-01 §2.4, S1/S34).
        """
        instruction = str(self._settings.EMBEDDING_QUERY_INSTRUCTION)
        prompt = f"Instruct: {instruction}\nQuery:{text}"
        return self._encode([prompt])[0]

    def info(self) -> ModelInfo:
        """``loaded`` отражает фактическое состояние (REQ-25)."""
        return ModelInfo(
            role=_DENSE_ROLE,
            provider=_DENSE_PROVIDER,
            model_name=self.model_name,
            revision=self._revision,
            dimension=self.dimension,
            device=self._device or str(self._settings.EMBEDDING_DEVICE),
            dtype=self._dtype or str(self._settings.EMBEDDING_DTYPE),
            max_tokens=int(self._settings.EMBEDDING_MAX_TOKENS),
            loaded=self._model is not None,
        )

    # ------------------------------------------------------------------ #
    # Загрузка и инференс
    # ------------------------------------------------------------------ #

    def _load(self) -> None:
        """Ленивая потокобезопасная загрузка токенайзера и модели."""
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            model_name = self.model_name
            try:
                import torch
            except ImportError as exc:  # pragma: no cover - зависит от окружения
                raise ModelUnavailableError(
                    f"torch is required to load dense model {model_name}; "
                    "install requirements-embeddings.txt",
                    role=_DENSE_ROLE,
                    model_name=model_name,
                ) from exc
            try:
                from transformers import AutoModel, AutoTokenizer
            except ImportError as exc:  # pragma: no cover - зависит от окружения
                raise ModelUnavailableError(
                    f"transformers is required to load dense model {model_name}; "
                    "install requirements-embeddings.txt",
                    role=_DENSE_ROLE,
                    model_name=model_name,
                ) from exc

            device = _resolve_device(self._settings, torch)
            dtype_name = _resolve_dtype(self._settings, device)
            torch_dtype = getattr(torch, dtype_name)
            token = self._settings.HF_TOKEN.get_secret_value() or None
            revision = self._env_revision
            # M-01 / bandit B615: revision обязателен (None = ветка по умолчанию).
            # Значение проверено в конструкторе (I2-T7b); здесь только warning
            # на загрузку — один на экземпляр, не на батч.
            try:
                if self._local_model_path:
                    # A-4: локальный каталог — сеть не нужна, revision не
                    # передаётся (веса уже зафиксированы на диске).
                    tokenizer = AutoTokenizer.from_pretrained(  # nosec B615
                        model_name,
                        padding_side="left",
                        token=token,
                        local_files_only=True,
                    )
                    model = AutoModel.from_pretrained(  # nosec B615
                        model_name,
                        dtype=torch_dtype,
                        attn_implementation="sdpa",
                        token=token,
                        local_files_only=True,
                    )
                else:
                    if revision is None:
                        warn_mutable_ref("EMBEDDING_REVISION", model_name=model_name)
                    tokenizer = AutoTokenizer.from_pretrained(
                        model_name,
                        padding_side="left",
                        token=token,
                        revision=revision,
                    )
                    model = AutoModel.from_pretrained(
                        model_name,
                        dtype=torch_dtype,
                        attn_implementation="sdpa",
                        token=token,
                        revision=revision,
                    )
                model = model.eval().to(device)
            except Exception as exc:
                # OSError/HTTPError/ValueError → единый доменный тип (AC-6).
                raise ModelUnavailableError(
                    f"failed to load dense model {model_name} on {device}: {exc}",
                    role=_DENSE_ROLE,
                    model_name=model_name,
                ) from exc

            model_config = getattr(model, "config", None)
            if model_config is not None:
                # KV-cache для эмбеддингов бесполезен и ест память.
                model_config.use_cache = False

            dimension = getattr(model_config, "hidden_size", None)
            commit_hash = getattr(model_config, "_commit_hash", None)
            self._dimension = int(dimension or self._settings.EMBEDDING_DIM)
            self._device = device
            self._dtype = dtype_name
            # При явном ENV revision остаётся им; иначе фиксируем фактический
            # commit hash из загруженного config (M-01: поле не «мёртвое»).
            self._revision = revision or (str(commit_hash) if commit_hash else None)
            self._tokenizer = tokenizer
            # Присваиваем последним: именно это поле сигнализирует loaded=True.
            self._model = model
            logger.info(
                "dense model loaded: %s@%s on %s (%s), dim=%d",
                model_name,
                self._revision or "default",
                device,
                dtype_name,
                self._dimension,
            )

    def _encode(self, texts: Sequence[str]) -> List[List[float]]:
        """Разбивает вход на батчи ``EMBEDDING_BATCH_SIZE`` и кодирует."""
        self._load()
        items = list(texts)
        if not items:
            return []
        batch_size = int(self._settings.EMBEDDING_BATCH_SIZE)
        max_tokens = int(self._settings.EMBEDDING_MAX_TOKENS)
        vectors: List[List[float]] = []
        for start in range(0, len(items), batch_size):
            batch = items[start : start + batch_size]
            batch_number = start // batch_size + 1
            try:
                vectors.extend(self._encode_batch(batch, max_tokens))
            except ModelUnavailableError:
                raise
            except Exception as exc:
                # REQ-20: номер батча и модель обязательны в сообщении.
                raise ModelUnavailableError(
                    f"dense embedding batch {batch_number} "
                    f"({len(batch)} texts) failed for model {self.model_name}: {exc}",
                    role=_DENSE_ROLE,
                    model_name=self.model_name,
                ) from exc
        return vectors

    def _encode_batch(
        self, texts: Sequence[str], max_tokens: int
    ) -> List[List[float]]:
        """Один forward-проход: encoding → pooling → L2-нормализация."""
        import torch
        import torch.nn.functional as functional

        tokenizer = self._tokenizer
        model = self._model
        if tokenizer is None or model is None:  # pragma: no cover - защита инварианта
            raise ModelUnavailableError(
                f"dense model {self.model_name} is not loaded",
                role=_DENSE_ROLE,
                model_name=self.model_name,
            )
        encoded = tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=max_tokens,
            return_tensors="pt",
        )
        encoded = encoded.to(model.device)
        with torch.inference_mode():
            output = model(**encoded)
        hidden = output.last_hidden_state
        pooled = _last_token_pool(hidden, encoded["attention_mask"], torch)
        # Нормализация в fp32: на fp16 норма «плывёт» на ~1e-3 (REQ-4).
        normalized = functional.normalize(pooled.float(), p=2, dim=1)
        return normalized.cpu().tolist()
