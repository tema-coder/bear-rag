"""Learned-sparse энкодер на ``transformers`` (REQ-5, решение владельца B5).

Два режима одной реализации:

* ``SPARSE_PROVIDER=neural_sparse`` (**дефолт**, Apache-2.0) —
  ``opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1``:
  ``w = relu(logits) * attention_mask``, затем ``max`` по токенам;
* ``SPARSE_PROVIDER=splade`` (опция для сравнения качества, веса Naver —
  CC-BY-NC-SA-4.0, поэтому **не** дефолт): та же схема, но с нелинейностью
  ``log(1 + relu(logits))`` (research-01 §2, research-03 §3.1).

Инварианты результата (REQ-5) обеспечивает :func:`finalize_sparse`:
``indices`` строго возрастают, ``len(indices) == len(values)``, все
``values > 0``, ``len <= SPARSE_TOP_TERMS``. ``indices`` — сырые id словаря
модели (``0..vocab_size-1``), как требует Qdrant (``uint32``).

Асимметрия запроса и документа (research-03 §4.3): :meth:`encode` и
:meth:`encode_batch` — forward ``BertForMaskedLM`` по документам;
:meth:`encode_query` для ``neural_sparse`` использует официальный
inference-free query encoder — статический ``idf.json``, без forward.

Модуль импортируется без ``torch``/``transformers``: оба импортируются
только внутри :meth:`NeuralSparseEncoder._load` (REQ-24, AC-6).
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from rag_parser.core.config import Settings, settings as default_settings
from rag_parser.core.errors import ConfigurationError, ModelUnavailableError
from rag_parser.core.ports import ModelInfo, SparseEncoder, SparseVector
from rag_parser.infrastructure.hf_revision import (
    resolve_hf_revision,
    warn_mutable_ref,
)
from rag_parser.infrastructure.sparse._common import finalize_sparse

logger = logging.getLogger(__name__)

__all__ = [
    "NeuralSparseEncoder",
    "PROVIDER_NEURAL_SPARSE",
    "PROVIDER_SPLADE",
    "SUPPORTED_PROVIDERS",
]

_SPARSE_ROLE = "sparse"
_SPARSE_DEVICE = "cpu"
_SPARSE_DTYPE = "float32"

PROVIDER_NEURAL_SPARSE = "neural_sparse"
PROVIDER_SPLADE = "splade"
SUPPORTED_PROVIDERS = (PROVIDER_NEURAL_SPARSE, PROVIDER_SPLADE)


def _is_local_model_dir(model_name: str) -> bool:
    """``True``, если ``SPARSE_MODEL_NAME`` — существующий каталог (A-5)."""
    try:
        return Path(model_name).expanduser().is_dir()
    except OSError:  # pragma: no cover - защита от битого пути
        return False


def _import_torch(source: str) -> Any:
    """Ленивый импорт ``torch`` с доменной ошибкой вместо ``ImportError``."""
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - зависит от окружения
        raise ModelUnavailableError(
            f"torch is required to run sparse encoder {source}; "
            "install requirements.txt (torch CPU build)",
            role=_SPARSE_ROLE,
            model_name=source,
        ) from exc
    return torch


def _import_transformers(name: str, source: str) -> Any:
    """Ленивый импорт класса ``transformers`` (``AutoTokenizer`` и т.п.)."""
    try:
        import transformers
    except ImportError as exc:  # pragma: no cover - зависит от окружения
        raise ModelUnavailableError(
            f"transformers is required to run sparse encoder {source}; "
            "install requirements.txt",
            role=_SPARSE_ROLE,
            model_name=source,
        ) from exc
    try:
        return getattr(transformers, name)
    except AttributeError as exc:  # pragma: no cover - защита от старого API
        raise ModelUnavailableError(
            f"transformers has no {name}; cannot load sparse encoder {source}",
            role=_SPARSE_ROLE,
            model_name=source,
        ) from exc


class NeuralSparseEncoder(SparseEncoder):
    """SPLADE-style энкодер с ленивой потокобезопасной загрузкой весов."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        provider: str = PROVIDER_NEURAL_SPARSE,
    ) -> None:
        if provider not in SUPPORTED_PROVIDERS:
            raise ConfigurationError(
                f"unsupported neural sparse provider {provider!r}; "
                f"expected one of: {', '.join(SUPPORTED_PROVIDERS)}"
            )
        self._settings = settings if settings is not None else default_settings
        self._provider = provider
        # RLock: _load() вызывает _ensure_tokenizer(), который берёт тот же лок.
        self._lock = threading.RLock()
        self._tokenizer: Any = None
        self._model: Any = None
        self._idf: Optional[Dict[str, float]] = None
        # A-5: локальный каталог с весами — никакой HF-сети и пина revision.
        self._local_model_path = _is_local_model_dir(self.model_name)
        # M-01: ENV-revision виден в info() ещё до загрузки весов.
        # I2-T7b: при HF_REQUIRE_PINNED_REVISION=1 пустой ENV — отказ старта
        # здесь, до любого обращения к HF Hub (единая точка проверки).
        if self._local_model_path:
            self._env_revision = None
        else:
            self._env_revision = resolve_hf_revision(
                self._settings,
                self._settings.SPARSE_REVISION,
                "SPARSE_REVISION",
                role=_SPARSE_ROLE,
                model_name=self.model_name,
            )
        self._revision: Optional[str] = self._env_revision

    # ------------------------------------------------------------------ #
    # Контракт SparseEncoder
    # ------------------------------------------------------------------ #

    @property
    def model_name(self) -> str:
        return str(self._settings.SPARSE_MODEL_NAME)

    @property
    def provider(self) -> str:
        return self._provider

    def encode(self, text: str) -> SparseVector:
        """Разреженный вектор документа (forward-проход модели)."""
        return self.encode_batch([text])[0]

    def encode_batch(self, texts: Sequence[str]) -> List[SparseVector]:
        """Батчевое кодирование документов; порядок = порядок входа."""
        items = list(texts)
        if not items:
            return []
        self._load()
        batch_size = int(self._settings.SPARSE_BATCH_SIZE)
        max_tokens = int(self._settings.SPARSE_MAX_TOKENS)
        top_terms = int(self._settings.SPARSE_TOP_TERMS)

        vectors: List[SparseVector] = []
        for start in range(0, len(items), batch_size):
            batch = items[start : start + batch_size]
            batch_number = start // batch_size + 1
            try:
                vectors.extend(self._forward_batch(batch, max_tokens, top_terms))
            except ModelUnavailableError:
                raise
            except Exception as exc:
                # REQ-20: номер батча и модель обязательны в сообщении.
                raise ModelUnavailableError(
                    f"sparse encoding batch {batch_number} "
                    f"({len(batch)} texts) failed for model {self.model_name}: {exc}",
                    role=_SPARSE_ROLE,
                    model_name=self.model_name,
                ) from exc
        return vectors

    def encode_query(self, text: str) -> SparseVector:
        """Официальный query-энкодер OpenSearch: статический ``idf.json``.

        Переопределяет дефолт порта :meth:`SparseEncoder.encode_query`
        (сигнатура и тип совпадают): для ``neural_sparse`` результат
        асимметричен документному ``encode``.

        Для ``splade`` асимметричных весов запроса нет — используется
        обычный forward-путь.
        """
        if self._provider != PROVIDER_NEURAL_SPARSE:
            return self.encode(text)

        self._ensure_tokenizer()
        tokenizer = self._tokenizer
        if tokenizer is None:  # pragma: no cover - защита инварианта
            raise ModelUnavailableError(
                f"tokenizer for sparse model {self.model_name} is not loaded",
                role=_SPARSE_ROLE,
                model_name=self.model_name,
            )
        idf = self._load_idf()
        # M-02: тот же токен-бюджет, что и в ``_tokenize``. Без truncation
        # запрос произвольной длины исполнялся бы целиком (CPU-DoS).
        max_tokens = int(self._settings.SPARSE_MAX_TOKENS)
        encoded = tokenizer(
            text,
            add_special_tokens=False,
            truncation=True,
            max_length=max_tokens,
            return_token_type_ids=False,
        )
        # add_special_tokens=False: special-токенов в idf.json нет.
        # Срез — defense-in-depth на случай токенайзера, игнорирующего kwargs.
        token_ids = list(encoded["input_ids"])[:max_tokens]
        scores: Dict[int, float] = {}
        for raw_id in token_ids:
            token_id = int(raw_id)
            token = str(tokenizer.convert_ids_to_tokens(token_id))
            weight = float(idf.get(token, 0.0))
            # Официальный рецепт: query_vector * idf, затем отбрасывание нулей.
            if weight > 0.0:
                scores[token_id] = weight
        return finalize_sparse(scores, int(self._settings.SPARSE_TOP_TERMS))

    def info(self) -> ModelInfo:
        """``loaded`` отражает фактическое состояние весов (REQ-25)."""
        return ModelInfo(
            role=_SPARSE_ROLE,
            provider=self._provider,
            model_name=self.model_name,
            revision=self._revision,
            # Sparse-вектор не имеет плотной размерности: индексы — id словаря.
            dimension=None,
            device=_SPARSE_DEVICE,
            dtype=_SPARSE_DTYPE,
            max_tokens=int(self._settings.SPARSE_MAX_TOKENS),
            loaded=self._model is not None,
        )

    # ------------------------------------------------------------------ #
    # Загрузка
    # ------------------------------------------------------------------ #

    def _ensure_tokenizer(self) -> None:
        """Загружает только токенайзер (нужен и для query-пути по idf)."""
        if self._tokenizer is not None:
            return
        with self._lock:
            if self._tokenizer is not None:
                return
            model_name = self.model_name
            tokenizer_cls = _import_transformers("AutoTokenizer", model_name)
            token = self._settings.HF_TOKEN.get_secret_value() or None
            # M-01 / bandit B615: revision обязателен (None = ветка по умолчанию).
            # I2-T7b: значение проверено в конструкторе; warning — один раз
            # на первую загрузку (токенайзер грузится и для query-пути по idf).
            revision = self._env_revision
            try:
                if self._local_model_path:
                    # A-5: локальный каталог — без сети и без revision.
                    tokenizer = tokenizer_cls.from_pretrained(  # nosec B615
                        model_name,
                        token=token,
                        local_files_only=True,
                    )
                else:
                    if revision is None:
                        warn_mutable_ref("SPARSE_REVISION", model_name=model_name)
                    tokenizer = tokenizer_cls.from_pretrained(
                        model_name,
                        token=token,
                        revision=revision,
                    )
            except Exception as exc:
                raise ModelUnavailableError(
                    f"failed to load sparse tokenizer {model_name}: {exc}",
                    role=_SPARSE_ROLE,
                    model_name=model_name,
                ) from exc
            self._tokenizer = tokenizer

    def _load(self) -> None:
        """Ленивая потокобезопасная загрузка модели (fp32, CPU)."""
        if self._model is not None:
            return
        self._ensure_tokenizer()
        with self._lock:
            if self._model is not None:
                return
            model_name = self.model_name
            torch = _import_torch(model_name)
            masked_lm_cls = _import_transformers("AutoModelForMaskedLM", model_name)
            token = self._settings.HF_TOKEN.get_secret_value() or None
            revision = self._env_revision
            try:
                model = self._from_pretrained(
                    masked_lm_cls,
                    model_name,
                    torch,
                    token,
                    revision,
                    local_files_only=self._local_model_path,
                )
                model = model.eval().to(_SPARSE_DEVICE)
            except Exception as exc:
                raise ModelUnavailableError(
                    f"failed to load sparse model {model_name} "
                    f"on {_SPARSE_DEVICE}: {exc}",
                    role=_SPARSE_ROLE,
                    model_name=model_name,
                ) from exc
            model_config = getattr(model, "config", None)
            commit_hash = getattr(model_config, "_commit_hash", None)
            # M-01: явный ENV-revision приоритетнее; иначе — commit hash.
            self._revision = revision or (str(commit_hash) if commit_hash else None)
            # Присваиваем последним: именно это поле сигнализирует loaded=True.
            self._model = model
            logger.info(
                "sparse model loaded: %s@%s (%s) on %s",
                model_name,
                self._revision or "default",
                self._provider,
                _SPARSE_DEVICE,
            )

    @staticmethod
    def _from_pretrained(
        masked_lm_cls: Any,
        model_name: str,
        torch: Any,
        token: Optional[str],
        revision: Optional[str] = None,
        local_files_only: bool = False,
    ) -> Any:
        """``dtype=`` (transformers 5.x) с откатом на ``torch_dtype=`` (4.x).

        ``revision`` передаётся в обе ветки: иначе fallback тихо грузил бы
        мутабельную ветку по умолчанию (M-01 / bandit B615). Для локального
        каталога (A-5) revision не передаётся, включён ``local_files_only``.
        """
        if local_files_only:
            try:
                return masked_lm_cls.from_pretrained(  # nosec B615
                    model_name,
                    dtype=torch.float32,
                    token=token,
                    local_files_only=True,
                )
            except TypeError:
                return masked_lm_cls.from_pretrained(  # nosec B615
                    model_name,
                    torch_dtype=torch.float32,
                    token=token,
                    local_files_only=True,
                )
        try:
            return masked_lm_cls.from_pretrained(
                model_name,
                dtype=torch.float32,
                token=token,
                revision=revision,
            )
        except TypeError:
            # transformers < 5 принимал только torch_dtype (research-01 §5).
            return masked_lm_cls.from_pretrained(
                model_name,
                torch_dtype=torch.float32,
                token=token,
                revision=revision,
            )

    def _load_idf(self) -> Dict[str, float]:
        """Статический ``idf.json`` из репозитория модели (кэш на процесс)."""
        if self._idf is not None:
            return self._idf
        with self._lock:
            if self._idf is not None:
                return self._idf
            model_name = self.model_name
            token = self._settings.HF_TOKEN.get_secret_value() or None
            # M-01: idf.json пинится тем же revision, что и веса (проверен в
            # конструкторе; warning уже отдан при загрузке токенайзера).
            revision = self._env_revision
            if self._local_model_path:
                # A-5: idf.json лежит рядом с весами — сеть не нужна.
                path = str(Path(model_name).expanduser() / "idf.json")
                source_label = path
            else:
                try:
                    from huggingface_hub import hf_hub_download
                except ImportError as exc:  # pragma: no cover - зависит от окружения
                    raise ModelUnavailableError(
                        f"huggingface_hub is required for idf.json of {model_name}",
                        role=_SPARSE_ROLE,
                        model_name=model_name,
                    ) from exc
                source_label = f"{model_name}@idf.json"
            try:
                if not self._local_model_path:
                    path = hf_hub_download(
                        model_name, "idf.json", token=token, revision=revision
                    )
                with open(path, encoding="utf-8") as handle:
                    raw = json.load(handle)
            except Exception as exc:
                raise ModelUnavailableError(
                    f"failed to load idf.json of sparse model {model_name}: {exc}",
                    role=_SPARSE_ROLE,
                    model_name=model_name,
                ) from exc
            idf = {str(token_text): float(weight) for token_text, weight in raw.items()}
            self._idf = idf
            logger.info(
                "idf.json loaded for %s (%d tokens)",
                source_label,
                len(idf),
            )
            return idf

    # ------------------------------------------------------------------ #
    # Инференс
    # ------------------------------------------------------------------ #

    def _tokenize(self, texts: Sequence[str], max_tokens: int) -> Any:
        tokenizer = self._tokenizer
        if tokenizer is None:  # pragma: no cover - защита инварианта
            raise ModelUnavailableError(
                f"tokenizer for sparse model {self.model_name} is not loaded",
                role=_SPARSE_ROLE,
                model_name=self.model_name,
            )
        return tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=max_tokens,
            return_tensors="pt",
            return_token_type_ids=False,
        )

    def _forward_batch(
        self, texts: Sequence[str], max_tokens: int, top_terms: int
    ) -> List[SparseVector]:
        """Один forward-проход: logits → нелинейность → max → top-k → sort."""
        torch = _import_torch(self.model_name)
        model = self._model
        if model is None:  # pragma: no cover - защита инварианта
            raise ModelUnavailableError(
                f"sparse model {self.model_name} is not loaded",
                role=_SPARSE_ROLE,
                model_name=self.model_name,
            )
        encoded = self._tokenize(texts, max_tokens)
        encoded = encoded.to(model.device)
        with torch.inference_mode():
            logits = model(**encoded).logits

        # research-03 §3.1 / research-01 §2: relu(logits) * attention_mask.
        weights = torch.relu(logits.float())
        if self._provider == PROVIDER_SPLADE:
            # SPLADE-нелинейность log(1 + relu(x)) — только для Naver-весов.
            weights = torch.log1p(weights)
        weights = weights * encoded["attention_mask"].unsqueeze(-1).to(weights.dtype)
        pooled = weights.max(dim=1).values  # (B, vocab)

        special_ids = [int(token_id) for token_id in getattr(
            self._tokenizer, "all_special_ids", []
        )]
        if special_ids:
            pooled[:, special_ids] = 0.0

        vectors: List[SparseVector] = []
        for row in pooled:
            active = (row > 0).nonzero(as_tuple=False).squeeze(1)
            if active.numel() == 0:
                vectors.append(SparseVector(indices=(), values=()))
                continue
            ids = active.detach().cpu().tolist()
            scores = row[active].detach().cpu().tolist()
            vectors.append(
                finalize_sparse(dict(zip(ids, scores)), top_terms)
            )
        return vectors
