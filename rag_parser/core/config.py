import re
from pathlib import Path
from typing import List

from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PACKAGE_ROOT = Path(__file__).resolve().parent.parent

# A.6 ТЗ: instruction-префикс поискового запроса (значение по умолчанию).
DEFAULT_EMBEDDING_QUERY_INSTRUCTION = (
    "Given a web search query, retrieve relevant passages that answer the query"
)

EMBEDDING_DEVICE_CHOICES = ("auto", "cpu", "cuda")
EMBEDDING_DTYPE_CHOICES = ("auto", "float32", "float16")
QDRANT_MODE_CHOICES = ("server", "local")
VECTOR_STORE_CHOICES = ("qdrant", "memory")

# Sparse-энкодеры (I2-T2): решение владельца B5 — дефолт Apache-2.0, не NC.
SPARSE_PROVIDER_CHOICES = ("neural_sparse", "splade", "lexical", "stub")
# research-03 §3.1: logits (B, 512, ~106k) на батче 32 ≈ 6.9 ГБ → OOM.
SPARSE_BATCH_SIZE_MAX = 32
DEFAULT_SPARSE_MODEL_NAME = (
    "opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1"
)

# M-01: HF-revision — commit SHA или тег. Пустая строка = ветка по умолчанию
# (dev/офлайн-режим); непустое значение фиксирует мутабельную ссылку HF Hub.
HF_REVISION_MAX_LEN = 200
HF_REVISION_PATTERN = re.compile(r"^[A-Za-z0-9._/-]+$")

# M-02 (security-I4-T7): границы предела чанков на документ. Нижняя граница
# не даёт «выключить» защиту почти нулевым лимитом, верхняя — оставляет
# запас для очень больших документов (10k по умолчанию).
MAX_CHUNKS_PER_DOCUMENT_MIN = 100
MAX_CHUNKS_PER_DOCUMENT_MAX = 1_000_000


def _check_hf_revision(value: str) -> str:
    """Нормализует revision: ``strip``, запрет пробелов/``..``/лишних символов."""
    revision = value.strip()
    if not revision:
        return ""
    if len(revision) > HF_REVISION_MAX_LEN:
        raise ValueError(
            f"revision must be at most {HF_REVISION_MAX_LEN} characters; "
            f"got {len(revision)}"
        )
    # ``..`` формально проходит по классу символов, но это path traversal и не
    # является ни SHA, ни тегом — отвергаем явно (AC-2).
    if ".." in revision:
        raise ValueError(f"revision must not contain '..'; got {revision!r}")
    if not HF_REVISION_PATTERN.fullmatch(revision):
        raise ValueError(
            "revision may contain only [A-Za-z0-9._/-] (no whitespace); "
            f"got {revision!r}"
        )
    return revision


def _check_choice(value: str, choices: tuple, field_name: str) -> str:
    """Проверяет значение ENUM-поля; ошибка → ValidationError при старте."""
    if value not in choices:
        raise ValueError(
            f"{field_name} must be one of {', '.join(choices)}; got {value!r}"
        )
    return value


DEFAULT_DEDOC_OUTPUT_DIR = str(PACKAGE_ROOT / "output" / "dedoc_results")

DEFAULT_SUPPORTED_EXTENSIONS = [
    # Офисные (dedoc конвертирует .doc/.odt/.rtf через LibreOffice)
    ".docx",
    ".doc",
    ".odt",
    ".rtf",
    # Табличные
    ".xlsx",
    ".xls",
    ".csv",
    ".tsv",
    # PDF (Docling: текст, сканы через встроенный OCR, таблицы)
    ".pdf",
    # Изображения (упаковываются в PDF через img2pdf → Docling)
    ".png",
    ".jpg",
    ".jpeg",
    # Текстовые и разметка
    ".html",
    ".htm",
    ".txt",
    ".xml",
    ".md",
]


class Settings(BaseSettings):
    MAX_FILE_SIZE_MB: int = 50
    DEFAULT_CHUNK_SIZE: int = 200
    DEFAULT_OVERLAP: int = 50
    # --- Документная модель semantic-чанкера ---
    # Устарело, удаляется в I5: semantic-чанкинг перейдёт на EMBEDDING_*.
    # Пока используется rag_parser/chunkers/semantic.py.
    SEMANTIC_MODEL_NAME: str = "deepvk/USER-bge-m3"
    SEMANTIC_THRESHOLD: float = 0.5
    TEMP_DIR: str = "./temp"
    DEDOC_OUTPUT_DIR: str = DEFAULT_DEDOC_OUTPUT_DIR
    LOG_LEVEL: str = "INFO"
    DOC_STORE_MAX_ITEMS: int = 64
    SUPPORTED_EXTENSIONS: List[str] = DEFAULT_SUPPORTED_EXTENSIONS
    # ТЗ 3.2: в крошку входят максимум ДВА последних уровня заголовков.
    # Например 1.1 -> 1.1.1 -> 1.1.1.1 даёт "1.1.1 Название > 1.1.1.1 Название".
    # 0 или меньше отключает ограничение (весь путь) — для отладки.
    BREADCRUMB_MAX_DEPTH: int = 2
    TREE_TEXT_PREVIEW_LEN: int = 30

    # --- Docling: PDF и изображения → Markdown ---
    # PDF и изображения извлекаются ТОЛЬКО через Docling. Изображения
    # (.png/.jpg/.jpeg) сначала упаковываются в PDF через img2pdf.
    # OCR и распознавание таблиц включены; для сканов работает встроенный
    # в PDF-пайплайн Docling OCR (движок выбирается ниже).
    DOCLING_DO_OCR: bool = True
    DOCLING_DO_TABLE_STRUCTURE: bool = True
    # OCR-движок внутри Docling: easyocr | tesseract | tesserocr | rapidocr.
    DOCLING_OCR_ENGINE: str = "easyocr"
    # Языки OCR (comma-separated).
    DOCLING_OCR_LANGS: str = "ru,en"

    # --- Dense-эмбеддинги (A.6) ------------------------------------------
    # Только примитивы: Settings импортируется без torch/transformers.
    EMBEDDING_PROVIDER: str = "qwen3"  # qwen3 | stub
    EMBEDDING_MODEL_NAME: str = "Qwen/Qwen3-Embedding-0.6B"
    # M-01: commit SHA/тег HF-репозитория; пусто — ветка по умолчанию.
    EMBEDDING_REVISION: str = ""
    # M-01 (I2-T7b): 1 — отказ старта, если любой из *_REVISION пуст
    # (prod-профиль). 0 — предупреждение в логе при загрузке весов.
    HF_REQUIRE_PINNED_REVISION: bool = False
    # Размерность; смена требует пересоздания коллекции Qdrant.
    EMBEDDING_DIM: int = 1024
    EMBEDDING_DEVICE: str = "auto"  # auto | cpu | cuda
    EMBEDDING_DTYPE: str = "auto"  # auto | float32 | float16
    EMBEDDING_BATCH_SIZE: int = 32
    # M-02 (security-I4-T7): предел числа чанков/векторов на один документ.
    # Проверяется use case-ом до delete/upsert и до расчёта векторов: один
    # запрос не может материализовать неограниченный объём памяти.
    MAX_CHUNKS_PER_DOCUMENT: int = 10_000
    EMBEDDING_MAX_TOKENS: int = 8192
    EMBEDDING_QUERY_INSTRUCTION: str = DEFAULT_EMBEDDING_QUERY_INSTRUCTION

    # --- Sparse-эмбеддинги (A.6, адаптировано I2-T2) ----------------------
    # neural_sparse | splade | lexical | stub. Дефолт — Apache-2.0 модель
    # OpenSearch (research-03); naver/splade-v3 (CC-BY-NC-SA-4.0, gated)
    # остаётся опцией сравнения и НЕ является дефолтом (решение B5).
    SPARSE_PROVIDER: str = "neural_sparse"
    SPARSE_MODEL_NAME: str = DEFAULT_SPARSE_MODEL_NAME
    # M-01: revision используется и для весов, и для ``idf.json``.
    SPARSE_REVISION: str = ""
    SPARSE_MAX_TOKENS: int = 512
    SPARSE_TOP_TERMS: int = 256
    # research-03 §3.1: 8 — уже ~1.7 ГБ только на logits; потолок 32 → OOM.
    SPARSE_BATCH_SIZE: int = 8

    # --- Реранкер (A.6) ---------------------------------------------------
    RERANKER_PROVIDER: str = "qwen3"  # qwen3 | stub
    RERANKER_MODEL_NAME: str = "Qwen/Qwen3-Reranker-0.6B"
    # M-01: commit SHA/тег HF-репозитория; пусто — ветка по умолчанию.
    RERANKER_REVISION: str = ""
    RERANKER_MAX_TOKENS: int = 2048
    RERANK_CANDIDATES: int = 50

    # --- Поиск (A.6) ------------------------------------------------------
    SEARCH_PREFETCH_LIMIT: int = 50
    SEARCH_TOP_K: int = 10
    RRF_K: int = 60

    # --- Qdrant / векторное хранилище (A.6) -------------------------------
    QDRANT_MODE: str = "server"  # server | local (local — offline-тесты)
    # I3-T2: путь файлового local-режима. Пусто → ``QdrantClient(":memory:")``
    # (процесс-локально, без диска); непусто → персистентный local для ручных
    # прогонов. Игнорируется при QDRANT_MODE=server.
    QDRANT_LOCAL_PATH: str = ""
    QDRANT_URL: str = "http://localhost:6333"
    # Секрет: не попадает в repr/логи; читать через get_secret_value().
    QDRANT_API_KEY: SecretStr = SecretStr("")
    QDRANT_COLLECTION: str = "rag_dev"
    # Секунды; float допускает доли секунды.
    QDRANT_TIMEOUT_S: float = 10.0
    # modifier: idf для sparse-векторов.
    QDRANT_SPARSE_IDF: bool = False
    # memory — офлайн/тесты; qdrant — реальный стенд, включается явно
    # (``VECTOR_STORE=qdrant`` в .env). Дефолт не должен требовать живого
    # Qdrant: composition root вызывает ensure_collection на первом запросе.
    VECTOR_STORE: str = "memory"

    # --- Идентификаторы по умолчанию (A.6) --------------------------------
    DEFAULT_TENANT_ID: str = "00000000-0000-0000-0000-000000000001"
    DEFAULT_SPACE_ID: str = "00000000-0000-0000-0000-000000000002"
    DEFAULT_SESSION_ID: str = "default"
    # Секрет: не попадает в repr/логи; читать через get_secret_value().
    HF_TOKEN: SecretStr = SecretStr("")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=True,
    )

    @field_validator("TEMP_DIR", "DEDOC_OUTPUT_DIR")
    @classmethod
    def _expand_dir(cls, value: str) -> str:
        return str(Path(value).expanduser())

    @field_validator(
        "EMBEDDING_DIM",
        "EMBEDDING_BATCH_SIZE",
        "EMBEDDING_MAX_TOKENS",
        "SPARSE_MAX_TOKENS",
        "SPARSE_TOP_TERMS",
        "SPARSE_BATCH_SIZE",
        "RERANKER_MAX_TOKENS",
        "RERANK_CANDIDATES",
        "SEARCH_PREFETCH_LIMIT",
        "SEARCH_TOP_K",
        "RRF_K",
        "QDRANT_TIMEOUT_S",
    )
    @classmethod
    def _require_positive(cls, value):
        # Размерности, батчи, лимиты и таймауты должны быть > 0, иначе
        # векторный контур стартует в заведомо нерабочем режиме.
        if value <= 0:
            raise ValueError("value must be greater than 0")
        return value

    @field_validator("EMBEDDING_REVISION", "SPARSE_REVISION", "RERANKER_REVISION")
    @classmethod
    def _check_model_revision(cls, value: str) -> str:
        # Невалидный revision — ошибка старта, а не «тихо ветка по умолчанию»:
        # иначе пин не работает, но выглядит заданным (M-01).
        return _check_hf_revision(value)

    @field_validator("EMBEDDING_DEVICE")
    @classmethod
    def _check_embedding_device(cls, value: str) -> str:
        return _check_choice(value, EMBEDDING_DEVICE_CHOICES, "EMBEDDING_DEVICE")

    @field_validator("EMBEDDING_DTYPE")
    @classmethod
    def _check_embedding_dtype(cls, value: str) -> str:
        return _check_choice(value, EMBEDDING_DTYPE_CHOICES, "EMBEDDING_DTYPE")

    @field_validator("SPARSE_PROVIDER")
    @classmethod
    def _check_sparse_provider(cls, value: str) -> str:
        # Неизвестный провайдер ловится на старте (REQ-9), без fallback.
        return _check_choice(value, SPARSE_PROVIDER_CHOICES, "SPARSE_PROVIDER")

    @field_validator("SPARSE_BATCH_SIZE")
    @classmethod
    def _check_sparse_batch_size(cls, value: int) -> int:
        # Верхняя граница: logits (B, 512, ~106k) fp32 растут линейно по B.
        if value > SPARSE_BATCH_SIZE_MAX:
            raise ValueError(
                f"SPARSE_BATCH_SIZE must be <= {SPARSE_BATCH_SIZE_MAX}; "
                f"got {value} (logits of a masked-LM over ~106k vocab will OOM)"
            )
        return value

    @field_validator("QDRANT_MODE")
    @classmethod
    def _check_qdrant_mode(cls, value: str) -> str:
        return _check_choice(value, QDRANT_MODE_CHOICES, "QDRANT_MODE")

    @field_validator("MAX_CHUNKS_PER_DOCUMENT")
    @classmethod
    def _check_max_chunks_per_document(cls, value: int) -> int:
        # Слишком маленький лимит сломал бы индексацию обычных документов,
        # слишком большой — не защищает от OOM (M-02).
        if not MAX_CHUNKS_PER_DOCUMENT_MIN <= value <= MAX_CHUNKS_PER_DOCUMENT_MAX:
            raise ValueError(
                "MAX_CHUNKS_PER_DOCUMENT must be between "
                f"{MAX_CHUNKS_PER_DOCUMENT_MIN} and "
                f"{MAX_CHUNKS_PER_DOCUMENT_MAX}; got {value}"
            )
        return value

    @field_validator("VECTOR_STORE")
    @classmethod
    def _check_vector_store(cls, value: str) -> str:
        return _check_choice(value, VECTOR_STORE_CHOICES, "VECTOR_STORE")

    @property
    def max_file_size_bytes(self) -> int:
        return self.MAX_FILE_SIZE_MB * 1024 * 1024

    @property
    def supported_extensions_set(self) -> set:
        return {ext.lower() for ext in self.SUPPORTED_EXTENSIONS}

    def ensure_temp_dir(self) -> Path:
        path = Path(self.TEMP_DIR)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def ensure_dedoc_output_dir(self) -> Path:
        path = Path(self.DEDOC_OUTPUT_DIR)
        path.mkdir(parents=True, exist_ok=True)
        return path


settings = Settings()
