# Архитектура BEAR RAG

Как устроена система: из каких компонентов состоит, что происходит с документом
на каждом этапе и где проходят границы слоёв.

- [Компоненты репозитория](#компоненты-репозитория)
- [Пайплайн обработки документа](#пайплайн-обработки-документа)
- [Слои и контракты](#слои-и-контракты)
- [Профили и конфигурация](#профили-и-конфигурация)

---

## Компоненты репозитория

| Каталог | Роль | Границы |
|---|---|---|
| `bear/` | **Прод-срез BEAR**: домен, порты, use cases, PostgreSQL/MinIO/Redis/Qdrant/Infinity-адаптеры, FastAPI, worker, Alembic | Не импортирует `streamlit`, `eval/`; не содержит UI |
| `stand/` | **Интерактивный стенд** на Streamlit: конфигурация, загрузка, чанкинг, индекс, retrieval-чат, прогоны | Не пишет в PostgreSQL/MinIO/Redis; артефакты — в `stand/runs/` |
| `rag_parser/` | **Библиотека парсинга и чанкинга**: Dedoc/Docling, 17 расширений, таблицы, breadcrumb, parent-child, локальные dense/sparse/rerank-модели | Не знает про BEAR, PostgreSQL и ACL |
| `eval/` | Офлайн-бенчмарк retrieval-качества (MIRACL RU, RuBQ 2.0, MILCO) | Не используется стендом и `bear/` в runtime |
| `deploy/` | Compose для Qdrant и полного стека BEAR, скрипты установки ML-стека | Секреты — только локально, в git — плейсхолдеры |
| `configs/models.yaml` | Единственный источник моделей (dense/sparse/rerank) | Автоскан HF-кэша запрещён |
| `docs/` | Runbook, baseline, замеры, ADR, research, security-отчёты | `docs/specs/`, `docs/ADR/`, `docs/research/` — рабочие документы |

Границы зафиксированы в ADR-012…017 (`docs/ADR/`).

---

## Пайплайн обработки документа

Ниже — сквозной путь документа: от файла до ранжированной выдачи. Каждый
этап имеет отдельный код и тесты; стенд показывает его результат в UI,
прод-срез выполняет его в API/worker.

### 2.1. Конфигурация и `config_hash`

- Выбираются dense-, sparse- и rerank-модели, стратегия чанкинга и параметры.
- Источник моделей — только `configs/models.yaml`; запись содержит
  `provider`, `source`, `dimension`, `pooling`, `dtype`, `sha256`,
  `trust_remote_code` и т.д.
- Из канонического JSON (модели + чанкер + версии схемы) считается SHA-256 —
  `config_hash`. Первые 16 символов дают имя коллекции:
  `rag_stand_<hash16>` (стенд) или `rag_<hash16>` (прод).
- Любое изменение, влияющее на векторы или границы чанков, меняет hash и
  создаёт новую коллекцию. Старый индекс остаётся для сравнения.
- Код: `bear/domain/retrieval.py`, `bear/infrastructure/models/manifest.py`,
  `bear/composition.py`, `stand/models.py`.

### 2.2. Загрузка документа (upload)

- API принимает multipart `file`, опциональный `Idempotency-Key`.
- Проверяются расширение, MIME, размер (`BEAR_MAX_UPLOAD_BYTES`), права
  (`can_upload`).
- Создаётся `Document(UPLOADING)`, оригинал кладётся в MinIO/S3,
  сохраняется `StoredObject`, документ переходит в `UPLOADED`, создаётся
  `IngestionJob(QUEUED)` и публикуется в Redis Stream.
- При ошибке хранилища выполняется компенсация: объект и документ не
  остаются в промежуточном состоянии.
- Код: `bear/application/upload_document.py`, `bear/presentation/routes.py`,
  `bear/infrastructure/storage/minio.py`, `bear/infrastructure/messaging/redis_streams.py`.

### 2.3. Ингестия (worker)

- Worker читает `ingestion.jobs` через consumer group, делает `XACK`,
  повторяет попытки с backoff, после `BEAR_WORKER_MAX_ATTEMPTS` отправляет
  job в DLQ, а документ — в `FAILED`.
- Состояния: `QUEUED → PROCESSING → COMPLETED/FAILED`; документ:
  `UPLOADING → UPLOADED → PROCESSING → READY/FAILED`.
- Повторный job после `COMPLETED` идемпотентен; после `FAILED` — допустим.
- Код: `bear/worker/worker.py`, `bear/application/process_document.py`.

### 2.4. Парсинг

- Выбор парсера по расширению: `.pdf`, `.png`, `.jpg`, `.jpeg` → Docling
  (текст, OCR, таблицы); офисные/табличные/текстовые форматы → Dedoc;
  `.doc/.odt/.rtf` требуют LibreOffice, `.xls` конвертируется LibreOffice.
- Результат — `ParsedDocument`: Markdown, блоки контента, дерево,
  метаданные, вложения (сейчас `NoopAttachmentExtractor`, изображения не
  извлекаются).
- Код: `bear/infrastructure/parsing/rag_parser_adapter.py`,
  `rag_parser/parsers/`, `rag_parser/api/dependencies.py`.

### 2.5. Чанкинг

- Таблицы всегда обрабатываются `TableChunkerRAG`: **одна строка данных +
  заголовок** на чанк, два представления — Markdown и natural language.
- Текст — стратегия `none/token/fixed/sentence/recursive/semantic`.
- `breadcrumb` (до 2 последних уровней заголовков) добавляется в
  `text_for_embedding`, но не в `text`.
- `parent_id`, `parent_kind` (`section/document/none`), `chunk_order`,
  `block_type` (`text/table/image`) заполняются на этом этапе.
- Код: `rag_parser/chunkers/hybrid.py`, `rag_parser/chunkers/`,
  `bear/infrastructure/chunking/rag_parser_strategy.py`.

### 2.6. Эмбеддинги

- Dense: Qwen3-Embedding-0.6B (1024, `last_token`) или MiniLM-L6-v2
  (384, `mean`), L2-нормализация, instruction-префикс только для query.
- Sparse: OpenSearch neural-sparse, MILCO-300m/650m, `lexical`, `stub`.
- Провайдеры локальные (`local`) или через Infinity (`infinity`); режим
  задаётся `BEAR_EMBEDDING_MODE`, `BEAR_SPARSE_MODE`, `BEAR_RERANK_MODE`.
- Устройство локальных моделей: `BEAR_MODEL_DEVICE=auto|cpu|cuda|mps`;
  `auto` выбирает CUDA → MPS (Apple Silicon) → CPU. В `prod` с
  `BEAR_*_MODE=infinity` локальные веса не загружаются — инференс на
  Infinity-сервисе.
- Батчи: dense — `EMBEDDING_BATCH_SIZE`, sparse — `SPARSE_BATCH_SIZE`;
  битые/нефинитные векторы отбрасываются с ошибкой до записи.
- Код: `bear/infrastructure/models/`, `bear/infrastructure/embeddings/`,
  `rag_parser/infrastructure/`.

### 2.7. Индексация в Qdrant

- Коллекция: named vectors `dense` (Cosine) и `sparse` (dot product,
  опционально IDF); payload-индексы по `tenant_id`, `space_id`,
  `document_id`, `parent_id`, `parent_kind`, `block_type`,
  `document_version`, `sequence`, `chunk_order`, `config_hash`, `mime_type`.
- `point.id == chunk.id`; изоляция tenant/space — payload-фильтром, а не
  суффиксом id.
- `ensure_collection` идемпотентен и проверяет размерность/sparse;
  `delete_by_document` считает точки до удаления; `upsert` батчит по 64.
- Payload содержит `text` и `text_for_embedding`, поэтому выдача и реранк
  не читают PostgreSQL на горячем пути.
- Код: `bear/domain/schema.py`, `bear/infrastructure/vector/qdrant.py`,
  `bear/infrastructure/vector/memory.py`.

### 2.8. Поиск: dense + sparse → RRF → rerank

- ACL-фильтр `tenant_id + space_id` добавляется **до** чтения данных.
- Dense `embed_query` и sparse `encode_query` выполняются параллельно;
  ANN-ветки dense и sparse — тоже параллельно (`asyncio.gather`).
- RRF: `score(d) = Σ 1/(RRF_K + rank_i(d))`, `RRF_K=60`, ранги с 1,
  отсутствие ветки даёт 0; сортировка по score desc, тай-брейк `chunk_id`.
- В реранк уходят первые `rerank_candidates` (20); пассаж —
  `text_for_embedding or text` ребёнка; `use_rerank=false` не загружает
  реранкер.
- Все скоры санируются: `nan/inf → 0.0`, `None` остаётся `None`;
  `json.dumps(..., allow_nan=False)` не падает.
- Код: `bear/application/search.py`, `bear/domain/retrieval.py`.

### 2.9. Parent-child и дедупликация

- После реранка берутся top-`top_k` детей.
- `parent_kind=section` разворачивается в чанки
  `(document_id, version, parent_id)` по `chunk_order`; `document`/`none`
  не разворачивается.
- Текст родителя собирается через `\n\n`, лимит `PARENT_MAX_CHARS=6000`,
  флаг `truncated`.
- Дедупликация: ключ `(document_id, version, parent_id)` для section,
  `(document_id, version, chunk_id)` для leaf; `score` — максимум по
  `matched_children`.
- Код: `bear/application/search.py`, `bear/domain/retrieval.py`.

### 2.10. API и наблюдаемость

- `POST /v1/spaces/{space_id}/documents` → 202 `{document_id, job_id}`
- `GET /v1/spaces/{space_id}/documents` — список
- `GET/DELETE /v1/documents/{id}`; `GET /v1/documents/{id}/original` —
  302 presigned URL или поток
- `POST /v1/spaces/{space_id}/search` — `results`, `diagnostics`, `timings`
- `GET /v1/models`, `/healthz`, `/readyz`
- `include_diagnostics=true` — только `SPACE_ADMIN`/`SYSTEM_ADMIN`, иначе 403.
- Тайминги: `embedding_ms`, `sparse_ms`, `dense_search_ms`,
  `sparse_search_ms`, `fusion_ms`, `rerank_ms`, `parent_ms`, `total_ms`.
- Код: `bear/presentation/`.

### 2.11. Стенд

- Streamlit multipage: Home, Upload, Chunking, Index, Chat, Runs.
- Показывает Markdown, таблицу чанков, `text` vs `text_for_embedding`,
  таблицы, дерево, метаданные, статистику индекса, ветки dense/sparse,
  RRF, кандидатов реранка, top-k детей, родителей и тайминги.
- Смена модели/чанкинга инвалидирует индекс в UI и создаёт новый run;
  старый run остаётся в `stand/runs/`.
- Код: `stand/`.

![Стенд BEAR RAG: чанкинг документа](assets/screens/stand-chunking.png)

_Chunking: Markdown-предпросмотр, таблицы и разбиение на чанки с breadcrumb._

### 2.12. Безопасность и ACL

- `AuthenticationProvider`: dev `X-User-Id` или OIDC; в prod `allow_all`
  запрещён, dev-auth — только с явным `BEAR_ALLOW_DEV_AUTH=1`.
- `AuthorizationService`: роли `USER`, `SPACE_ADMIN`, `SYSTEM_ADMIN`;
  проверки `can_upload`, `can_search`, `can_read_document`,
  `can_delete_document`, `can_admin_space`, `can_admin_system`.
- Секреты — `SecretStr`/ENV, не логируются; presigned TTL ≤ 900 с;
  `trust_remote_code` только для `local_path` + sha256.
- Security-гейт: bandit, pip-audit, gitleaks, grep секретов.

---

## Слои и контракты

### 3.1. Где лежит схема классов

**Исходная схема классов** — `main_contracts.png` (владельцы классов:
Даниил, Лёша, Андрей, Давид, Саша, Серёжа, Никита). Файл лежал вне
репозитория, в `~/Downloads/main_contracts.png`; его копия добавлена в
`docs/diagrams/main_contracts.png`.

**Действующий контракт** (по нему писан код и тесты) — принятое ТЗ
`docs/specs/bear-stand-and-retrieval.md`:

- Приложение B — порты и DTO;
- Приложение C — payload/коллекция Qdrant;
- Приложение D — схема PostgreSQL и миграции;
- Приложение E/F — манифест моделей и `config_hash`;
- Приложение G — API;
- ADR-012…017 — границы и решения.

Схема классов и ТЗ совпадают по **ответственностям и составу классов**;
отдельные сигнатуры в ТЗ уточнены (например, поиск возвращает родителей и
trace, а не `list[tuple[Chunk, float]]`). Это осознанная эволюция, а не
расхождение архитектуры.

### 3.2. Слои

```text
Presentation (FastAPI)      Worker (Redis Streams)
        │                           │
        └──────────► Application ◄──┘
                         │
                      Domain  ◄── Ports (Protocol)
                         ▲
                  Infrastructure (PostgreSQL, Qdrant, MinIO,
                                  Redis, Infinity, HF-модели)
```

Правило зависимостей: `Presentation → Application → Domain ← Infrastructure`.
`bear.domain` не импортирует SQLAlchemy/Qdrant/torch/redis; это проверяется
тестом `bear/tests/domain/test_domain_import.py`.

### 3.3. Соответствие схеме классов

| Класс/группа из схемы | Реализация | Статус |
|---|---|---|
| `Authentication` | `DevAuthenticationProvider`, `OidcAuthenticationProvider` | ✅ ответственность та же; возвращается `User`, id внутри сущности |
| `AuthorizationService` | `AuthorizationService` + алиасы `check_*`; `AllowAllAuthorization` только stand/dev | ✅ 1-в-1 по методам |
| `API_Presentation` | `bear/presentation/{api,routes,deps,schemas,errors}.py` | ✅ маршруты и ACL; ответы — API-DTO вместо доменных кортежей |
| `UploadDocumentService` | `bear/application/upload_document.py` | ✅ полный поток + идемпотентность/компенсация; сигнатура уточнена ТЗ |
| `SearchService` | `bear/application/search.py` | ✅ dense/sparse/RRF/rerank/parents/trace; возвращает `SearchResponse` |
| `GetOriginalDocumentService` | `bear/application/get_original.py` | ✅ presigned URL/поток; принимает `User`, а не `user_id` |
| `ProcessDocumentUseCase` | `bear/application/process_document.py` | ✅ state machine; `ProcessRequest/ProcessResult` |
| `IngestionWorker` | `bear/worker/worker.py` | ✅ consumer group, ack, retry, DLQ |
| `ChunkingStrategyFactory` | `bear/infrastructure/chunking/rag_parser_strategy.py` | ✅ фабрика по имени/параметрам |
| `DocumentParser` | `RagParserDocumentParser` | ✅ `parse(document, data)`; выбор парсера по расширению внутри `rag_parser` |
| `ChunkingStrategy` | `RagParserChunkingStrategy` | ✅ `chunk(parsed, config)` |
| `DocumentRepository` | `PostgresDocumentRepository`, `InMemoryDocumentRepository` | ✅ CRUD, soft delete, checksum |
| `ChunkRepository` | `PostgresChunkRepository`, `InMemoryChunkRepository` | ✅ создание/выборка/удаление; `get_by_ids` не нужен — payload и `scroll_by_parent` закрывают сценарий |
| `IngestionJobRepository` | `PostgresIngestionJobRepository`, `InMemoryIngestionJobRepository` | ✅ create/get/update/claim |
| `SpaceRepository`, `SpaceMembershipRepository` | PG + memory | ✅ |
| `StoredObjectRepository` | `PostgresStoredObjectRepository`, `InMemoryStoredObjectRepository` | ✅ добавлен в MVP 0.1, подключён в composition |
| `SpaceRetrievalConfigRepository` | PG + memory | ✅ |
| `VectorStore` / `VectorIndex` | `QdrantVectorIndex`, `InMemoryVectorIndex` | ✅ полный набор: ensure/upsert/delete/search/scroll/stats |
| `EmbeddingProvider` | `LocalEmbeddingProvider`, `InfinityEmbeddingProvider` | ✅ embed/embed_batch/embed_query/info |
| `SparseEncoder` | `LocalSparseEncoder`, `InfinitySparseEncoder` | ✅ encode/encode_batch/encode_query/info |
| `Reranker` | `LocalReranker`, `InfinityReranker` | ✅ rerank/info |
| `ObjectStorage` | `MinioObjectStorage`, `InMemoryObjectStorage` | ✅ put/get/open_stream/delete/presigned_url |
| `CacheStore` | `RedisCacheStore`, `InMemoryCacheStore` | ✅ get/set/delete (set возвращает `None`, а не `bool` — внутренняя деталь) |
| `StreamsPublisher` | `RedisStreamsPublisher`, `InMemoryStreamsPublisher` | ✅ publish возвращает id сообщения (полезнее `bool`) |
| Сущности/DTO | `bear/domain/entities.py`, `dto.py`, `enums.py` | ✅ все сущности BEAR + расширения для parent-child/trace |

### 3.4. Осознанные отступления от старой схемы

1. **Поиск возвращает родителей и trace**, а не `list[tuple[Chunk, float]]`:
   требование REQ-R7/R8 и ADR-015/016; иначе нельзя показать
   `matched_children`, дедупликацию и диагностику.
2. **Upload/Process/GetOriginal принимают доменные запросы** (`UploadRequest`,
   `ProcessRequest`, `User`), а не сырые `document/original/job_id`: так
   проверяются ACL, идемпотентность и компенсация.
3. **`DocumentParser.supports` не нужен**: выбор парсера выполняет
   `rag_parser.get_parser` по расширению; порт остаётся тонким.
4. **`ChunkRepository.get_by_ids` не реализован**: текст чанка уже в payload
   Qdrant, а parent expansion идёт через `VectorIndex.scroll_by_parent`.
5. **`StoredObjectRepository.update` не реализован**: объект после создания
   неизменяем; версии документа создают новые объекты. Порт содержит
   `create/get/list_by_document/delete` — этого достаточно для upload,
   delete и get_original.
6. **`CacheStore.set`/`StreamsPublisher.publish` возвращают `None`/`str`**,
   а не `bool`: id сообщения и отсутствие ошибки — более полезный контракт;
   вызывающий код уже это использует.
7. **`API_Presentation` — FastAPI-роуты**, а не методы с `jwt` в аргументах:
   токен извлекается зависимостью `get_current_user`.

Все отступления зафиксированы в ТЗ/ADR и покрыты тестами; ни одно не меняет
границы слоёв.

## Профили и конфигурация

| `BEAR_PROFILE` | Что создаётся в `bear/` | Модели/хранилища | Когда использовать |
|---|---|---|---|
| `stand` | in-memory репозитории и vector index | локальные модели; Qdrant использует сам стенд | интерактивный стенд |
| `dev` | in-memory репозитории и vector index | stub/local | быстрые API/unit-прогоны без PG/MinIO/Redis |
| `prod` | PostgreSQL + MinIO + Redis + Qdrant + Infinity/локальные модели | полный стек | приёмка и прод |

Неизвестный профиль/режим и неполный prod-конфиг дают
`ConfigurationError` **до** сетевых вызовов; «тихого» fallback нет.

Ключевые переменные:

| Переменная | Значения | Назначение |
|---|---|---|
| `BEAR_AUTH_MODE` | `dev` / `oidc` | аутентификация |
| `BEAR_ACL_MODE` | `enforce` / `allow_all` | `allow_all` запрещён в prod |
| `BEAR_EMBEDDING_MODE` | `infinity` / `local` | dense |
| `BEAR_SPARSE_MODE` | `infinity` / `local` | sparse |
| `BEAR_RERANK_MODE` | `infinity` / `local` / `none` | rerank |
| `BEAR_QDRANT_MODE` | `server` / `local` | Qdrant |
| `BEAR_DENSE_MODEL_ID` | id из манифеста | dense-модель |
| `BEAR_SPARSE_MODEL_ID` | id из манифеста | sparse-модель |
| `BEAR_RERANK_MODEL_ID` | id из манифеста | rerank-модель |
| `BEAR_CHUNKING_STRATEGY` | `token/sentence/semantic/recursive` | чанкинг |
| `BEAR_CHUNK_SIZE` / `BEAR_CHUNK_OVERLAP` | int | параметры чанкинга |
| `BEAR_TOP_K` / `BEAR_PREFETCH` / `BEAR_RERANK_CANDIDATES` | int | лимиты поиска |

Полный список — `deploy/bear/.env.example`.
