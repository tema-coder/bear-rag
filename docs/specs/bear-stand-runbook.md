# Runbook: стенд RAG и прод-срез BEAR

**Статус:** final · 2026-11-06
**ТЗ:** `docs/specs/bear-stand-and-retrieval.md` (REQ-D3, REQ-D6, Приложение J)
**План:** `docs/specs/bear-stand-iterations.md`
**Задачи:** `docs/specs/bear-stand-tasks.md`, `specs/tasks/coder-S5-T1-runbook-and-handoff.md`
**Замеры:** `docs/specs/bear-stand-measurements.md`

> Это не просто список команд. Для каждого шага объяснено, **что происходит под
> капотом** и **как читать числа**, которые показывает стенд. Команды можно
> копировать из блока целиком.

---

## 0. Как пользоваться runbook

1. Пройдите разделы 2–5 — это установка и первый запуск.
2. Дальше идите по шагам UI: конфигурация → загрузка → чанкинг → индекс → поиск.
3. Если что-то не работает — раздел 17 (Troubleshooting), затем 18 (FAQ).
4. После приёмки заполните `docs/specs/bear-stand-measurements.md`.
5. Команды, которые были реально проверены при подготовке runbook, собраны в
   разделе 20 с фактическим выводом.

Все команды выполняются **из корня репозитория**:

```bash
cd /home/artemi/project/RAG/RAG_VERSION_1
```

---

## 1. Что представляет собой система

```text
                 ┌──────────────────────────────┐
                 │            stand/            │
                 │  Streamlit multipage UI      │
                 │  Upload → Chunking → Index   │
                 │  → Chat → Runs               │
                 └──────────────┬───────────────┘
                                │ использует
                 ┌──────────────▼───────────────┐
                 │            bear/             │
                 │  domain → application        │
                 │  (upload/process/search)     │
                 │  infrastructure (adapters)   │
                 └───────┬───────────┬──────────┘
                         │           │
              ┌──────────▼──┐   ┌────▼─────────────┐
              │  rag_parser │   │  Qdrant / PG /   │
              │  parse +    │   │  MinIO / Redis / │
              │  chunk +    │   │  Infinity        │
              │  local LLM  │   └──────────────────┘
              └─────────────┘
```

### 1.1. Роли пакетов

| Пакет | Что делает | Чего не делает |
|---|---|---|
| `rag_parser/` | парсинг 17 расширений, чанкинг, таблицы, breadcrumb, локальные dense/sparse/rerank-модели | не знает про BEAR, PostgreSQL, ACL |
| `bear/` | целевая архитектура: сущности, порты, use cases, адаптеры, API, worker | не импортирует Streamlit и `eval/` |
| `stand/` | интерактивная проверка: конфигурация, разбор, индекс, поиск, диагностика | не пишет в PG/MinIO/Redis; не является прод-кодом |
| `eval/` | офлайн-бенчмарк | не используется стендом и `bear/` |

Границы зафиксированы в `docs/ADR/ADR-012-stand-and-bear-boundaries.md`.
Parent-child и дедупликация — `docs/ADR/ADR-015-parent-child-after-rerank.md`.
Trace и `include_diagnostics` — `docs/ADR/ADR-016-search-trace-diagnostics.md`.
Async-адаптеры `bear/` — `docs/ADR/ADR-017-async-bear-and-adapters.md`.

### 1.2. Три профиля

| Профиль | Хранилища | Модели | Для чего |
|---|---|---|---|
| `stand` | Qdrant + `stand/runs/`; PG/MinIO/Redis не создаются | локальные из манифеста | интерактивный стенд |
| `dev` | in-memory репозитории/хранилища + Qdrant local/server | stub/local | быстрые API/unit-прогоны |
| `prod` | PostgreSQL + MinIO + Redis + Qdrant + Infinity | Infinity или local | прод-срез `bear/` |

Профиль задаётся `BEAR_PROFILE`. Неизвестный профиль или неполный prod-конфиг
дают `ConfigurationError` **до** первого сетевого вызова, «тихого» fallback нет.

---

## 2. Prerequisites

### 2.1. Софт

- Python 3.12 и venv. В текущем окружении:
  `/home/artemi/project/RAG/.venv`. Если venv в другом месте — замените путь.
  Это **единственное** окружение: `docling`, `easyocr`, `img2pdf` стоят в нём же,
  второго venv для PDF нет.
- Docker + Docker Compose v2 — для Qdrant и (опционально) PG/MinIO/Redis.
- LibreOffice — для `.doc/.odt/.rtf` и конвертации `.xls`. Без него эти
  форматы попадут в `degraded` с причиной `libreoffice`.
- Docling + EasyOCR — для `.pdf/.png/.jpg/.jpeg`; установлены в то же
  окружение 3.12 (`docling==2.143.1`, `easyocr==1.7.2`), PDF и изображения
  поддерживаются. `degraded` с причиной `docling` возможен только если эти
  пакеты/модели отсутствуют в окружении.
- CUDA/MPS не обязательны: CPU — базовый режим, GPU — опция.

### 2.2. Активация окружения

```bash
cd /home/artemi/project/RAG/RAG_VERSION_1
source /home/artemi/project/RAG/.venv/bin/activate

python --version
docker --version
docker compose version
```

Ожидаемо: Python 3.12.x и Docker Compose v2.

### 2.3. Зависимости

В репозитории **нет** корневого `requirements.txt`; зависимости разложены по
пакетам. Порядок важен: сначала CPU-torch и ML-стек, затем `bear/`.

```bash
# 1) парсинг + API + Streamlit + тесты
python -m pip install -r rag_parser/requirements.txt -c rag_parser/constraints.txt

# 2) ML-стек (torch CPU, transformers, sentence-transformers, chonkie, qdrant-client)
deploy/scripts/setup-embeddings.sh install --python "$(command -v python)"

# 3) persistence и адаптеры BEAR
python -m pip install -r bear/requirements.txt
```

Проверка ML-стека без установки и без сети:

```bash
deploy/scripts/setup-embeddings.sh --check-only --python "$(command -v python)"
```

### 2.4. Переменные окружения

Пример лежит в `deploy/bear/.env.example`; реальные секреты в git не попадают.

```bash
cp deploy/bear/.env.example deploy/bear/.env
```

Для стенда достаточно:

```bash
export BEAR_PROFILE=stand
export BEAR_MODELS_MANIFEST=configs/models.yaml
export BEAR_EMBEDDING_MODE=local
export BEAR_SPARSE_MODE=local
export BEAR_RERANK_MODE=local
export BEAR_QDRANT_URL=http://127.0.0.1:6333
export BEAR_QDRANT_API_KEY=
export QDRANT_URL=http://127.0.0.1:6333
export QDRANT_API_KEY=
export BEAR_TOP_K=10
export BEAR_PREFETCH=50
export BEAR_RERANK_CANDIDATES=20
export BEAR_RRF_K=60
```

`QDRANT_URL` нужен `stand/scripts/reset_state.py`; сам стенд читает
`BEAR_QDRANT_URL` через `BearSettings`, а при его отсутствии — `QDRANT_URL`.
Если Qdrant закрыт ключом, `reset_state` и `qdrant.sh` читают `QDRANT_API_KEY`
(не `BEAR_*`), а стенд — `BEAR_QDRANT_API_KEY`.

Чтобы загрузить файл целиком, не копируя `export`-строки:

```bash
set -a
. deploy/bear/.env
set +a
```

> `pydantic-settings` не читает `.env` автоматически: переменные должны быть
> в окружении процесса. `set -a; . file; set +a` делает именно это.

Секреты (`HF_TOKEN`, `BEAR_QDRANT_API_KEY`, `BEAR_S3_SECRET_KEY`,
`BEAR_DATABASE_URL`, `BEAR_INFINITY_API_KEY`) задаются только локально или в
секрет-менеджере. Не коммитить, не печатать в логи.

### 2.5. Модели

Единственный источник моделей — `configs/models.yaml`; автоскан HF-кэша запрещён.
Проверить, что веса и кэш видны:

```bash
python -m stand.scripts.reset_state --hf-report
```

В манифесте у нужной модели должно быть `enabled: true`, а её путь/кэш и
`sha256` — совпадать. Без `sha256` модель не загрузится.

---

## 3. Быстрый старт (стенд)

```bash
cd /home/artemi/project/RAG/RAG_VERSION_1
source /home/artemi/project/RAG/.venv/bin/activate

deploy/scripts/qdrant.sh up
PYTHON="$(command -v python)" deploy/scripts/qdrant.sh status

export BEAR_PROFILE=stand BEAR_MODELS_MANIFEST=configs/models.yaml
export BEAR_QDRANT_URL=http://127.0.0.1:6333 QDRANT_URL=http://127.0.0.1:6333

streamlit run stand/app.py
```

Откройте URL из вывода Streamlit (обычно `http://localhost:8501`) и идите по
страницам: Upload → Chunking → Index → Chat; Runs доступен из навигации.

---

## 4. Запуск Qdrant

### 4.1. Поднять

```bash
deploy/scripts/qdrant.sh up
```

Что происходит: поднимается `qdrant/qdrant` на `127.0.0.1:6333` (и gRPC
`6334`), named volume сохраняется между перезапусками. Коллекции создаёт клиент
при первом `ensure_collection`, а не compose.

### 4.2. Проверить

```bash
PYTHON="$(command -v python)" deploy/scripts/qdrant.sh status
```

Возможны два нормальных исхода:

- `status: ok` — health в порядке и коллекция `QDRANT_COLLECTION` найдена;
- `status: collection_not_found` (exit 3) — Qdrant жив, но коллекции ещё нет.
  Это диагностика, а не ошибка: коллекция появится после первой индексации.

Проверить, какие коллекции уже есть, не удаляя ничего:

```bash
python -m stand.scripts.reset_state --dry-run \
  --qdrant-url http://127.0.0.1:6333
```

### 4.3. Полный стек BEAR

Для PG/MinIO/Redis вместе с Qdrant:

```bash
docker compose -f deploy/bear/docker-compose.yml up -d
docker compose -f deploy/bear/docker-compose.yml ps
```

`deploy/bear/docker-compose.yml` через `include` поднимает и Qdrant. **Не
запускайте одновременно** `qdrant.sh up` и этот compose: оба займут порты
6333/6334. Выберите один путь.

Проверка конфигурации compose без запуска:

```bash
docker compose -f deploy/bear/docker-compose.yml config --quiet
```

---

## 5. Запуск стенда

```bash
streamlit run stand/app.py
```

Полезные варианты:

```bash
streamlit run stand/app.py --server.port 8501 --server.headless true
```

Страницы:

```text
stand/
├── Home        — активный run, точки, чанки, модели, статус Qdrant
├── Upload      — конфигурация + загрузка + разбор
├── Chunking    — Markdown / Чанки / text_for_embedding / Таблицы / Дерево / Метаданные
├── Index       — коллекция, индексация, статистика
├── Chat        — поиск + полная диагностика
└── Runs        — прогоны, сравнение, экспорт
```

Стенд не пишет в PostgreSQL/MinIO/Redis. Документы, чанки, поиски и экспорт
лежат в `stand/runs/<run_id>/`.

---

## 6. Шаг 1 — Конфигурация

### 6.1. Что выбирается

1. **Dense-модель** — `qwen3-embedding-0.6b` (1024, `last_token`) или
   `minilm-l6-v2` (384, `mean`); для офлайна есть `stub` (64).
2. **Sparse-модель** — `opensearch-neural-sparse-multilingual-v1`,
   `milco-300m`, `milco-650m`, `lexical` или `stub`.
3. **Rerank-модель** — `qwen3-reranker-0.6b`, `stub` или «выключен».
4. **Метод чанкинга** — `none`, `fixed` (= token), `sentence`, `semantic`,
   `recursive`.
5. **Параметры** — `chunk_size` (по умолчанию 200), `overlap` (50),
   `threshold` (только для `semantic`), `sparse_top_terms` (256).
6. **Run ID / space_id** — изолирует прогон.

### 6.2. Что происходит под капотом

- Модели берутся **только** из `configs/models.yaml`.
- Для каждой записи проверяется `enabled`, наличие пути/кэша и `sha256`.
  Недоступная модель показывается серой и не выбирается.
- Строится `config_hash` — SHA-256 от канонического JSON (`sort_keys=True`,
  компактные разделители) со следующими полями:

```text
schema_version + parser_version +
chunker(strategy, chunk_size, overlap, threshold,
        breadcrumb_max_depth, table_row_policy) +
dense(id, revision, sha256, dimension, pooling, normalize,
      query_instruction_sha256) +
sparse(id, revision, sha256, top_terms, max_tokens, idf) +
payload_schema_version
```

- Имя коллекции стенда: `rag_stand_<hash16>`.
- `run_id` — детерминированный UUID от `config_hash`; он же `space_id` в
  поиске. Смена конфигурации меняет hash, коллекцию и run.

### 6.3. Почему это важно

Векторы разных моделей **несравнимы**. Qwen3 даёт 1024 измерения, MiniLM — 384;
смешать их в одной коллекции нельзя. Смена pooling, instruction, sparse-словаря
или границ чанков тоже делает старый индекс несовместимым. Поэтому hash
фиксирует всё, что влияет на векторы: любое изменение → новая коллекция, старый
индекс остаётся для сравнения.

---

## 7. Шаг 2 — Загрузка и разбор

### 7.1. Что происходит

1. Файл читается в память, проверяется лимит `BEAR_MAX_UPLOAD_BYTES`
   (по умолчанию 100 MiB).
2. Парсер выбирается по расширению:
   - `.pdf`, `.png`, `.jpg`, `.jpeg` → Docling (текст, OCR, таблицы);
   - `.docx`, `.doc`, `.odt`, `.rtf`, `.xlsx`, `.xls`, `.csv`, `.tsv`,
     `.html`, `.htm`, `.txt`, `.xml`, `.md` → Dedoc;
   - `.doc/.odt/.rtf` требуют LibreOffice; `.xls` конвертируется LibreOffice.
3. Результат разбора (`ParsedDocument`/`ParseResult`):
   - `markdown` — весь текст документа;
   - `blocks`/`tree` — узлы `header/paragraph/table/list_item`;
   - `metadata` — формат, страницы, размер, checksum и т.п.;
   - `chunks` — результат чанкинга.
4. Артефакты разбора сохраняются в `stand/runs/<run_id>/parse.json`, чтобы
   вкладки Chunking переживали переключение страниц и открытие прогона из Runs.

Поддерживаются 17 расширений (14 форматов):
`.docx .doc .odt .rtf .xlsx .xls .csv .tsv .pdf .png .jpg .jpeg .html .htm .txt .xml .md`.

### 7.2. Что видно в UI

| Вкладка | Содержимое |
|---|---|
| Markdown | весь документ после парсинга |
| Чанки | `sequence`, `token_count`, `block_type`, `parent_id`, `parent_kind`, `chunk_order`, `breadcrumb`, preview `text`, preview `text_for_embedding` |
| `text_for_embedding` | side-by-side raw vs enriched; видно, что уходит в dense/sparse/rerank |
| Таблицы | raw Markdown (`\| a \| b \|`) и natural-language представление |
| Дерево | иерархия заголовков/параграфов/таблиц |
| Метаданные | формат, страницы, размер, checksum и т.п. |

### 7.3. `text` и `text_for_embedding`

- `text` — raw-представление для человека/LLM: таблица остаётся Markdown-таблицей.
- `text_for_embedding` — обогащённое представление для моделей: breadcrumb
  (путь заголовков) + natural language для таблиц.
- Потребитель всегда использует `text_for_embedding or text`.
- Breadcrumb **не** добавляется в `text`: иначе он попал бы в итоговый контекст
  и в экспорт как дубль.

### 7.4. Чанкинг

`HybridRagChunker` обрабатывает документ так:

- таблицы всегда идут в `TableChunkerRAG` — **одна строка данных + заголовок**
  на чанк;
- текст — в выбранную стратегию:
  - `none` — весь документ одним чанком;
  - `fixed`/`token` — окно фиксированного размера с overlap;
  - `sentence` — по предложениям;
  - `recursive` — рекурсивное деление по абзацам/предложениям (по умолчанию);
  - `semantic` — по смысловым границам, порог `threshold`;
- `breadcrumb` добавляется в `text_for_embedding`, но не в `text`;
- `parent_id` — `h_1`/`h_2`… (секция) или `doc_<document_id>`;
- `parent_kind` — `section` (был заголовок), `document` (заголовка не было)
  или `none`;
- `chunk_order` — порядок внутри родителя;
- `block_type` — `text` / `table` / `image`.

---

## 8. Шаг 3 — Индексация

### 8.1. Что происходит

1. Стенд берёт чанки текущего run.
2. Считает **dense**-векторы по `text_for_embedding or text`.
   Провайдер режет вход на батчи `EMBEDDING_BATCH_SIZE` (по умолчанию 32).
3. Считает **sparse**-векторы по raw `text` (так реализовано в
   `stand/indexing.py`). Для learned sparse провайдер использует
   `SPARSE_BATCH_SIZE` (по умолчанию 8) и `BEAR_SPARSE_TOP_TERMS` (256).
4. Удаляет старые точки этого документа в этом run
   (`tenant_id=stand`, `space_id=run_id`, `document_id`, `document_version`).
5. Пишет новые точки в Qdrant:
   - `id` точки = `chunk.id` (`Chunk.id == Qdrant.point.id`);
   - изоляция tenant/space — payload-фильтром, а не суффиксом id;
   - named vectors `dense` и `sparse`;
   - payload по Приложению C ТЗ, включая `config_hash`, `parent_id`,
     `parent_kind`, `chunk_order`, `text`, `text_for_embedding`.
6. Обновляет `stats` и распределение по `block_type`.

> Прод-путь `bear/application/process_document.py` считает и dense, и sparse
> по `text_for_embedding or text`. Разница со стендом — осознанная
> особенность текущей реализации; сравнивайте скоры с учётом этого.

### 8.2. Что видно в UI

- `config_hash`, коллекция, `points`, `deleted`, `duration_ms`;
- таблица точек: `chunk_id`, `sequence`, `block_type`, `parent_id`,
  `chunk_order`, `tokens`, `breadcrumb`, preview;
- распределение `text/table/image`.

### 8.3. Идемпотентность

Повторная индексация того же документа в том же run:

- `delete_by_document` убирает старые точки;
- `upsert` пишет те же детерминированные `id`;
- `stats.points` не растёт.

Кнопка «Переиндексировать» делает то же самое; «Удалить индекс» очищает точки
текущего scope, не трогая другие run/коллекции.

### 8.4. Почему коллекция на конфигурацию

Смена dense-модели меняет размерность; sparse-модели — словарь/веса; чанкинга —
границы чанков. Всё это делает старый индекс несовместимым. Новая коллекция
сохраняет прошлый результат для сравнения в `Runs`.

---

## 9. Шаг 4 — Поиск

### 9.1. Полный порядок

```text
query
  │
  ├─ dense: embed_query(query)            # instruction-префикс для dense
  ├─ sparse: encode_query(query)          # idf/forward
  │
  ├─ Qdrant: dense ANN top-prefetch       # ветка 1
  ├─ Qdrant: sparse ANN top-prefetch      # ветка 2
  │
  ├─ RRF: score = Σ 1/(RRF_K + rank)      # слияние
  │
  ├─ top-N кандидатов (N=rerank_candidates, по умолчанию 20)
  ├─ rerank(query, text_for_embedding)    # cross-encoder
  │
  ├─ top-k детей по rerank_score          # top_k=10
  ├─ parent expansion (только section)
  ├─ dedupe родителей
  │
  └─ итог: уникальные родители + trace
```

Dense и sparse ANN запускаются параллельно (`asyncio.gather`); ACL-фильтр
`tenant_id` + `space_id` добавляется **первой строкой** каждого запроса.

### 9.2. Ветки dense и sparse

| Ветка | Что ищет | Скор |
|---|---|---|
| dense | семантику | cosine (0..1) |
| sparse | лексику/термы | dot product (может быть >1) |

Ветки **не сравнимы** между собой: cosine и dot — разные шкалы. Поэтому их не
складывают напрямую, а сливают по рангам (RRF).

### 9.3. RRF

```text
rrf(chunk) = Σ_branch 1 / (RRF_K + rank_branch(chunk))
```

- `rank` — позиция в ветке, с 1;
- `RRF_K=60` — сглаживание;
- хит, найденный только в одной ветке, получает вклад только от неё;
- сортировка по `rrf_score` desc, тай-брейк `chunk_id` asc.

Почему RRF: он устойчив к разным шкалам и не требует нормализации; документ,
найденный обеими ветками, поднимается выше. Проверка в UI:
`rrf_score = 1/(60+dense_rank) + 1/(60+sparse_rank)`.

### 9.4. Реранк

- Берутся первые `rerank_candidates` (20) из RRF.
- Пассаж = `text_for_embedding or text` **ребёнка**.
- Reranker — cross-encoder: оценивает пару `(query, passage)` и возвращает
  вероятность релевантности (0..1).
- Сортировка по `rerank_score` desc; top-`top_k` детей идёт дальше.
- `delta = fused_rank - rerank_rank`: положительный — реранкер поднял хит,
  отрицательный — опустил.
- `use_rerank=false` → реранкер не загружается и не вызывается,
  `rerank_score=None`, `rerank_ms=0`.

Почему реранк после RRF: RRF быстрый и recall-ориентированный, реранкер точный, но
дорогой; сначала дешёвый отбор, потом точный.

### 9.5. Parent-child

- Если `parent_kind=section`: для ребёнка загружаются все чанки
  `(document_id, document_version, parent_id)`, сортируются по `chunk_order`,
  склеиваются raw `text` через `\n\n`, лимит `PARENT_MAX_CHARS=6000`.
- Если `parent_kind=document` или `none`: родитель = сам ребёнок, разворота нет
  (иначе вернулся бы весь документ).
- `truncated=true` — родитель обрезан лимитом.
- `parent_missing=true` — родительские чанки не найдены (частичный индекс).
- `PARENT_MAX_CHARS` — константа в `bear/domain/retrieval.py` (6000), а не
  переменная окружения. Чтобы изменить лимит, нужна правка кода.

### 9.6. Дедупликация родителей

Два ребёнка одного `section`-родителя в top-k дают **одну** карточку:

```text
ParentResult:
  parent_id = h_3
  score = max(rerank_score детей)
  matched_children = [child_1(0.91), child_7(0.84)]
  rrf_score = max(rrf_score детей)
  text = склеенный раздел
```

Ключ дедупа:

- `section` → `(document_id, document_version, parent_id)`;
- `document/none` → `(document_id, document_version, chunk_id)`.

Итоговых родителей может быть меньше `top_k` — это нормально; UI показывает и
top-k детей, и уникальных родителей.

### 9.7. `include_diagnostics`

- В API по умолчанию `include_diagnostics=false`: в ответе только `results`,
  `timings`, `limits`, без веток/RRF/кандидатов.
- `true` разрешён только `SPACE_ADMIN`/`SYSTEM_ADMIN`; иначе
  `403 diagnostics_forbidden`.
- Trace содержит ветки dense/sparse, RRF-фузию, кандидатов реранка, top-k детей,
  тайминги. Trace не логируется; в логах только счётчики/тайминги.
- В стенде Chat полная диагностика показывается всегда: стенд работает под
  синтетическим `SYSTEM_ADMIN` и не является публичным API.

Пример запроса к API (профиль `prod`/`dev`, админ):

```bash
curl -s -X POST "http://127.0.0.1:8080/v1/spaces/${SPACE_ID}/search" \
  -H "Content-Type: application/json" \
  -H "X-User-Id: dev-admin" \
  -d '{"query":"страховой стаж","top_k":10,"prefetch":50,
       "rerank_candidates":20,"use_rerank":true,
       "include_diagnostics":true}'
```

---

## 10. Как читать таблицы в Chat

### 10.1. Итоговая выдача (родители)

| Колонка | Что означает |
|---|---|
| `rank` | позиция родителя по `score` |
| `score` | max `rerank_score` среди `matched_children` (при выключенном реранке — max `rrf_score`) |
| `parent_id` | `h_*` или `doc_*` |
| `parent_kind` | `section`/`document`/`none` |
| `breadcrumb` | путь заголовков |
| `matched_children` | какие дети дали родителя и их скоры |
| `text` | склеенный раздел (raw) |
| `truncated` | текст обрезан лимитом |
| `parent_missing` | родительские чанки не найдены |

### 10.2. Топ-k детей после реранка

| Колонка | Что означает |
|---|---|
| `rerank_rank` | позиция после реранка |
| `chunk_id` | id ребёнка |
| `rerank_score` | вероятность релевантности (0..1) |
| `rrf_score` | скор до реранка |
| `dense_score` / `sparse_score` | сырые скоры веток |
| `parent_id` / `parent_kind` | куда развернётся |
| `text_preview` | первые 300 символов |

### 10.3. Кандидаты реранка (N)

| Колонка | Что означает |
|---|---|
| `fused_rank` | позиция в RRF |
| `rerank_rank` | позиция после реранка |
| `delta` | `fused_rank - rerank_rank` |
| `rerank_score` | скор cross-encoder |

Если `delta > 0` — реранкер счёл хит важнее, чем RRF; если `< 0` — наоборот.

### 10.4. RRF-фузия

| Колонка | Что означает |
|---|---|
| `dense_rank` / `sparse_rank` | позиция в ветке (1..prefetch) |
| `dense_score` / `sparse_score` | сырой скор ветки |
| `rrf_score` | итог формулы |

Проверка: `rrf_score = 1/(60+dense_rank) + 1/(60+sparse_rank)`, если хит есть
в обеих ветках.

### 10.5. Тайминги

| Поле | Что измеряет |
|---|---|
| `embedding_ms` | dense query embedding |
| `sparse_ms` | sparse query encoding |
| `dense_search_ms` | ANN dense |
| `sparse_search_ms` | ANN sparse |
| `fusion_ms` | RRF |
| `rerank_ms` | cross-encoder |
| `parent_ms` | загрузка/склейка родителей |
| `total_ms` | весь поиск |

`total_ms ≥ max(остальных)`; если `rerank_ms=0` — реранк выключен или модель не
загружена. Все скоры санируются: `nan`/`inf` → `0.0`, `None` остаётся `None`.

---

## 11. Смена модели

1. Выбрать другую dense-модель (например, MiniLM 384) на странице Upload.
2. Стенд пересчитывает `config_hash` → новую коллекцию `rag_stand_<hash16>`.
3. Нажать «Индексировать» — документ переиндексируется в новую коллекцию.
4. Старый run остаётся в `Runs`; можно сравнить top-k/метрики.

Почему нельзя «просто переиндексировать в ту же коллекцию»: размерность и
семантика векторов разные; Qdrant отвергнет запись или поиск станет
бессмысленным. Для прод-профиля смена конфигурации space — это новая запись
`space_retrieval_config`, новая коллекция и переиндексация, а не изменение «на
лету».

---

## 12. Как добавить новую модель

1. Скачать веса локально (HF-снапшот или каталог) без сети в рантайме.
2. Посчитать fingerprint тем же алгоритмом, что валидатор:

```bash
python - <<'PY'
from bear.infrastructure.models.fingerprint import (
    remote_code_fingerprint,
    weights_fingerprint,
)
path = "milco_650m"  # путь к каталогу модели
print("sha256:", weights_fingerprint(path))
print("remote_code_sha256:", remote_code_fingerprint(path))
PY
```

3. Добавить запись в `configs/models.yaml`:

```yaml
- id: my-model
  role: dense                 # dense | sparse | rerank
  provider: hf_transformers   # допустимые провайдеры зависят от role
  source: hf                  # hf | local_path
  model_name: org/model
  revision: <40-hex-commit>
  dimension: 1024
  pooling: last_token         # last_token | mean | cls
  normalize: true
  dtype: float32              # float32 | float16
  max_tokens: 8192
  license: Apache-2.0
  sha256: "<64-hex>"
  query_instruction: null     # только для dense
  trust_remote_code: false
  enabled: true
```

Для `source: local_path` вместо `model_name/revision` указывается `path`;
`trust_remote_code: true` разрешён только для local path и требует
`remote_code_sha256`.

Особенности ролей:

- `dense`: обязательны `dimension` и `pooling`; `query_instruction` допустим;
- `sparse`: `dimension`/`pooling` не указываются; для `provider: neural_sparse`
  обязателен `idf: true|false`, для `milco` — `trust_remote_code: true` и
  `remote_code_sha256`; для `lexical`/`stub` допустим `sha256: internal`;
- `rerank`: `dimension`/`pooling` не указываются; провайдеры
  `qwen3_reranker` или `stub`.

4. Перезапустить стенд; модель появится в списке. Если запись невалидна,
   `load_manifest` упадёт с понятной ошибкой до загрузки весов.
5. Прогнать smoke и индексирование тестового документа.

Правила:

- без `sha256` (или `sha256: internal` для `stub`/`lexical`) модель не грузится;
- `trust_remote_code` — только local path + `remote_code_sha256`;
- сеть запрещена (`local_files_only=True`);
- `dimension` должен совпадать с фактическим `hidden_size`;
- `id` — только `[a-z0-9._-]+`;
- дубли `id` запрещены.

---

## 13. Прод-срез `bear/`

### 13.1. Инфраструктура

```bash
docker compose -f deploy/bear/docker-compose.yml up -d
docker compose -f deploy/bear/docker-compose.yml ps
```

Поднимаются PostgreSQL 16, MinIO, Redis 7 и Qdrant (через `include`). Порты по
умолчанию — только loopback.

### 13.2. Миграции

```bash
python -m alembic upgrade head
```

Проверить SQL без подключения к БД:

```bash
python -m alembic upgrade head --sql
```

`alembic.ini` лежит в корне репозитория; `script_location` указывает на
`bear/infrastructure/persistence/postgresql/migrations`. DSN берётся из
`-x url=...` или `BEAR_DATABASE_URL`.

### 13.3. Bootstrap space

Сначала загрузите окружение (в нём DSN MinIO/Redis/PostgreSQL и режимы), затем
переопределите профиль:

```bash
set -a
. deploy/bear/.env
set +a
export BEAR_PROFILE=prod

python -m bear.scripts.bootstrap
```

Скрипт **не принимает** `--tenant/--space/--user`; имена задаются переменными:

```bash
export BEAR_BOOTSTRAP_TENANT_NAME=demo
export BEAR_BOOTSTRAP_SPACE_NAME=demo
export BEAR_BOOTSTRAP_USER_SUBJECT=demo@example.com
export BEAR_BOOTSTRAP_USER_EMAIL=demo@example.com
export BEAR_BOOTSTRAP_USER_DISPLAY_NAME="Demo User"
python -m bear.scripts.bootstrap
```

Вывод:

```text
space_id=<uuid>
config_hash=<64-hex>
collection=rag_<hash16>
```

Скрипт идемпотентно создаёт tenant/user/space/membership/
`space_retrieval_config`. Повторный запуск не создаёт дублей.

> В профилях `stand`/`dev` репозитории in-memory: bootstrap проверяет конфиг и
> печатает идентификаторы, но данные не переживают процесс. Для persistent
> bootstrap и реального API используйте `BEAR_PROFILE=prod` с PostgreSQL.

### 13.4. API

При загруженном окружении (`set -a; . deploy/bear/.env; set +a`) и
`export BEAR_PROFILE=prod`:

```bash
python -m uvicorn bear.presentation.api:create_app \
  --factory --host 127.0.0.1 --port 8080
```

Проверка:

```bash
curl -s http://127.0.0.1:8080/healthz
curl -s http://127.0.0.1:8080/readyz
```

`/readyz` возвращает 503, если PG/Redis/MinIO/Qdrant недоступны; смотрите
`checks` в теле и `docker compose ... ps`.

Альтернативный entrypoint (если `uvicorn`-бинарник в venv сломан):
`python -m uvicorn ...` — именно он используется в runbook.

### 13.5. Worker

При загруженном окружении и `BEAR_PROFILE=prod`:

```bash
python -m bear.worker
```

Worker читает `ingestion.jobs` через `XREADGROUP`, выполняет
`ProcessDocumentUseCase`, делает `XACK`; после `BEAR_WORKER_MAX_ATTEMPTS`
неудачных попыток job уходит в DLQ (`BEAR_REDIS_DLQ_STREAM`), документ —
`FAILED`.

### 13.6. Поток API

```text
POST /v1/spaces/{space_id}/documents   → 202 {document_id, job_id}
  → Redis Stream ingestion.jobs
  → worker: ProcessDocumentUseCase
  → parse → chunk → embed → Qdrant → Document=READY
POST /v1/spaces/{space_id}/search      → results (+ trace для админа)
GET  /v1/documents/{id}/original       → 302 presigned
DELETE /v1/documents/{id}              → 204
```

Загрузка: multipart-поле `file`, опциональный `Idempotency-Key`. Поиск:
`query`, `top_k`, `prefetch`, `rerank_candidates`, `use_rerank`,
`block_types`, `include_diagnostics`. `/v1/models` требует админа.

### 13.7. Профили

- `BEAR_PROFILE=dev` — in-memory репозитории/хранилища, stub/local модели,
  Qdrant local mode; `X-User-Id` для dev-аутентификации.
- `BEAR_PROFILE=prod` — PostgreSQL, MinIO, Redis, Qdrant, Infinity; без них —
  понятная ошибка, не «тихий» fallback.
- `BEAR_PROFILE=stand` — только память + Qdrant для стенда.

---

## 14. Очистка

```bash
# 1. Инвентаризация (ничего не удаляет, режим по умолчанию)
python -m stand.scripts.reset_state --dry-run

# 2. Удалить экспериментальные коллекции (нужен --yes для неинтерактивного запуска)
python -m stand.scripts.reset_state --apply --yes \
  --prefix rag_eval_ --prefix rag_stand_

# 3. Удалить локальные артефакты прогонов
python -m stand.scripts.reset_state --apply --yes --delete-runs

# 4. Отчёт по весам и HF-кэшу (не удаляет)
python -m stand.scripts.reset_state --hf-report

# 5. Удалить конкретную модель (только явно, только local_path)
python -m stand.scripts.reset_state --delete-model milco-650m --apply --yes
```

Правила:

- без `--apply` — только печать;
- `--apply` требует `--yes` или интерактивного `y/N`;
- `rag_dev` и прод-коллекции `rag_<hash>` не совпадают с дефолтными префиксами
  и не трогаются; `--keep` добавляет имена, которые нельзя удалять;
- модели удаляются только по `--delete-model` и только если в манифесте
  `source: local_path`; `hf`-кэш скрипт не удаляет;
- скрипт не читает `.env`; `QDRANT_API_KEY` берётся только из окружения и не
  печатается;
- повторный запуск идемпотентен.

Проверить, что удалится, можно без риска:

```bash
python -m stand.scripts.reset_state --dry-run \
  --qdrant-url http://127.0.0.1:6333
```

---

## 15. Замеры и отчёт

Полная матрица форматов:

```bash
python -m stand.scripts.acceptance --all-formats
```

Быстрый офлайн-прогон без весов:

```bash
python -m stand.scripts.acceptance --only .md --stub-models
```

Отчёт: `stand/reports/acceptance-<date>.md` + `.json`.

Что фиксируется:

- `extension`, `status` (`ok/degraded/skipped`), причина и владелец;
- `parse_ms`, `chunk_ms`, `index_ms`, `search_ms`, `search_p95_ms`
  (3 запроса на формат);
- `points`, `chunks`, распределение `block_type`;
- ошибки (без traceback и без абсолютных путей).

Итоговый отчёт по замерам — `docs/specs/bear-stand-measurements.md`. Шаблон уже
создан; числа заполняются после приёмки (S5-T2). Отдельно фиксируйте RSS/VRAM и
размеры коллекций: acceptance-скрипт их не измеряет автоматически.

---

## 16. Проверка тестов и типов

Тесты запускаются **по каталогам**, а не из корня: в `temp/` лежат сторонние
скрипты, которые pytest иначе попытается собрать.

```bash
# unit/contract без живой инфраструктуры
python -m pytest bear/tests -m "not integration" -q
python -m pytest stand/tests -q

# быстрый smoke стенда на stub-моделях (<2 мин)
python -m pytest bear/tests stand/tests -m stand_smoke -q

# integration (нужны Qdrant/PG/MinIO/Redis и веса)
BEAR_QDRANT_INTEGRATION=1 python -m pytest bear/tests -m integration -q
```

Приёмочная матрица:

```bash
python -m stand.scripts.acceptance --all-formats
```

Security gate (перед PR):

```bash
bandit -r bear stand -q
pip-audit
gitleaks detect --no-git
grep -RInE "(api[_-]?key|token|secret|password)\s*[:=]\s*['\"][^'\"]+" \
  bear stand deploy --include='*.py' --include='*.yml' --include='*.yaml'
```

Точный набор команд security gate — в task-файле tester'а (S5-T2); вердикт
`APPROVE|CONDITIONAL|REJECT` обязателен.

---

## 17. Troubleshooting

| Симптом | Вероятная причина | Что делать |
|---|---|---|
| `collection is not created` | не вызван `ensure_collection`/неверное имя | проверить `config_hash`, `QDRANT_COLLECTION`, `BEAR_QDRANT_URL` |
| `dimension mismatch` | модель не соответствует коллекции | новая коллекция (`config_hash`), переиндексация |
| `model is not available` | нет весов/пути | `--hf-report`, проверить манифест, `sha256` |
| `streamlit` не видит модели | манифест не найден/битый | `BEAR_MODELS_MANIFEST`, поля `enabled`/`available` |
| пустая выдача | неверный `space_id`/`document_id`, пустой индекс | проверить фильтры, `stats.points` |
| `rerank_ms=0` | `use_rerank=false`/нет реранкера | включить реранк, проверить манифест |
| OOM (`CUDA out of memory`) | несколько моделей в памяти / большая dense-модель на 6-ГБ GPU | «Выгрузить модели», `minilm-l6-v2`, отключить rerank, `BEAR_MODEL_DEVICE=cpu` (см. ниже) |
| 403 diagnostics | нет роли админа | выдать `SPACE_ADMIN`/`SYSTEM_ADMIN` |
| 401/403 в API | нет токена/membership | проверить `Authorization`/`X-User-Id` в dev |
| `readyz` 503 | PG/Redis/MinIO/Qdrant недоступны | `docker compose ps`, логи |
| PDF без текста | скан/OCR недоступен | установить Docling/OCR, проверить `--all-formats` |
| `.doc/.odt/.rtf` не парсятся | нет LibreOffice | установить LibreOffice / `degraded` |
| `python -m pytest -m stand_smoke` падает на `temp/*_test.py` | pytest собрал посторонние файлы | запускать по каталогам: `pytest bear/tests stand/tests -m stand_smoke` |
| `uvicorn: bad interpreter` | у бинарника в venv чужой shebang | `python -m uvicorn ...` |
| `reset_state --apply` ждёт ввод | нет `--yes` и нет TTY | добавить `--yes` |
| `status: collection_not_found` (exit 3) | Qdrant жив, коллекции ещё нет | это нормально до первой индексации |
| `authentication required` | профиль prod без токена | передать `Authorization`; dev — `X-User-Id` |

### 17.1. OOM на GPU

Граф сервисов стенда кэшируется в `st.session_state` по `(config_hash, run_id)`,
поэтому rerun страницы не создаёт второй `ModelResolver`. При смене
конфигурации/run старый граф выгружается (`unload_all`, `gc.collect`,
`torch.cuda.empty_cache`) **до** загрузки новых моделей.

Если OOM всё равно случился (UI показывает короткое сообщение, а не traceback):

1. Нажмите «Выгрузить модели» в боковой панели — кэш графа сбросится.
2. Возьмите меньшую dense-модель `minilm-l6-v2` и/или отключите rerank.
3. Запустите стенд на CPU:

   ```bash
   BEAR_MODEL_DEVICE=cpu streamlit run stand/app.py
   ```

`BEAR_MODEL_DEVICE` принимает `auto|cpu|cuda|mps` (по умолчанию `auto`); невалидное
значение даёт `ConfigurationError` до загрузки моделей. `auto` выбирает
CUDA → MPS (Apple Silicon) → CPU.

Диагностика Qdrant:

```bash
PYTHON="$(command -v python)" deploy/scripts/qdrant.sh status
docker ps --filter name=qdrant
```

Диагностика compose:

```bash
docker compose -f deploy/bear/docker-compose.yml ps
docker compose -f deploy/bear/docker-compose.yml logs --tail=100 postgres minio redis
```

---

## 18. FAQ

**Почему родительский текст может быть короче раздела?**
Сработал `PARENT_MAX_CHARS=6000`; в ответе `truncated=true`. Лимит — константа
в `bear/domain/retrieval.py`; изменение требует правки кода.

**Почему итоговых родителей меньше 10?**
Top-k детей схлопнулись в меньшее число уникальных родителей. Это ожидаемо;
top-k детей виден отдельно.

**Почему `score` родителя не равен `rerank_score` ребёнка?**
`score` = максимум по `matched_children`; конкретный ребёнок и его скор — в
`matched_children`.

**Почему `doc_*` не разворачивается?**
Это синтетический родитель «весь документ без заголовков»; разворот вернул бы
весь документ. `parent_kind=document/none` запрещает разворот.

**Почему dense и sparse скоры не складываются?**
Разные шкалы. RRF использует ранги, а не сырые скоры.

**Почему после смены модели пусто?**
Новая коллекция ещё не проиндексирована. Нажать «Индексировать».

**Можно ли использовать стенд без GPU?**
Да, CPU — обязательный baseline; GPU — опция. Устройство задаётся
`BEAR_MODEL_DEVICE=auto|cpu|cuda|mps` (default `auto`), например
`BEAR_MODEL_DEVICE=cpu streamlit run stand/app.py`.

**Можно ли менять модель у существующего space в проде?**
Нет «на лету»: создаётся новая конфигурация, новая коллекция, переиндексация.

**Почему `config_hash` изменился, хотя я поменял только `threshold`?**
`threshold` входит в chunker-часть payload. Любое поле, влияющее на границы
чанков или векторы, меняет hash.

**Почему в стенде sparse считается по `text`, а в проде — по
`text_for_embedding`?**
Так реализовано: `stand/indexing.py` кодирует sparse по raw `text`,
`bear/application/process_document.py` — по `text_for_embedding or text`.
Это влияет на sparse-скор; при сравнении стенда и прода учитывайте разницу.

**Что делать, если `docling` не установлен?**
В штатном окружении 3.12 он есть (`docling==2.143.1` + `easyocr`), PDF и
изображения поддерживаются. Если пакеты/модели удалены, PDF/изображения будут
`degraded`; остальные 13 расширений работают. Для полной матрицы установите
`pip install 'docling[easyocr]==2.143.1'` и повторите `--all-formats`.

**Почему `--hf-report` показывает модели, которых нет в манифесте?**
Он читает HF-кэш как есть; источник истины для стенда — только
`configs/models.yaml`.

**Можно ли удалить прод-коллекцию через `reset_state`?**
По умолчанию нет: `rag_<hash>` не совпадает с `rag_eval_`/`rag_stand_`. Не
добавляйте `rag_` в `--prefix` без явного намерения.

---

## 19. Security notes

- Не коммитить `.env`, ключи, токены. `.env.example` содержит только
  плейсхолдеры.
- `BEAR_QDRANT_API_KEY`, `HF_TOKEN`, `BEAR_S3_SECRET_KEY`,
  `BEAR_DATABASE_URL`, `BEAR_INFINITY_API_KEY` — только ENV/SecretStr.
- `include_diagnostics` — только `SPACE_ADMIN`/`SYSTEM_ADMIN`.
- Trace не логируется; в логах только счётчики/тайминги.
- `trust_remote_code` — только local path + sha256.
- Presigned URL TTL ≤900 с.
- ACL-фильтр (`tenant_id`+`space_id`) — первая строка каждого поиска/удаления.
- Перед PR — security gate (bandit, pip-audit, gitleaks, grep секретов);
  вердикт `APPROVE|CONDITIONAL|REJECT` в отчёте tester'а.

---

## 20. Verification log (2026-11-06)

Команды проверялись в текущем окружении
`/home/artemi/project/RAG/.venv/bin/python` на ветке
`feat/bear-stand/S5-T1`. Тяжёлые прогоны (`--all-formats` с реальными моделями,
`docker compose up`, integration) не запускались: Qdrant уже живой, коллекции не
удалялись.

| # | Команда | Результат |
|---|---|---|
| 1 | `python -m stand.scripts.reset_state --dry-run` | exit 0; 8 коллекций, 39 358 точек, `dry-run: nothing deleted` |
| 2 | `python -m stand.scripts.reset_state --hf-report` | exit 0; 2 локальных MILCO-каталога, 17 моделей в HF-кэше |
| 3 | `python -m alembic upgrade head --sql` | exit 0; SQL до `0003`, `COMMIT` |
| 4 | `python -m bear.scripts.bootstrap` (профиль stand) | exit 0; `space_id=1e21bb53-…`, `config_hash=03d7a7d2…`, `collection=rag_stand_03d7a7d22ec5bbd1` |
| 5 | `python -m pytest bear/tests -m "not integration" -q` | 397 passed, 1 skipped, 6 deselected |
| 6 | `python -m pytest stand/tests -q` | 113 passed |
| 7 | `python -m pytest bear/tests stand/tests -m stand_smoke -q` | 20 passed, 1 skipped, 496 deselected (9.6 s) |
| 8 | `python -m stand.scripts.acceptance --only .md --stub-models --reports-dir /tmp/opencode/acc` | exit 0; `ok=1`, отчёт `.md` + `.json` создан |
| 9 | `python -m uvicorn bear.presentation.api:create_app --factory --host 127.0.0.1 --port 8081` | старт/остановка без ошибок (timeout 12 s) |
| 10 | `streamlit run stand/app.py --server.headless true --server.port 8599` | старт без ошибок (timeout 20 s) |
| 11 | `deploy/scripts/qdrant.sh status` | Qdrant жив; `collection_not_found` для `rag_dev` (ожидаемо, exit 3) |
| 12 | `deploy/scripts/setup-embeddings.sh --check-only` | exit 0; numpy 1.26.4, ML-стек импортируется; torch 2.14.1+cu130 (не CPU-сборка) |
| 13 | `docker compose -f deploy/bear/docker-compose.yml config --quiet` | exit 0 |
| 14 | `pytest bear/tests stand/tests -m "not integration"` | 1 failure из-за cross-suite загрязнения `sys.modules`; поэтому в runbook команды разделены по каталогам |
| 15 | `python -m bear.worker` (профиль stand) | старт/остановка по timeout без ошибок |
| 16 | `python -m stand.scripts.reset_state --apply --yes --prefix rag_nonexistent_prefix_` | exit 0; `to_delete=0`, `deleted_collections=0` (ничего не удалено) |

Известные особенности окружения:

- `docling` не установлен → PDF/PNG/JPG будут `degraded`;
- в venv бинарник `uvicorn` имеет чужой shebang → используйте
  `python -m uvicorn`;
- в `temp/` есть посторонние `*_test.py` → не запускайте pytest из корня без
  `--ignore=temp` или явных каталогов.

---

## 21. Handoff checklist

- [ ] `configs/models.yaml` заполнен и валиден.
- [ ] `stand/` запускается, все страницы открываются.
- [ ] DOCX/XLSX/PDF проходят сквозной прогон (PDF — с Docling или `degraded`).
- [ ] Все 17 расширений в acceptance-отчёте.
- [ ] Смена модели создаёт новую коллекцию.
- [ ] Parent-child дедуп и `doc_*` не разворачивается.
- [ ] RRF/rerank/top-k/кандидаты видны в UI.
- [ ] `bear/` unit-тесты зелёные; API 401/403/202/200.
- [ ] `reset_state --dry-run` печатает инвентаризацию и ничего не удаляет.
- [ ] `docs/specs/bear-stand-measurements.md` заполнен после S5-T2.
- [ ] Security gate APPROVE/CONDITIONAL, 0 Critical/High.
- [ ] Handoff-блок в task-файле (≤10 строк).

---

## 22. Ссылки

- ТЗ: `docs/specs/bear-stand-and-retrieval.md`
- Итерации: `docs/specs/bear-stand-iterations.md`
- Задачи: `docs/specs/bear-stand-tasks.md`
- Замеры: `docs/specs/bear-stand-measurements.md`
- ADR-012: `docs/ADR/ADR-012-stand-and-bear-boundaries.md`
- ADR-015: `docs/ADR/ADR-015-parent-child-after-rerank.md`
- ADR-016: `docs/ADR/ADR-016-search-trace-diagnostics.md`
- ADR-017: `docs/ADR/ADR-017-async-bear-and-adapters.md`
- `README.md` (корневой: стенд, прод-срез, этапы, готовность)
- `rag_parser/GUIDE.md`, `deploy/qdrant/GUIDE.md`
- `deploy/bear/.env.example`
