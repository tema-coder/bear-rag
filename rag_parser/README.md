# Парсер документов с чанкингом (dedoc-only)

Бэкенд-сервис на Python: парсинг 14 форматов в Markdown через **единственный
парсер `DedocParser` (dedoc)** со структурным деревом документа,
breadcrumb-обогащением чанков, Child-Parent развёрткой выдачи и эвристикой
визуальных заголовков, плюс Streamlit UI.

Дополнительно — **векторный контур**: эмбеддинги чанков (Qwen3-Embedding +
sparse), хранение в Qdrant (или in-memory) и гибридный поиск с реранком
(RRF + Qwen3-Reranker). См. раздел «Векторный контур».

Архитектура: модульный монолит, Clean Architecture
(`core` → `application` → `infrastructure`/`api`). Только CPU. Парсинг —
синхронный; векторный контур по умолчанию работает на in-memory хранилище
(`VECTOR_STORE=memory`) и переключается на Qdrant явно. Аутентификации нет
(MVP, non-goal).

## Возможности

- **14 форматов** через dedoc: `.docx`, `.doc`, `.odt`, `.rtf`, `.xlsx`,
  `.xls`, `.csv`, `.tsv`, `.pdf` (маршрутизирующий пайплайн: текст/скан/
  страницы с таблицами — см. «PDF-пайплайн»), `.html`, `.htm`,
  `.txt`, `.xml`, `.md`. Неподдерживаемые (`.pptx`, `.epub`) → `422`.
  `.doc` / `.odt` / `.rtf` требуют системный LibreOffice.
- Структурное дерево `DocumentNode` в ответе API (урезанное превью для
  отображения) и во вкладке UI.
- Breadcrumb-обогащение: `text_for_embedding = "[Раздел 2 > 2.3 ...] текст"`;
  максимум **2 последних** уровня заголовков.
- Child-Parent выдача: `parent_id` + `chunk_order` у каждого чанка и эндпоинт
  `GET /api/parse/{id}/parents?index=N`, разворачивающий найденную строку в
  весь её раздел.
- Таблицы: строго **1 строка данных** на чанк + заголовок, двойное
  представление (Markdown для LLM, естественный язык для эмбеддинга).
- Header promotion для документов без стилей Word — детерминированные
  правила (жирные/нумерованные заголовки), без порогов и слайдера.
- Forward-fill объединённых ячеек xlsx/xls.
- Гибридный чанкинг на `chonkie`: текст — `token` / `sentence` /
  `semantic` / `recursive`.
- Пакетная обработка папки `input/` (см. «Пакетная обработка»).
- **Векторный контур**: эмбеддинги чанков (Qwen3-Embedding + sparse
  neural-sparse), хранение в Qdrant или in-memory, гибридный поиск
  dense+sparse с клиентским RRF и опциональным реранком (Qwen3-Reranker).
- Индексация и поиск: 5 REST-эндпоинтов (`/api/index`, `/api/search`,
  `/api/models`), CLI `scripts.index_document`, вкладка «Индекс / Поиск» в UI.
- REST API (FastAPI) и Streamlit UI.

## Быстрый старт

**Офлайн (без весов и Qdrant, ~2 минуты после установки зависимостей):**

```bash
pip install -r requirements.txt

# индексация + поиск на детерминированных заглушках
EMBEDDING_PROVIDER=stub SPARSE_PROVIDER=stub RERANKER_PROVIDER=stub \
VECTOR_STORE=memory python -m rag_parser.scripts.index_document \
    rag_parser/test_data/complex_structured.docx --search "таблица"

# API и UI
uvicorn rag_parser.main:app --port 8000
streamlit run rag_parser/frontend/app.py --server.address 127.0.0.1
```

**Полный контур (реальные модели + Qdrant):**

```bash
PYTHON=.venv/bin/python deploy/scripts/setup-embeddings.sh install
deploy/scripts/qdrant.sh up
VECTOR_STORE=qdrant QDRANT_SPARSE_IDF=true \
python -m rag_parser.scripts.index_document input/gost_report.docx \
    --search "пожарная безопасность"
```

Подробности — «Векторный контур», «Конфигурация», `deploy/qdrant/README.md`.

## Требования

- Python **3.12** (единственное поддерживаемое окружение — venv проекта,
  например `/home/artemi/project/RAG/.venv`, Python 3.12.14). В нём же стоят
  Docling и EasyOCR, отдельного окружения для PDF больше нет.
- Системная библиотека `libmagic` (для `python-magic`, проверка типа файла).
- **LibreOffice** — обязателен для `.doc`, `.odt`, `.rtf`
  (`sudo apt-get install libreoffice-writer libreoffice-calc`).
- Java/tesseract **не нужны** как обязательные: PDF обрабатывается
  собственным пайплайном (PyMuPDF + EasyOCR + TableFormer, модели CPU);
  dedoc PDF-ридеры исключены из конфига менеджера (см. «PDF-пайплайн»).

## Установка

Все команды выполняются **из корня репозитория** (там, где лежит папка
`rag_parser/`).

Порядок шагов обязателен — иначе резолвер pip не соберёт окружение
(причина — жёсткие пины dedoc 2.8, см. «Известные ограничения и обходные пути»):

```bash
# 1. Создание окружения (Python 3.12; оно же окружение стенда/`bear`)
python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
pip install --no-deps dedoc==2.8
pip install dedoc-utils==0.3.11
# Docling + EasyOCR + img2pdf живут в том же окружении:
# версии фиксированы в requirements.txt/constraints.txt (docling==2.143.1).
pip install 'docling[easyocr]==2.143.1'
# 2. Установка torch CPU отдельно (чтобы не тянуть CUDA ~1.2 ГБ)



# 4. Установка остального стека (включая docling==2.143.1, easyocr, img2pdf)
pip install -r requirements.txt -c constraints.txt

# 5. Системная зависимость для .doc/.odt/.rtf
sudo apt-get install libreoffice-writer libreoffice-calc

# 6. ML-стек векторного контура: CPU-torch, numpy 1.26.4, chonkie,
#    qdrant-client, tokie + прогрев токенайзера (идемпотентно)
PYTHON=.venv/bin/python deploy/scripts/setup-embeddings.sh install
```

Ключевое: **шаг 2 идёт первым** (иначе подтянутся CUDA-пакеты), а
**шаг 3 обязателен** — без `--no-deps` резолвер падает с
`ResolutionImpossible`. Подробности в разделе «Известные ограничения и
обходные пути».

Проверка:

```bash
python -c "from dedoc import DedocManager; print('dedoc OK')"
python -c "import chonkie, mistune; print(chonkie.__version__)"
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
# ожидаемое: 2.14.1+cpu False
```

Зачем так сложно:

- **Шаг 2 обязателен первым.** С дефолтного индекса pip тянет CUDA-сборку
  torch с `nvidia-*` (~1.2 ГБ), что нарушает ограничение «только CPU».
  Предустановленный `+cpu` резолвер считается выполненным требованием и не
  переустанавливается.
- **Шаг 3 — `dedoc --no-deps`.** dedoc 2.8 — пакет 2023 года с жёсткими
  пинами (`starlette<=0.27.0`, `scipy<=1.11.2`, `python-docx==0.8.11`,
  `scikit-image<=0.21.0`), несовместимыми с современным стеком: пересечение
  требований пусто, и обычный резолвер завершается `ResolutionImpossible`.
  Мы импортируем только `DedocManager`; модули, которые эти пины защищают
  (`dedoc.api`, OCR-ридеры), сервис не загружает.

`requirements.txt` содержит **жёсткие пины** версий рабочего окружения —
в отдельном `constraints.txt` больше нет. Транзитивные зависимости
не фиксируются: они приходят вместе с `pip install -r requirements.txt`.

⚠️ **Единственное исключение — `numpy`.** Он намеренно не зафиксирован:
`chonkie 1.7.0` объявляет `numpy>=2.0.0`, но рабочая и покрытая тестами
связка — `chonkie 1.7.0 + numpy 1.26.4` (её требует `semantic-chunkers`).
Это противоречие метаданных, а не реальная зависимость; зафиксировать
numpy нельзя, pip откажется разрешать набор. Практическое следствие:
**чистая установка получит `numpy 2.x`, а эта комбинация не проверялась.**
Рабочее окружение — `numpy 1.26.4`.

## Запуск API

Из корня проекта:

```bash
uvicorn rag_parser.main:app --reload --port 8000
```

Swagger UI: <http://localhost:8000/docs>.

## Запуск UI

```bash
# из корня репозитория
streamlit run rag_parser/frontend/app.py
```

UI работает без запущенного API: парсер и чанкеры вызываются напрямую.
Слайдер «Порог распознавания заголовков» (0.0–8.0, default 4.0) + кнопка
«Перепарсить» — повторный разбор с новым порогом без перезагрузки файла.

## Векторный контур: эмбеддинги + Qdrant + гибридный поиск

Кроме парсинга сервис индексирует чанки в векторное хранилище и ищет по ним
гибридно: dense (Qwen3-Embedding) + sparse (neural-sparse, Apache-2.0) →
клиентский RRF → опциональный реранк (Qwen3-Reranker).

### Два режима работы

| Режим | ENV | Что нужно | Назначение |
|---|---|---|---|
| **Офлайн** (по умолчанию) | `VECTOR_STORE=memory` | ничего | разработка, тесты, UI без Qdrant |
| **Полный** | `VECTOR_STORE=qdrant` | Qdrant + веса | реальный гибридный поиск |

Для офлайна все провайдеры можно перевести на детерминированные заглушки:

```bash
EMBEDDING_PROVIDER=stub SPARSE_PROVIDER=stub RERANKER_PROVIDER=stub \
VECTOR_STORE=memory python -m rag_parser.scripts.index_document report.docx --search "тест"
```

### Веса моделей (≈2.5 ГБ, один раз)

```bash
# CPU-torch + ML-стек + явный numpy 1.26.4 + прогрев токенайзера
PYTHON=.venv/bin/python deploy/scripts/setup-embeddings.sh install

# Проверка без сети (версии, numpy, вендоренный cl100k_base)
PYTHON=.venv/bin/python deploy/scripts/setup-embeddings.sh --check-only
```

Веса скачиваются лениво при первом обращении к модели (HF-кэш
`~/.cache/huggingface/hub`). Для закрытых репозиториев задайте `HF_TOKEN` в
`.env`. Токенайзер `cl100k_base` вендорен в репозиторий
(`chunkers/data/tiktoken/`), поэтому **семантический чанкинг и lexical-sparse
работают офлайн**; скачивание tiktoken разрешается только явным
`TIKTOKEN_ALLOW_DOWNLOAD=1`.

Если HF CDN недоступен (в части сетей блокируется Xet-CDN
`us.aws.cdn.hf.co`, ошибка `_ssl.c:993: handshake timed out`):

- сначала попробуйте `HF_HUB_DISABLE_XET=1` (классический HTTP вместо Xet);
- при устойчивой блокировке — прокси/VPN либо предварительно заполненный
  HF-кэш (`~/.cache/huggingface/hub`) с **обязательной** сверкой каждого файла
  с официальным API (`https://huggingface.co/api/models/<repo>/tree/main`:
  `lfs.oid` — sha256, `oid` — git-blob sha1);
- для полностью изолированного контура: `HF_HUB_OFFLINE=1` (все модели
  должны уже быть в кэше).

### Qdrant

```bash
deploy/scripts/qdrant.sh up       # docker compose up + ожидание /healthz
deploy/scripts/qdrant.sh status   # health-check без docker
deploy/scripts/qdrant.sh down     # volume qdrant_storage сохраняется
```

Стенд публикуется только на `127.0.0.1` (порты 6333/6334). Детали — в
`deploy/qdrant/README.md`. Коллекция создаётся клиентом при первом
`get_services()` (named-векторы `dense`/`sparse`, payload-индексы, при
`QDRANT_SPARSE_IDF=true` — `modifier=idf`).

Для работы через контейнер явно включите бэкенд (в `rag_parser/.env.example`
уже выставлено `VECTOR_STORE=qdrant`, т.к. пример рассчитан на полный стенд):

```bash
VECTOR_STORE=qdrant QDRANT_SPARSE_IDF=true python -m rag_parser.scripts.index_document ...
```

### CLI

```bash
# Индексация + опциональный поиск; stdout — один JSON (parse/index/search)
python -m rag_parser.scripts.index_document input/gost_report.docx \
    --session-id demo --search "пожарная безопасность" --top-k 5

# Без реранка и с явным document_id
python -m rag_parser.scripts.index_document report.docx \
    --document-id 3f1c… --no-rerank
```

Коды выхода: `0` успех, `2` аргументы/файл, `3` веса недоступны, `4` Qdrant
недоступен, `5` нет чанков. Traceback печатается только с `--debug`.
Повторный запуск идемпотентен: `document_id` по умолчанию — `uuid5` от пути.

### HTTP API

| Метод | Путь | Назначение |
|---|---|---|
| `POST` | `/api/index/{document_id}` | индексировать ранее разобранный документ |
| `POST` | `/api/search` | гибридный поиск (dense+sparse+RRF+rerank) |
| `GET` | `/api/models` | `ModelInfo` трёх моделей + состояние Qdrant + `points` |
| `DELETE` | `/api/index/{document_id}` | удалить документ из индекса (404, если нет) |
| `DELETE` | `/api/index` | очистить индекс сессии |

```bash
# 1) разобрать документ (он попадёт в document_store)
DOC_ID=$(curl -s -X POST http://localhost:8000/api/parse \
    -F "file=@input/gost_report.docx" -F "chunking_type=recursive" \
    | python -c "import json,sys; print(json.load(sys.stdin)['document_id'])")

# 2) проиндексировать
curl -X POST "http://localhost:8000/api/index/$DOC_ID" \
    -H 'Content-Type: application/json' \
    -d '{"session_id": "demo", "document_version": 1}'

# 3) найти
curl -X POST http://localhost:8000/api/search \
    -H 'Content-Type: application/json' \
    -d '{"query": "пожарная безопасность", "session_id": "demo", "top_k": 5, "rerank": true}'

# 4) модели и статистика
curl "http://localhost:8000/api/models?session_id=demo"
```

Ошибки — всегда `{"detail": "...", "error": "<код>"}` без traceback:

| HTTP | `error` | Причина |
|---|---|---|
| 400 | `no_chunks`, `invalid_query`, `invalid_params`, `invalid_document_id` | нет чанков / пустой запрос / неверный ввод |
| 404 | `not_found` | документ не разобран или нет в индексе |
| 413 | `too_many_chunks`, `payload_too_large` | превышен лимит чанков/тела |
| 503 | `qdrant_unavailable`, `model_unavailable` | внешний компонент недоступен |
| 500 | `internal_error`, `configuration_error` | непредвиденная/конфигурационная ошибка |

### Streamlit

```bash
# только loopback: у MVP нет аутентификации
streamlit run rag_parser/frontend/app.py --server.address 127.0.0.1
```

Вкладка **«Индекс / Поиск»** работает без API: модели, индексация выбранного
документа, поиск с таймингами, очистка индекса. При остановленном Qdrant
блок моделей показывает `connected=false`, а операции возвращают
человекочитаемую ошибку.

### Безопасность (MVP)

- Аутентификации **нет** (non-goal ТЗ): `session_id` — клиентский параметр,
  изоляция сессий не является контролем доступа. Держите API на loopback и
  не выставляйте наружу.
- `QDRANT_API_KEY`/`HF_TOKEN` — только через `.env` (не логируются).
- Логи структурированы (`index_*`, `search_*`, `model_loaded`,
  `qdrant_unavailable`) и не содержат текста документов, запросов и секретов.

### Латентность и память (CPU, live-прогон)

Замеры на CPU (без GPU), Qdrant `v1.20.0` локально, документ
`input/gost_report.docx` (**227 чанков**, dense 1024 + sparse):

| Этап | Время | Комментарий |
| --- | --- | --- |
| parse + chunk (227) | 4.4 с | dedoc + recursive |
| загрузка трёх моделей (первый раз) | ≈14 с | dense 1.2 ГБ, sparse 0.7 ГБ, rerank 1.2 ГБ |
| индекс 227 чанков | 157 с | 8 dense-батчей, 29 sparse-батчей (≈0.7 с/чанк) |
| поиск без реранка | 214 мс | embedding 198 мс + sparse 89 мс + Qdrant 20 мс |
| поиск с реранком, 50 кандидатов | 45–50 с | реранк ≈44–49 с (CPU) |
| поиск с реранком, 10 кандидатов | 7–9 с | рекомендуемый режим для UI/интерактива |
| CLI: index + search (no-rerank) | 2 мин 35 с | код 0, RSS пик **5.7 ГБ** |
| RSS пик в процессе с тремя моделями | **7.1 ГБ** | модели + активации; держите ≥8 ГБ RAM |

Практические выводы:

- для интерактивного поиска ставьте `RERANK_CANDIDATES=10` (или `rerank=false`):
  50 кандидатов на CPU дают ~50 с на запрос;
- индекс 10 000 чанков на CPU займёт ≈2 часа — для больших корпусов нужен GPU
  либо предварительная пакетная индексация;
- RSS ~7 ГБ при трёх загруженных моделях: на слабых хостах используйте
  `SPARSE_PROVIDER=lexical` / `RERANKER_PROVIDER=stub` для экономии памяти;
- **NFR по латентности реранка на CPU не достигается**: цель ≤2.5 с при 50
  кандидатах, факт 45–50 с. Варианты: GPU, `RERANK_CANDIDATES=10` (~8–10 с)
  или `rerank=false` (0.2–0.3 с). Это известное ограничение MVP (D-01),
  вынесено в условия до прода.

## Конфигурация

Переменные окружения (файл `.env` создаётся из `.env.example`):

| Переменная              | По умолчанию                    | Описание                                                                                   |
| ----------------------- | ------------------------------- | ------------------------------------------------------------------------------------------ |
| `MAX_FILE_SIZE_MB`      | 50                              | Максимальный размер загружаемого файла, МБ                                                 |
| `DEFAULT_CHUNK_SIZE`    | 200                             | Размер чанка по умолчанию, токенов                                                         |
| `DEFAULT_OVERLAP`       | 50                              | Перекрытие чанков по умолчанию, токенов                                                    |
| `SEMANTIC_THRESHOLD`    | 0.5                             | Порог semantic-чанкинга                                                                    |
| `PDF_VIA_DOCX`          | false                           | Конвертировать PDF в DOCX (pdf2docx) перед разбором. **Ограничение**, см. п. 6 Workarounds |
| `PDF_TEXT_MIN_CHARS_PER_PAGE` | 50 | Минимум осмысленных символов на странице для отметки «текстовая» |
| `PDF_TEXT_PAGES_MIN_RATIO`    | 0.5 | Доля текстовых страниц, ниже которой документ считается сканом |
| `PDF_TEXT_MIN_AREA_RATIO`     | 0.002 | Минимальная доля площади текста от площади страницы (отсев колонтитулов) |
| `PDF_TEXT_MIN_VALID_CHAR_RATIO` | 0.7 | Доля читаемых символов слоя (отсев кракозябр/битого OCR) |
| `PDF_TABLE_DETECTOR`    | pymupdf                         | Детектор таблиц: `pymupdf` / `docling_layout` / `auto`             |
| `PDF_RENDER_DPI`        | 200                             | Разрешение рендера страницы для layout/OCR                        |
| `EASYOCR_LANGS`         | ru,en                           | Языки EasyOCR (comma-separated)                                   |
| `BREADCRUMB_MAX_DEPTH`  | 2                               | Максимум последних уровней заголовков в крошке                                             |
| `TREE_TEXT_PREVIEW_LEN` | 30                              | Длина превью текста узла дерева                                                            |
| `TEMP_DIR`              | ./temp                          | Каталог для временных файлов                                                               |
| `DEDOC_OUTPUT_DIR`      | rag_parser/output/dedoc_results | Каталог для результатов dedoc                                                              |
| `LOG_LEVEL`             | INFO                            | Уровень логирования                                                                        |
| `DOC_STORE_MAX_ITEMS`   | 64                              | Сколько результатов хранить в памяти                                                       |
| `SUPPORTED_EXTENSIONS`  | 14 шт.                          | Список поддерживаемых расширений                                                           |

### Векторный контур

| Переменная | По умолчанию | Описание |
| --- | --- | --- |
| `VECTOR_STORE` | `memory` | `memory` (офлайн) / `qdrant` (реальный стенд) |
| `EMBEDDING_PROVIDER` | `qwen3` | `qwen3` / `stub` |
| `EMBEDDING_MODEL_NAME` | `Qwen/Qwen3-Embedding-0.6B` | dense-модель |
| `EMBEDDING_DIM` | 1024 | Размерность dense-вектора |
| `EMBEDDING_DEVICE` / `EMBEDDING_DTYPE` | `auto` | `auto`/`cpu`/`cuda`, `auto`/`float32`/`float16` |
| `EMBEDDING_BATCH_SIZE` | 32 | Чанков на вызов `embed_batch` |
| `EMBEDDING_MAX_TOKENS` | 8192 | Усечение входа dense-модели |
| `EMBEDDING_QUERY_INSTRUCTION` | (A.5) | Instruction-префикс **только** для query |
| `EMBEDDING_REVISION` | пусто | Commit SHA для supply-chain пина |
| `SPARSE_PROVIDER` | `neural_sparse` | `neural_sparse` / `splade` / `lexical` / `stub` |
| `SPARSE_MODEL_NAME` | `opensearch-project/…multilingual-v1` | Apache-2.0 sparse-модель |
| `SPARSE_MAX_TOKENS` | 512 | Усечение входа sparse |
| `SPARSE_TOP_TERMS` | 256 | Максимум термов в sparse-векторе |
| `SPARSE_BATCH_SIZE` | 8 | Батч sparse (logits ~106k → >32 = OOM) |
| `RERANKER_PROVIDER` | `qwen3` | `qwen3` / `stub` |
| `RERANKER_MODEL_NAME` | `Qwen/Qwen3-Reranker-0.6B` | Реранкер |
| `RERANKER_MAX_TOKENS` | 2048 | Усечение пары (query, passage) |
| `RERANK_CANDIDATES` | 50 | Сколько хитов отдаётся реранкеру |
| `SEARCH_TOP_K` | 10 | Выдача по умолчанию (clamp ≤100) |
| `SEARCH_PREFETCH_LIMIT` | 50 | Кандидатов из каждой ветки (clamp ≤200) |
| `RRF_K` | 60 | Константа сглаживания RRF |
| `QDRANT_MODE` | `server` | `server` (REST) / `local` (встроенный, для тестов) |
| `QDRANT_URL` | `http://localhost:6333` | REST-адрес |
| `QDRANT_COLLECTION` | `rag_dev` | Имя коллекции |
| `QDRANT_SPARSE_IDF` | false | `modifier=idf` для sparse (сервер ≥1.10) |
| `QDRANT_TIMEOUT_S` | 10 | Таймаут клиента |
| `QDRANT_LOCAL_PATH` | пусто | Путь для `QDRANT_MODE=local` (пусто → `:memory:`) |
| `MAX_CHUNKS_PER_DOCUMENT` | 10000 | Лимит чанков на документ (413 `too_many_chunks`) |
| `HF_TOKEN` | пусто | Токен Hugging Face (секрет, не логируется) |
| `HF_REQUIRE_PINNED_REVISION` | 0 | `1` — отказ старта без commit SHA ревизии |
| `DEFAULT_SESSION_ID` | `default` | Сессия API/CLI по умолчанию |
| `DEFAULT_TENANT_ID` / `DEFAULT_SPACE_ID` | (UUID) | Скоуп payload (MVP: без auth) |
| `TIKTOKEN_ALLOW_DOWNLOAD` | 0 | `1` — разрешить скачивание BPE (иначе только вендор/кэш) |

Настройки размера табличного чанка **нет**: по ТЗ табличный чанк всегда
содержит ровно одну строку данных (см. «Таблицы»).

## Поддерживаемые форматы

**14 расширений**: `.docx`, `.doc`, `.odt`, `.rtf`, `.xlsx`, `.xls`, `.csv`,
`.tsv`, `.pdf`, `.html`, `.htm`, `.txt`, `.xml`, `.md`. Любое другое
расширение (`.pptx`, `.epub`, `.exe`) → **HTTP 422**.

| Формат   | Расширения      | Как обрабатывается                                                   |
| -------- | --------------- | -------------------------------------------------------------------- |
| DOCX     | `.docx`         | `DocxReader` dedoc напрямую (`DedocManager.parse`)                   |
| DOC      | `.doc`          | **Требуется LibreOffice**: dedoc конвертирует в DOCX через `soffice` |
| ODT      | `.odt`          | **Требуется LibreOffice**: конвертация в DOCX через `soffice`        |
| RTF      | `.rtf`          | **Требуется LibreOffice**: конвертация в DOCX через `soffice`        |
| XLSX     | `.xlsx`         | `ExcelReader` dedoc напрямую — единственный парсер, без обёрток      |
| XLS      | `.xls`          | Конвертация xlrd→openpyxl внутри `DedocParser`, далее как xlsx       |
| CSV/TSV  | `.csv`, `.tsv`  | `CSVReader` dedoc напрямую + явные `delimiter`/`encoding=utf-8`      |
| PDF      | `.pdf`          | **Пайплайн**: классификация (текст/скан) → постраничный маршрут (без таблиц → PyMuPDF; с таблицами/скан → layout + EasyOCR + TableFormer) → склейка MD → dedoc (через `.md`) |
| HTML     | `.html`, `.htm` | `HtmlReader` dedoc напрямую + маркерный маршрут таблиц (п. 3a)       |
| TXT      | `.txt`          | `RawTextReader`, если таблиц нет; иначе → HTML + `HtmlReader`        |
| XML      | `.xml`          | Свой препроцессор `<section>/<table>/<item>` → HTML → `HtmlReader`   |
| MD       | `.md`           | `mistune` (плагин `table`) → HTML → `HtmlReader`                     |
| PDF→DOCX | `.pdf`          | Legacy: удалён (PDF обрабатывается собственным пайплайном)          |

`.doc`, `.odt`, `.rtf` — один и тот же документ в разных обёртках: результат
совпадает побайтово с `.docx`. Реальный вызов при разборе `.odt`:
`soffice --headless --convert-to docx --outdir <tmp> <file>`; без LibreOffice
`require_libreoffice()` даёт точную диагностику вместо падения в глубине
конвертера.

Текстовые форматы (`html`/`md`/`xml`/`txt`) идут через HTML намеренно:
`RawTextReader` не знает ни `#`-заголовков, ни pipe-таблиц, ни тегов XML,
из-за чего структура терялась полностью (у `.md` все чанки получали один
`parent_id`). Подробности и замеры — п. 3a Workarounds. Промежуточные
`.html` удаляются в `finally`.

`.xlsx` идёт в dedoc без посредников (тест `test_xlsx_goes_through_dedoc_without_conversion`
проверяет, что `DedocManager.parse` вызван, а конвертация не запускается, —
: защита от будущего увода xlsx мимо dedoc при рефакторинге).

`.xls` конвертируется потому, что dedoc обрабатывает legacy BIFF только через
LibreOffice: `ExcelConverter.convert` выполняет
`soffice --headless --convert-to xlsx`, который исключён ограничениями.
Без конвертации разбор падает с точной ошибкой:

```
DocumentParseError: dedoc failed to parse the document:
[Errno 2] No such file or directory: 'soffice'
```

Конвертация — внутри единого фасада `DedocParser` (отдельного парсера нет),
только CPU. Объединённые диапазоны переносятся (`xlrd` отдаёт
`sheet.merged_cells` только с `formatting_info=True`, есть в BIFF8; в старых
BIFF5 список может быть пуст — тогда для xls работает эвристический
forward-fill).

## PDF-пайплайн

Обработка PDF (ТЗ `promt_for_agent.txt`) построена как маршрутизирующий
пайплайн `rag_parser/parsers/pdf_pipeline.py` с единым интерфейсом
`parse_pdf(path) -> markdown_str`:

1. **Классификация** (`pdf_classifier.py`, PyMuPDF): страница «текстовая»,
   если осмысленных символов ≥ `PDF_TEXT_MIN_CHARS_PER_PAGE`, их площадь
   ≥ `PDF_TEXT_MIN_AREA_RATIO` и слой адекватен (доля читаемых символов ≥
   `PDF_TEXT_MIN_VALID_CHAR_RATIO` — отсев кракозябр и битого OCR-слоя).
   Документ текстовый, если доля таких страниц ≥ `PDF_TEXT_PAGES_MIN_RATIO`.
   Смешанные случаи (страницы-картинки, мусорный слой) уходят в OCR-ветку.
2. **Детекция таблиц** на страницах текстового PDF (`pdf_table_detector.py`,
   `pymupdf.find_tables`).
3. **Маршрутизация постранично** (`pdf_router.py`):
   - страница без таблиц → быстрый PyMuPDF → Markdown (EasyOCR и
     TableFormer НЕ вызываются);
   - страница с таблицей / скан-страница (`pdf_page_processor.py`) —
     рендер страницы в изображение → layout-детекция (bbox'ы; картинки
     игнорируются) → текстовые блоки в EasyOCR, таблицы → TableFormer →
     сборка блоков в порядке чтения (сверху вниз, с учётом колонок).
4. **Склейка** Markdown всех страниц строго в исходном порядке номеров
   страниц. Маршрут каждой страницы логируется
   (`page 3: text-only → pymupdf`, `page 4: table → layout+easyocr+tableformer`).
5. **Итоговый Markdown** (не исходный PDF) передаётся в dedoc через
   существующий `.md-`маршрут (`mistune` → HTML → `HtmlReader`).

Модели (EasyOCR, layout, TableFormer) — process-wide singletons
(`pdf_models.py`): загружаются один раз и переиспользуются, не создаётся
заново на каждую страницу. Языки EasyOCR — из конфига (`EASYOCR_LANGS`,
минимум `ru,en`). Падение TableFormer/EasyOCR на странице не теряет
страницу: fallback на структурный ``find_tables`` / текстовый слой / OCR
кропа с логированием warning и отметкой в метаданных (`failed_pages`).

### Ограничения CPU-окружения

В CPU-окружении без Docling/EasyOCR модели автоматически не загружаются:
layout-детекция откатывается на эвристическую сегментацию PyMuPDF
(`_layout_via_pymupdf`), табличные страницы на страницах с текстовым слоем
восстанавливаются через `find_tables().to_markdown()`, OCR-страницы
(скан) дают пустой результат с предупреждением в логах и пометкой в
`metadata["failed_pages"]` — краха процесса нет, порядок страниц сохранён.

Сканированный PDF целиком обрабатывается OCR-веткой постранично; если
OCR недоступен в окружении, возвращается понятная ошибка разбора
(400, `X-Error-Type: parse_error`), а не заглушечный 500.

## Качество парсинга: один документ в девяти форматах

Эталон — `input/gost_report.docx`: 42 заголовка, 9 таблиц, 0 orphan,
19 подавленных строк оглавления, 193 чанка. Тот же документ прогоняется
через пайплайн во всех остальных форматах и сверяется с эталоном скриптом
`scripts/compare_all_formats.py` (артефакты эталона — в `input/etalon/`).

| Формат         | Заголовки | Таблицы | Orphan | Чанки | Отличия от эталона                                            |
| -------------- | --------- | ------- | ------ | ----- | ------------------------------------------------------------- |
| `.docx`        | 42        | 9       | 0      | 193   | эталон                                                        |
| `.doc`         | 42        | 9       | 0      | 193   | нет                                                           |
| `.odt`         | 42        | 9       | 0      | 193   | нет                                                           |
| `.rtf`         | 42        | 9       | 0      | 193   | нет                                                           |
| `.html`/`.htm` | 42        | 9       | 0      | 193   | нет                                                           |
| `.txt`         | 42        | 9       | 0      | 193   | нет (регистр источника сверяется регистронезависимо)          |
| `.md`          | 40        | 9       | 0      | 191   | 2 строки титульного блока отсутствуют в самом файле           |
| `.xml`         | 38        | 9       | 0      | 187   | те же 2 строки + три строки заголовка лежат в одном `<title>` |
| `.pdf`         | 38        | 9       | 1      | 250   | ограничения конвертера (п. 6 Workarounds)                     |

Замер сделан на корпусе `input/gost_report.*` от 2026-10-11
(`scripts/compare_all_formats.py`, запуск ниже).

Запуск сверки:

```bash
python scripts/compare_all_formats.py            # все форматы
python scripts/compare_all_formats.py --strict   # дельты источника — тоже ошибки
```

Отчёт: `output/comparison_results.json`. Дельты, заложенные в самом исходнике
(отсутствующие строки титула, верхний регистр `.txt`, слитый `<title>`),
перечислены в `KNOWN_SOURCE_DELTAS` скрипта: они не маскируются внутри
сравнения, а показываются отдельным блоком «допущено».

Что делает препроцессор для разметочных форматов (`.html`/`.md`/`.xml`):

- **уровни** приводятся к эталонной шкале (`dedoc_tree.normalize_markup_levels`):
  тело документа в разметке начинается на уровень глубже титульного блока
  (`<h2>`/## там, где в эталоне `<h1>`/`#`), сдвиг берётся из самого файла —
  по уровню, на котором лежит большинство разделов «N Название»;
- **титульный блок**: `<p class='org'|'country'|'num'>` → `<h1>`, строка «ОКС …» →
  `<h1>` (в DOCX это тоже заголовки);
- **пункты предисловия** → заголовки уровня 1 с номером без точки
  («1 ПОДГОТОВЛЕН …», а не «1. ПОДГОТОВЛЕН …»);
- **термины и приложения**: абзац, начинающийся с полужирного многоточечного
  номера («`<b>3.1 …</b>`»), → `<h{глубина+1}>`; метка приложения и его
  название — два заголовка (уровни 1 и 2);
- **пункты, пронумерованные в самом тексте** («[1] ISO/IEC …»), становятся
  абзацами, иначе рендерер добавил бы вторую нумерацию («1. [1] …»); пункт
  при этом **заменяется** абзацем, а не переименовывается: `<p>` внутри
  `<ul>` рендерер выбрасывает вместе с текстом (на этом сломалось чтение
  библиографии из `.md`);
- **оглавление** гасится по маркеру номера страницы, поэтому у XML записи
  `<entry number=… page=…>` рендерятся как «1 Область применения … 1».

Правила не выдумывают структуру: без разметки (`.txt`) заголовки по-прежнему
распознаёт `header_promoter` по тексту и нумерации.

Инварианты, зафиксированные тестами (`rag_parser/tests/test_format_parity.py`):
для каждого формата — 42 заголовка (у `.md` 40 и у `.xml` 38, см. дельты
выше), 9 таблиц, 193 чанка (у `.md` 191, у `.xml` 187), отсутствие orphan,
подавление 19 строк оглавления, вложенность «5.1» в «5», у всех чанков
`breadcrumb`/`parent_id`, табличный чанк = одна строка данных, в тексте нет
ни строк-разделителей, ни маркеров таблиц, библиография читается целиком.
Всего по репозиторию: 642 теста проходят.

## Дерево документа

`POST /api/parse` возвращает `tree: TreeNode` (pydantic-рекурсия:
`type/level/text/children/metadata`):

- типы: `document | header | paragraph | list_item | table | raw_text`;
- заголовки dedoc называются `header` (значение `heading` нормализуется);
- `text` — **урезанное превью**: первые `TREE_TEXT_PREVIEW_LEN` (30) символов
  - `…`, только для отображения во фронтенде;
- в `metadata` только `annotations_count` — аннотации целиком не дублируются
  (плюс служебные счётчики `toc_suppressed`, `paren_suppressed`,
  `orphan_tables`);
- полные тексты живут в `.md` и `raw_dedoc_tree_{doc_id}.json`;
- **чанкинг всегда работает по полным текстам**: Markdown собирается из
  полного дерева, урезание применяется последним шагом перед отдачей в API/UI.

Таблицы стоят в дереве на месте из исходника, а не в конце: dedoc вешает на
абзац перед таблицей `TableAnnotation(name="table", value=<uid таблицы>)`,
парсер вставляет таблицу первым ребёнком якоря (до промоции якорь с ребёнком
не режется — привязка выполняется строго после промоции, `reattach_tables`;
аннотации переживают split/merge со пересчётом оффсетов).

Одинаковые таблицы (одинаковый XML → одинаковый uid, баг dedoc) разбираются
**очередью**: одна аннотация = одна таблица, см. «Известные ограничения и
обходные пути», п. 2.

Без аннотации (`xlsx`/`xls`/`csv`/`html` — dedoc их не выдаёт) — append в
конец + warning и счётчик `orphan_tables`. Это физическое ограничение
формата; синтез якорей по эвристике сознательно не делается, чтобы не
портить `parent_id` в Child-Parent выдаче.

На диске (`DEDOC_OUTPUT_DIR`): `raw_dedoc_tree_{id}.json` (сырой JSON dedoc)
и `parsed_{id}.md`. Скачивание: `?format=md|json|tree` (`tree` — урезанное
дерево).

## Breadcrumb-обогащение

Путь заголовков от корня до родителя узла, разделитель `" > "`. Берутся
**последние `BREADCRUMB_MAX_DEPTH` = 2 уровня** — ближайшие к чанку заголовки
несут больше смысла для эмбеддинга.

| Путь заголовков                   | Breadcrumb                          |
| --------------------------------- | ----------------------------------- |
| `1.1 Название`                    | `1.1 Название`                      |
| `1.1 Название` → `1.1.1 Название` | `1.1 Название > 1.1.1 Название`     |
| `1.1` → `1.1.1` → `1.1.1.1`       | `1.1.1 Название > 1.1.1.1 Название` |
| заголовков над чанком нет         | `None` (обогащение не применяется)  |

Если путь короче лимита — берётся весь. `max_depth <= 0` отключает
ограничение (для отладки).

- текстовые чанки: `text_for_embedding = "[Раздел 2 > 2.3 ...] текст"`;
- табличные чанки: `[breadcrumb]` в начале **обоих** представлений (`text` и
  `text_for_embedding`); NL-представление не содержит `|`.

## Таблицы

Каждый табличный чанк содержит **заголовок таблицы + ровно одну строку
данных** (ТЗ 3.3). Количество строк **не настраивается**: это жёсткое
бизнес-требование (поиск по конкретной строке), а не параметр качества.
Параметра `table_chunk_size` нет ни в API, ни в UI, ни в конфиге.

Двойное представление (`dual representation`):

| Поле                 | Формат                                           | Пример                                                         |
| -------------------- | ------------------------------------------------ | -------------------------------------------------------------- |
| `text`               | Markdown с `\|` — для LLM                        | `\| Регион \| Q1 \|`<br>`\|---\|---\|`<br>`\| Север \| 100 \|` |
| `text_for_embedding` | естественный язык, **без `\|`** — для эмбеддинга | `Регион: Север, Q1: 100`                                       |

Проверено на реальных документах: ни один `text_for_embedding` табличного
чанка не содержит `|`, а каждый `text` содержит.

Заголовок таблицы: используется ближайший **preceding header**; к нему
применяется то же правило двух последних уровней, что и к breadcrumb. Таблица
остаётся в том узле дерева, где была в оригинале (см. «Дерево документа»).

## Child-Parent retrieval

Каждому чанку присваиваются два поля группировки:

| Поле          | Значение                                                                                                      |
| ------------- | ------------------------------------------------------------------------------------------------------------- |
| `parent_id`   | ID **ближайшего заголовка**, к которому относится чанк (`h_1`, `h_2`, …), или `None`, если заголовков не было |
| `chunk_order` | порядковый номер чанка **внутри** этого родителя, с 0                                                         |

ID детерминированные: `h_<N>` по порядку обхода дерева — не uuid и не хеш
текста, поэтому повторный разбор того же документа даёт те же значения.

Заголовок сам является первым чанком своего раздела (`chunk_order = 0`),
поэтому раздел содержит и свой заголовок, и весь текст под ним.

Развёртка найденного чанка в его раздел:

```bash
curl "http://localhost:8000/api/parse/<document_id>/parents?index=44"
```

- если у чанка есть `parent_id` → возвращаются **все** чанки этого родителя,
  отсортированные по возрастанию `chunk_order`;
- если `parent_id is None` (в документе не было заголовков) → возвращается
  **только** этот один чанк, агрегации нет.

Ошибки: неизвестный `document_id` → `404`; `index` вне диапазона → `400`
(`X-Error-Type: index_out_of_range`); отрицательный `index` → `400`
(глобальный обработчик валидации приводит всё к 400).

Логика вынесена в **чистую функцию** `rag_parser.core.retrieval.expand_to_parents(chunks, hit_index)`
— без FastAPI, Pydantic и `document_store`, поэтому она тестируется в
изоляции и переиспользуется в пакетной обработке и UI.

Пример: найденная строка таблицы (`index=44`, `parent_id=h_25`,
`chunk_order=5`) разворачивается в полный раздел из 10 чанков с
`chunk_order` 0…9 — 5 текстовых и 5 табличных.

## Header promotion

Скоринг и пороги **удалены полностью**. Заголовок определяется по семи
жёстким правилам: подошло хотя бы одно — строка становится `header`,
уровень считается по строгим правилам (`classify_header` в
`parsers/header_promoter.py`).

| №   | Правило                                                                                    | Уровень        |
| --- | ------------------------------------------------------------------------------------------ | -------------- |
| 1   | Размер шрифта ≥ 13pt **и** строго больше базового размера текста                           | по вложенности |
| 2   | Начало строки: «Раздел», «Глава», «Часть», «Том», «Книга»                                  | 1              |
| 3   | Начало строки: «Введение», «Заключение», «Приложение», «Список литературы», «Библиография» | 1              |
| 4   | Начало строки: «Содержание», «Оглавление», «Table of Contents», «Contents»                 | 1              |
| 5   | Полный КАПС (пробелы и пунктуация игнорируются)                                            | 1              |
| 6   | КАПС с нумерацией: «2.3 АНАЛИЗ ДАННЫХ»                                                     | по трекеру     |
| 7   | Числовая нумерация `^(\d+(\.\d+)*)[.)\s]`                                                  | **по трекеру** |
| 8   | Жирный текст в начале строки: «**Подраздел**»                                              | по трекеру     |
| 9   | Жирность по аннотациям DOCX: строка набрана жирным целиком                                 | по трекеру     |

### Уровень заголовка: `HeaderLevelTracker`

«Уровень = точек + 1» не работает на вложенности: «1.1» и «1.2» получают
одинаковый уровень, хотя у документа бывает «1.2.1», где «1.2» — уже
третий уровень. Поэтому уровень считает `HeaderLevelTracker` — **один
экземпляр на документ**, с состоянием:

| Событие                                                                                  | Действие                                       |
| ---------------------------------------------------------------------------------------- | ---------------------------------------------- |
| базовый заголовок (цифра + КАПС либо цифра + жирный)                                     | уровень 1, стек сбрасывается                   |
| триггер: нумерация с точками / жирный без цифры / «Раздел», «Глава», «Параграф», «Часть» | следующий уровень                              |
| соседство («1.1» → «1.2»)                                                                | тот же уровень, элемент стека **заменяется**   |
| попытка уйти глубже 3                                                                    | скользящее окно: верхний уровень отбрасывается |

Глубина ограничена **тремя уровнями**: «1.1.1.1» → 3, а не 4.
`classify_header()` при этом остаётся чистой функцией («это заголовок?»), а
итоговый уровень проставляет трекер — поэтому её сигнатура не менялась и
изолированные тесты правил продолжают работать.

Настраивать промоцию нечем — если нужно иначе, правьте правила в модуле.
Переменной `HEADER_PROMOTION_THRESHOLD`, параметру API `header_threshold`
и слайдеру в UI больше нет.

### Жирный текст: где триггер работает, а где нет

`HtmlReader` извлекает только текст, поэтому `<strong>`/`<b>` до него не
доживают. `markdown_preprocessor` заменяет их на текстовый маркер
`__BOLD__`, который переживает разбор; `strip_bold_markers()` убирает его
перед генерацией Markdown. По форматам:

| Формат          | Триггер жирного | Почему                                                                                                               |
| --------------- | --------------- | -------------------------------------------------------------------------------------------------------------------- |
| `.txt`          | **работает**    | `**текст**` сохраняется в тексте как есть                                                                            |
| `.md`           | не применяется  | разметка авторитетна, промоция выключена (`promote_non_headers=False`); маркер всё равно ставится и потом вычищается |
| `.html`, `.xml` | не применяется  | там же — разметка источника                                                                                          |
| `.docx`         | частично        | dedoc хранит жирность в аннотациях, а не в тексте; срабатывает только если жирный текст попал в строку               |

Триггер проверен на `.txt`: `**Жирный подзаголовок**` → уровень 2,
`***Глубже***` → уровень 3.

### Правило 9: жирность из DOCX

В DOCX жирность **не в тексте**, а в аннотациях: `dedoc` создаёт
`BoldAnnotation` на каждый жирный run
(`readers/docx_reader/line_with_meta_converter.py`). Эти аннотации приходят в
`node.metadata["annotations"]`, который уже передаётся в `classify_header`
вторым параметром — ни смена сигнатуры, ни отдельный экстрактор метаданных
не нужны.

Порог жёсткий: жирным должно быть **≥90% строки** (`BOLD_HEADING_COVERAGE`).
У заголовка жирно всё, у выделенного термина («**ПДн** — персональные
данные») — только начало, поэтому термин остаётся абзацем. Проверено на
DOCX без стилей Heading: `Предисловие` → заголовок, `ПДн — …` → абзац.

### Подавление оглавления

Строки оглавления не должны становиться заголовками: в `gost_report.txt` это
было 19 фантомных разделов из 56 заголовков (почти все уровня 1), а у
`gost_report.docx` — 19 из 58.

Два независимых механизма:

- **TOC-серии** — ≥5 подряд идущих «Раздел N» с N строго +1 (поле TOC
  Word). Прежнее поведение.
- **Область «Содержание»** — от строки-«Содержание»/«Оглавление»/«Contents»
  до первого не-TOC абзаца. Записью считается строка с маркером страницы
  (`…`, `...`) и нумерацией либо структурным словом. Подавление применяется
  только при ≥`TOC_SERIES_MIN` записей, иначе это обычный текст со ссылками
  на страницы.

Число подавленных строк — в `tree.metadata["toc_suppressed"]`.

Важная деталь: обход области идёт по **всем** узлам документа, а не только по
листьям. Запись оглавления может оказаться составным узлом (у него есть
дети) — тогда до листьев она не дойдёт и станет заголовком целиком. Именно
так просочились «5.2», «6.2» и «6.2.3» в `gost_report.txt`.

Два doc-level правила (счётчики в `tree.metadata` — `toc_suppressed` /
`paren_suppressed`):

- **Супрессия `N)`**: при ≥2 distinct «Раздел N» в документе строки вида
  `N)` не промоутятся вовсе (это пункты перечня, а не заголовки; префикс
  `N)` ставит сам dedoc из автонумерации Word — `numbering.xml, lvlText=%1)`).
- **TOC-серии**: ≥5 подряд идущих «Раздел N» с N строго +1 (оглавление)
  остаются paragraph поштучно. Плюс отдельная область «Содержание» —
  см. «Подавление оглавления» выше.

Многострочные узлы предварительно режутся на строки (аннотации
пересчитываются по диапазонам), затем абзацы склеиваются обратно. Финал —
глобальный ребилд: дерево сплющивается в порядок документа и
пересобирается стеком по уровням, поэтому промоутнутый заголовок всплывает
из чужой dedoc-вложенности (lift) вместо погребения в ней.

**Для форматов с авторской разметкой правила не применяются.** В `.html`,
`.md`, `.xml` разметка источника сама задаёт структуру: dedoc превращает
`h1`-`h6` / `<section>` в заголовки с уровнями, и промоутить больше нечего.
Более того, жёсткие правила там **вредны**: нумерованный пункт предисловия
(`<item number="1">ПОДГОТОВЛЕН ...`) под rule 7 был бы повышен до заголовка,
и его таблицы приписались бы не к тому разделу. Поэтому для этих
форматов `promote_headers(..., promote_non_headers=False)`; у `.txt`
(разметки нет) классификация остаётся прежней. Смотрите
`MARKUP_AUTHORITATIVE_EXTENSIONS` в `parsers/dedoc_parser.py`.

## Типы чанкинга

| Тип         | Текстовая стратегия (`chonkie`) | Параметры                             |
| ----------- | ------------------------------- | ------------------------------------- |
| `none`      | —                               | `chunks = null`                       |
| `fixed`     | `TokenChunker` (`cl100k_base`)  | `chunk_size` (200), `overlap` (50)    |
| `sentence`  | `SentenceChunker`               | `chunk_size` (200)                    |
| `semantic`  | `SemanticChunker`               | `chunk_size` (200), `threshold` (0.5) |
| `recursive` | `RecursiveChunker`              | `chunk_size` (200), `overlap` (20)    |

`chunk_size` — 100…2000, `overlap` — 0…500 (< `chunk_size`), `threshold` —
строго (0, 1), `header_threshold` — 0…8. Параметра `table_chunk_size` нет:
размер табличного чанка фиксирован (одна строка данных).
Семантический чанкер тянет модель с Hugging Face (~2 ГБ), нужен интернет.

## Примеры использования API

```bash
curl -X POST http://localhost:8000/api/parse \
  -F "file=@report.pdf" \
  -F "chunking_type=none"

curl -X POST http://localhost:8000/api/parse \
  -F "file=@complex_structured.docx" \
  -F "chunking_type=recursive" \
  -F "chunk_size=500" \
  -F "overlap=50" \
  -F "header_threshold=2.0"

curl -OJ "http://localhost:8000/api/parse/<document_id>/download?format=tree"

# Child-Parent: развернуть найденный чанк в его раздел
curl "http://localhost:8000/api/parse/<document_id>/parents?index=44"
```

### HTTP-коды

| Код | Случай                                                                                      |
| --- | ------------------------------------------------------------------------------------------- |
| 200 | Успех                                                                                       |
| 400 | Битый файл, неверные параметры чанкинга                                                     |
| 404 | `document_id` не найден; удалённый `/api/parse_dedoc`                                       |
| 413 | Файл больше `MAX_FILE_SIZE_MB`                                                              |
| 422 | Неподдерживаемый формат (`.pptx`, `.exe`, …)                                                |
| 500 | Непредвиденная ошибка сервера                                                               |

## Пакетная обработка

`rag_parser/scripts/process_input_folder.py` прогоняет всю папку `input/`
через тот же пайплайн, что и API (`DedocParser` → `HybridRagChunker`), и
складывает результаты в `output/`:

| Файл на каждый вход  | Содержимое                                                             |
| -------------------- | ---------------------------------------------------------------------- |
| `{stem}_parsed.md`   | итоговый Markdown                                                      |
| `{stem}_chunks.json` | чанки с `breadcrumb`, `parent_id`, `chunk_order`, `text_for_embedding` |
| `{stem}_tree.json`   | структурное дерево документа                                           |

```bash
# из корня репозитория
python -m rag_parser.scripts.process_input_folder

# свои каталоги, без подкаталогов, только парсинг без чанков
python -m rag_parser.scripts.process_input_folder \
    --input-dir input --output-dir output --no-recursive --no-chunking

# другие параметры чанкинга
python -m rag_parser.scripts.process_input_folder \
    --text-strategy recursive --chunk-size 500 --overlap 50 \
    --header-threshold 5.0 --log-level WARNING
```

Особенности:

- настройки те же, что и у API — `chunk_size`, `overlap`,
  `SEMANTIC_THRESHOLD` читаются из `core/config.py` (или `.env`);
- прогресс-бар — `tqdm`, логи — `structlog` (на stderr);
- **ошибка одного файла не прерывает цикл**: она логируется как
  `parse_failed`, а остальные файлы обрабатываются; в конце печатается
  `Processed X/Y files successfully`;
- файлы с неподдерживаемым расширением и временные `~$*.docx` пропускаются;
- при совпадении имён (`a.docx` и `a.txt`) файлы не затирают друг друга —
  следующий получает суффикс `_2`.

## Тесты

```bash
# Офлайн: сеть, веса и Qdrant не нужны (stub/in-memory)
python -m pytest -m "not integration"

# Live: веса + запущенный Qdrant; без них тесты честно skip'аются
python -m pytest -m integration

# Покрытие парсеров и чанкеров
python -m pytest -m "not integration" \
    --cov=rag_parser.parsers --cov=rag_parser.chunkers --cov-fail-under=80
```

Актуально: **1805 passed / 11 skipped**, **3 падения** — pre-existing и не
связаны с векторным контуром (`test_format_parity[gost_report.pdf]`: 10 таблиц
против эталонных 9; воспроизводится на docling 2.143.1).
Контракт `VectorStore` единый: один и тот же набор тестов гоняется на
`InMemoryVectorStore` и `QdrantVectorStore` (local mode, без Docker). Фикстуры: `.docx`/`.xlsx` — через
python-docx/openpyxl, `.xls` — предсгенерирован (`test_data/sample.xls`,
генератор — xlwt), PDF — собственный генератор без зависимостей (включая
скан без текстового слоя для проверки 422).
`test_data/merged_cells.xlsx` — merged-диапазоны (горизонтальные, вертикаль,
2D-блок), `complex_structured.docx` — эталонный документ (перегенерируется
скриптом при отсутствии).

## Структура проекта

```
rag_parser/
├── api/            # FastAPI: роуты parse/index/search/models, схемы, ошибки,
│                   # composition root, структурные логи
├── application/    # use case-ы: IndexDocumentService, SearchService, DTO
├── core/           # ports (ABC+DTO), entities, errors, config, retrieval, tokenization
├── infrastructure/ # эмбеддинги/спарс/реранк Qwen3+stub, vector_store (memory+Qdrant), фабрики
├── parsers/        # dedoc_parser (единственный) + dedoc_tree + merged_cells
│                   # + header_promoter + pdf_bbox_guard + pdf_via_docx
│                   # + препроцессоры html/markdown/xml/text
├── chunkers/       # token, sentence, semantic, recursive, table (chonkie)
│                   # + hybrid + breadcrumb + chonkie_embeddings (адаптер провайдера)
│                   # + data/tiktoken (вендоренный BPE cl100k_base)
├── frontend/       # Streamlit UI: разбор + вкладка «Индекс / Поиск»
├── scripts/        # index_document (CLI), qdrant_healthcheck, пакетная обработка,
│                   # генерация тестовых данных, debug_*
├── test_data/      # complex_structured.docx, merged_cells.xlsx, sample.xls
├── output/         # Результаты dedoc (в .gitignore)
├── tests/          # test_dedoc_tree, test_merged_cells, test_header_promoter,
│                   # test_breadcrumb, test_chunkers, test_retrieval,
│                   # test_process_input_folder, test_pdf_bbox_guard, test_api
├── main.py
├── requirements.txt
└── .env.example
```

## Миграция с markitdown: что удалено и почему

Удалены `parsers/markitdown_parser.py`, `parsers/xlsx_parser.py` (calamine),
`parsers/csv_parser.py`, их тесты и фабрики, эндпоинт `/api/parse_dedoc`
(остался один `/api/parse`), зависимости `markitdown[all]` и
`python-calamine`. Причины: единый структурный парсер (дерево + таблицы +
иерархия) вместо трёх «плоских» конвертеров; dedoc отдаёт merged-диапазоны и
иерархию, которых у конвертеров не было. В коде не осталось упоминаний
markitdown/calamine (этот раздел — единственное исключение).

Forward-fill merged cells перенесён из старого xlsx-парсера и усилен до точной
заливки: `DedocParser` читает реальные диапазоны книги (`openpyxl`,
таблица `i` ↔ лист `i`, размерность сверяется — при несовпадении потабличный
fallback на эвристику с warning) и копирует значение левой-верхней ячейки во
все клетки диапазона независимо от направления (вправо/вниз/2D).
Эвристика «слева, затем сверху» осталась только fallback без доступа к файлу;
именно она была неточна на вертикальных мёрджах с непустым левым соседом.

## Известные ограничения и обходные пути (Workarounds)

Здесь описано то, что **нельзя починить настройками** — приходится обходить
баги и ограничения dedoc 2.8.

### 1. `dedoc` устанавливается через `--no-deps`

dedoc 2.8 — пакет 2023 года с жёсткими пинами, которые **несовместимы** с
современным стеком:

| Пин dedoc              | Конфликтует с                                                       |
| ---------------------- | ------------------------------------------------------------------- |
| `starlette<=0.27.0`    | `fastapi>=0.104` требует `starlette>=0.37` — пересечение **пусто**  |
| `scipy<=1.11.2`        | актуальный scipy                                                    |
| `python-docx==0.8.11`  | актуальный python-docx                                              |
| `scikit-image<=0.21.0` | нет wheel'ов для Python 3.12 (сборка из исходников падает на meson) |

Обычный `pip install dedoc==2.8` завершается `ResolutionImpossible`. Обход:
поставить dedoc с `--no-deps` — его зависимости придут транзитивно вместе
с остальным стеком из `requirements.txt`.

**Почему это безопасно.** Мы импортируем только `DedocManager`; модули,
которые защищают эти пины, сервис не загружает:

- `starlette` используется только в `dedoc/api/dedoc_api.py` — единственное
  место в пакете, которое мы не импортируем (проверено grep);
- `scikit-image` — только в `PdfImageReader`/columns-классификаторе, то есть
  в OCR-ридере, который сознательно исключён из `manager_config`.

`torch`, `torchvision`, `transformers` — extras dedoc, обычным
`pip install` не тянутся.

### 2. Коллизия UID таблиц (баг dedoc 2.8) — исправлена у нас

dedoc считает идентификатор таблицы как хеш **её XML без дедупликации**:

```python
# dedoc/readers/docx_reader/data_structures/table.py
self.__uid = hashlib.md5(xml.encode()).hexdigest()
```

Для абзацев дедупликация есть (`while uid in self.uids_set: uid = f"{raw_uid}_{n}"`),
для таблиц — **нет**. Следствие: N побайтово одинаковых таблиц получают
**одинаковый** uid.

На реальном документе (ГОСТ) это давало **8 orphan-таблиц из 9**: все девять
таблиц «Показатель / Q1 / Q2» идентичны, у них один uid, и при хранении
`dict[uid] -> узел` схлопывались в одну.

**Что мы сделали** (`parsers/dedoc_tree.py::_attach_tables`): храним на каждый
uid **очередь** таблиц вместо одного узла и разбираем её при обходе дерева —
ровно одна таблица на одну встретившуюся аннотацию. Это корректно, потому
что и список таблиц, и порядок обхода аннотаций идут в порядке документа,
поэтому i-я аннотация соответствует i-й таблице.

Результат на `gost_report.docx`: orphan **8 → 0**, все 9 таблиц стоят в
своих разделах (`1 Область применения`, `5 Общие положения`, `5.1`,
`5.2`, `6.1`, `6.2.1`, `6.2.2`, `6.2.3`, `7 Правила применения`).

Диагностика воспроизводится одной командой:

```bash
python -m rag_parser.scripts.debug_table_annotations
```

### 3. Таблицы без якорей: xlsx / xls / csv

Для этих форматов dedoc **не выдаёт `TableAnnotation` вообще** — таблицы
приходят отдельным списком в `content.tables`, без привязки к тексту.
Проверено: `report_long.xlsx` — 1 таблица, 0 аннотаций.

Это **физическое ограничение формата**, а не баг парсера: в таблице нет
соседнего абзаца, к которому можно было бы привязаться. Такие таблицы
корректно становятся `orphan` и дописываются в конец документа; их количество
отдаётся в `tree.metadata["orphan_tables"]`, а в логах — предупреждение
`orphan_tables`.

**Синтез якорей по эвристике сознательно не делаем.** Он давал бы ложные
привязки, а значит — неверные `parent_id`, что ломает Child-Parent выдачу
(см. «Child-Parent retrieval»). Так же поступает и сам dedoc в `json2md`.

Практическое следствие: для xlsx/csv **таблица всегда в конце**, и её
`parent_id = None`. Для docx/doc/odt/rtf позиция сохраняется точно.

А вот для **текстовых форматов** (`html`, `md`, `xml`, `txt`) проблема
решается — см. следующий пункт.

### 3a. HTML и производные форматы (`html`/`md`/`xml`/`txt`): маркерный маршрут

`HtmlReader` в dedoc 2.8 **не создаёт `TableAnnotation` вообще**, поэтому
таблицы теряли позицию и улетали в конец (все 9 таблиц `gost_report.html`
становились orphan). Дополнительно: без параметра
`handle_invisible_table=true` таблица **вообще исчезает**, а с ним — её
содержимое дублируется обычным текстом в соседнем абзаце.

Поэтому для этих форматов таблицы извлекаем **мы**, а не dedoc:

1. BeautifulSoup находит все `<table>` и рендерит их в Markdown
   (`parsers/html_preprocessor.py`);
2. на месте каждой таблицы остаётся `<p>__RAGTABLE_N__</p>`;
3. документ разбирается `HtmlReader` — заголовки дают иерархию, а маркеры —
   позицию;
4. `attach_tables_by_position()` превращает абзац-маркер в узел-таблицу
   **на его месте** (`extract_and_attach_tables`), привязывая к последнему
   заголовку выше.

Побочный эффект — дублирования текста нет вообще.

#### Почему таблица встаёт на место, а не в конец раздела

Первая версия дописывала таблицы в конец `children` раздела. Для документа
с вложенными подразделами это ломало порядок: у раздела «5» есть своя
таблица **и** вложенные «5.1»/«5.2», поэтому его таблица выводилась уже
после поддерева 5.2 — в Markdown она читалась как **вторая таблица
раздела 5.2**, а сам раздел 5 оставался вовсе без таблицы (всего 9 таблиц,
а не 10). Заметно это только там, где у раздела есть и своя таблица, и
вложенные подразделы, — поэтому баг и выглядел как «особенность 5.2».

DOCX такого не делает: `_attach_tables` вставляет таблицу первым ребёнком
узла-якоря, то есть тоже по месту. Проверено на всех пяти форматах — по 9
таблиц в правильных разделах, 0 orphan:

```
$ python -m rag_parser.scripts.debug_table_duplication
  #  раздел
  1  1 Область применения
  2  5 Общие положения        <- была потеряна, теперь на месте
  3  5.1 Первое положение
  4  5.2 Второе положение    <- ровно одна таблица
  ...
```

Форматы-производные получаются так: `.md` — через `mistune` с плагином
`table` (`parsers/markdown_preprocessor.py`), `.xml` — собственным маппингом
`<section>/<table>/<item>/<definition>` (`parsers/xml_preprocessor.py`),
`.txt` — детектором ASCII/Markdown-таблиц (`parsers/text_preprocessor.py`).
У `.txt` заголовки по-прежнему распознаёт `header_promoter` (см. п. выше).

Проверено на `input/`: `gost_report.html` / `.md` / `.xml` / `.txt` дают
**9 таблиц, 0 orphan** (для `.html`/`.md`/`.xml` количество заголовков
совпадает с авторским — 28 / 29 / 23).

Диагностика:

- `python -m rag_parser.scripts.debug_html_tables input/gost_report.html` — привязка по маркерам;
- `python -m rag_parser.scripts.debug_table_duplication` — все таблицы с родительским разделом и индексом, по всем пяти форматам сразу.

### 4. Координаты текста за границами рендера (баг dedoc 2.8)

`PdfminerExtractor` пересчитывает координаты текста из единиц PDF в пиксели
рендера по `mediabox`. На части страниц (альбомная ориентация, обрезка) они
выходят **за границы изображения**, срез изображения становится пустым, и
`cv2.inRange` роняет весь разбор PDF — **хотя текстовый слой в документе
есть**.

Обход — `parsers/pdf_bbox_guard.py`: bbox обрезается по границам изображения,
пустой срез получает нейтральный цвет. Затронут один приватный метод dedoc
и только для PDF. Проверено на `пдф_таблица.pdf` и `hard_pdf.pdf`
(249 страниц) — без защиты оба падают.

### 5. Скан-PDF без текстового слоя

OCR запрещён ограничениями, поэтому такой документ отклоняется: **HTTP 422**,
`X-Error-Type: ocr_disabled`. Это осознанный отказ, а не сбой разбора
(для сбоев остаётся 400). Тип ошибки — `OcrDisabledError`.

### 6. PDF: нативный ридер теряет структуру, конвертер — часть текста

PDF разбирается **маршрутом через `pdf2docx` → DOCX** (`PDF_VIA_DOCX=true` по
умолчанию, см. `core/config.py`). Выбор сделан измерением на
`input/gost_report.pdf` (`scripts/compare_all_formats.py`):

```
                            нативный PDF    PDF -> DOCX    эталонный DOCX
заголовков                            218            38                 42
таблиц                                  0             9                  9
orphan-таблиц                           0             1                  0
чанков                                732           250                193
```

Нативный `PdfTxtlayerReader` без текстового слоя таблиц не даёт вовсе, а
`header_promoter` повышает числа в ячейках («1000», «700») в заголовки — 218
«заголовков» вместо 42 и ни одной таблицы. Маршрут через конвертер сохраняет
и структуру, и все 9 таблиц, поэтому он и включён по умолчанию; отключить его
можно флагом `PDF_VIA_DOCX=false`.

Чем платим (ограничения конвертера, а не нашего кода):

- теряется часть текста (66 текстовых блоков → 24) и названия приложений,
  часть титульного блока;
- слова склеиваются без пробелов («программнымспособом») — из этого идут
  отличия текстов чанков;
- одна строка оглавления теряет маркер номера страницы и превращается в
  заголовок, поэтому `toc_suppressed` = 17 вместо 19;
- таблица, «уехавшая» на границу страницы, дробится: куски из одной строки
  шапки отбрасываются на входе (`dedoc_tree.drop_header_only_tables`,
  поэтому таблиц 9, а не 10), а хвост без шапки остаётся единственной
  orphan-таблицей.

**Вина конвертера, а не dedoc.** Исходный `gost_report.docx` разбирается без
единого смещения, то есть порядок чтения `DocxReader` соблюдает корректно.
`pdf2docx` восстанавливает таблицы приблизительно — раскладывает их в
floating-текстовые блоки по эвристическим координатам, отсюда и «плавающие»
объекты из гипотезы ТЗ.

> **Ограничение:** позиционная целостность таблиц при конвертации
> PDF → DOCX не гарантируется; для PDF критерий «идентичен эталону» из ТЗ не
> выполняется (замер: `scripts/compare_all_formats.py --format gost_report.pdf`).
> Маршрутный обход (табличный маркерный маршрут по переписанному XML
> конвертированного DOCX) не применяем: он не вернул бы утраченный текст, ради
> которого маршрут вообще включают.

## Отклонения от ТЗ

1. **Установка dedoc через `--no-deps`.** dedoc 2.8 — пакет 2023 года с
   жёсткими пинами, которые **несовместимы** с современным стеком:
   `starlette<=0.27.0` против `fastapi>=0.104` (`starlette>=0.37`),
   `scipy<=1.11.2`, `python-docx==0.8.11`, `scikit-image<=0.21.0`. Пересечение
   требований пусто, поэтому обычный `pip install dedoc` завершается
   `ResolutionImpossible`. Мы импортируем только `DedocManager`; модули,
   которые эти пины защищают (`dedoc.api` со starlette, OCR-ридеры со
   scikit-image), сервис не загружает. Проверено: `dedoc.api` — единственное
   место, где dedoc импортирует starlette.

   Отдельно: у `scikit-image<=0.21.0` **нет wheels для Python 3.12** (сборка
   из исходников падает на meson) — поэтому dedoc ставится с `--no-deps`.

   `requirements.txt` содержит жёсткие пины рабочих версий; `constraints.txt`
   фиксирует верхние границы, а `docling` — точный пин `2.143.1`.

2. **Python 3.12.14 — единственное окружение.** Рабочее окружение собрано на
   3.12: dedoc 2.8 с ним работает, тесты `rag_parser` — 1805 passed (3
   pre-existing падения parity). Отдельного venv на 3.10 больше нет: Docling,
   EasyOCR и img2pdf установлены в то же окружение 3.12, `dedoc` ставится с
   `--no-deps` в обход несовместимых пинов.

3. **Скоринг «Раздел N» = +4 вместо +3.** ТЗ задаёт `+3` за regex нумерации
   для всех случаев. Фактически явный «Раздел N» даёт **+4**, остальная
   нумерация — +3 как в ТЗ. Причина (эмпирически, на годовом отчёте): длинные
   титулы вида «Раздел 5. Отчёт о … по приоритетным …» при +3 не добирали
   порог 4.0, и их секции (вместе с таблицами) приписывались **предыдущему**
   разделу — то есть ошибался `parent_id`, а это ключ Child-Parent выдачи.
   Проверено на `gost_report.docx`: с +4 все 46 разделов с заголовками
   получают корректного родителя.

4. **Orphan-таблицы для xlsx/xls/csv/html.** Позиционная целостность таблиц
   обеспечивается через `TableAnnotation`: для `.docx/.doc/.odt/.rtf` dedoc
   вешает аннотацию на абзац перед таблицей, и таблица остаётся на месте.
   Для `xlsx/xls/csv/html` dedoc **не выдаёт якорей вовсе** (проверено на
   `report_long.xlsx`: 1 таблица, 0 аннотаций), поэтому такие таблицы
   добавляются в конец с warning и счётчиком `metadata.orphan_tables`.
   Синтез якорей по эвристике сознательно не делаем: он давал бы ложные
   привязки (а значит, неверные `parent_id`). Это поведение самого dedoc —
   его `json2md` поступает так же. Порядок таблиц между собой (лист `i` ↔
   таблица `i`) при этом сохраняется. Подробно — «Известные ограничения и
   обходные пути», п. 3.

5. **`DedocManager` с урезанным `manager_config`** (а не дефолтным): дефолт
   поднимает `PdfImageReader` (torchvision, OCR) — запрещено ограничениями.
   Включены только Docx/Excel/Txt/Csv/Html-ридеры и PDF-ридеры текстового слоя;
   выбор ридера по расширению — внутри `ReaderComposition`.
6. **CSV/TSV читаются dedoc нативно** (`CSVReader`), конвертация в txt не
   понадобилась. Но: `delimiter` (автодетект/таб) и `encoding=utf-8`
   передаются явно — детектор dedoc (charset_normalizer) на короткой кириллице
   ошибается (`utf_16_be`, кракозябры).
7. **PDF-таблицы без Java/tesseract — текстом** (см. «Форматы»).
8. **`ParseResult.tree` внутри сервиса — полное дерево**, превью (30 символов)
   строит слой API/UI последним шагом — иначе чанкинг работал бы по
   обрезанному тексту.
9. **Защита bbox для PDF** (`parsers/pdf_bbox_guard.py`) — обход бага dedoc
   2.8: `PdfminerExtractor` пересчитывает координаты текста в пиксели рендера
   по `mediabox`, и на части страниц (landscape, обрезка) они выходят за
   границы изображения. Срез `image[y0:y1, x0:x1]` становится пустым, и
   `cv2.inRange` роняет весь разбор (`error: (-215:Assertion failed)
!_src.empty()`), **хотя текстовый слой в документе есть**. Защита обрезает
   bbox по границам изображения; пустой срез получает нейтральный цвет
   (`ColorAnnotation` — сугубо косметическая аннотация, в структуру и чанки
   не попадает). Затрагивает один приватный метод dedoc и только для PDF.
   Проверено на `пдф_таблица.pdf` и `hard_pdf.pdf` (249 страниц) — без
   защиты оба падают.
10. Тесты API ходят через `fastapi.testclient.TestClient`; `performance`-тест
    PDF ослаблен до 60 c (реальный парсинг dedoc тяжелее плоских конвертеров).
11. `xlwt` добавлен только для генерации `.xls`-фикстур.
12. Хранилище результатов — в памяти (`DocumentStore`, LRU-64), ошибки
    валидации запроса — 400, неподдерживаемые форматы и PDF-скан — 422.
13. **Ребилд иерархии после промоции** (вне ТЗ, по итогам e2e на реальном
    годовом отчёте): dedoc вкладывает контент в поддерево list-узлов
    (автонумерация Word → префиксы `N)`), а стековая сборка без ребилда
    никогда не выносит промоутнутый заголовок из чужой вложенности —
    «Раздел 2» погребается под пунктом «3)». Поэтому дерево сплющивается
    и пересобирается по уровням (lift), `N)`-пункты подавляются в
    «Раздел N»-документах, TOC-серии (≥5) не промоутятся. Проверено на
    годовом отчёте: 24 заголовка, 0 крошек с `N)`, 0 крошек с двумя
    «Раздел N».
14. **Привязка таблиц по `TableAnnotation`** (в dedoc 2.8 нет
    `paragraph_node_id` — проверено grep по пакету): таблицы вставляются
    первым ребёнком якоря после промоции; порядок сверен с нативным
    `json2md` (у него те же правила: inline по аннотации, остаток в конец).
