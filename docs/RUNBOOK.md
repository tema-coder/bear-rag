# Runbook BEAR RAG

Установка, запуск стенда и production-среза, тесты, security-гейт и разбор
типовых проблем.

- [Требования](#требования)
- [Установка](#установка)
- [Стенд](#стенд)
- [Прод-срез `bear/`](#прод-срез-bear)
- [Тесты](#тесты)
- [Security](#security)
- [Готовность к релизу](#готовность-к-релизу)
- [Troubleshooting](#troubleshooting)

---

## Требования

- **Python 3.12** (единственное поддерживаемое окружение; проверено на 3.12.14).
- **Docker + Docker Compose v2** — для Qdrant и полного стека BEAR.
- **LibreOffice** — для `.doc/.odt/.rtf` и конвертации `.xls`.
- **Docling + EasyOCR** — для `.pdf/.png/.jpg/.jpeg`; стоят в том же venv.
- **CUDA/MPS не обязательны**: CPU — базовый режим, GPU — опция (NVIDIA CUDA или Apple MPS).
- **macOS**: Apple Silicon — MPS (`BEAR_MODEL_DEVICE=auto|mps`), Intel — CPU;
  нужны Docker Desktop, LibreOffice, `poppler` и `libmagic` (brew).
- Модели — из `configs/models.yaml`; веса скачиваются/берутся из HF-кэша
  или локальных каталогов. В git весов нет.

Проверенные версии в текущем окружении: `docling 2.143.1`,
`easyocr 1.7.2`, `torch 2.14.1+cu130`, `transformers 5.18.0`,
`streamlit 1.66.1`, `fastapi 0.154.0`, `qdrant-client 1.20.0`,
`sqlalchemy 2.1.8`, `alembic 1.20.1`, `redis 8.1.0`, `minio 7.2.20`,
`chonkie 1.7.0`, `dedoc 2.8`.

Версии выше — для Linux-окружения; на macOS будет обычная torch-сборка с MPS,
а не `+cu130`.

---

## Установка

Все команды — из корня репозитория:

```bash
cd bear-rag
python3.12 -m venv .venv
source .venv/bin/activate

python --version          # ожидается 3.12.x
docker --version
docker compose version
```

Зависимости ставятся по пакетам (корневого `requirements.txt` нет):

```bash
# 1) парсинг + API + Streamlit + тесты
python -m pip install -r rag_parser/requirements.txt -c rag_parser/constraints.txt

# 2) ML-стек: torch, transformers, sentence-transformers, chonkie, qdrant-client
deploy/scripts/setup-embeddings.sh install --python "$(command -v python)"

# 3) persistence и адаптеры BEAR
python -m pip install -r bear/requirements.txt
```

Проверка ML-стека без установки и без сети:

```bash
deploy/scripts/setup-embeddings.sh --check-only --python "$(command -v python)"
```

Окружение: `pydantic-settings` **не** читает `.env` автоматически;
переменные должны быть в окружении процесса. Используйте:

```bash
cp deploy/bear/.env.example deploy/bear/.env
set -a
. deploy/bear/.env
set +a
```

`deploy/bear/.env` — локальный файл, в git не попадает. В нём только
плейсхолдеры `change-me`; реальные секреты задаются локально/в
секрет-менеджере.

---

## Стенд

### 6.1. Поднять Qdrant

```bash
deploy/scripts/qdrant.sh up
PYTHON="$(command -v python)" deploy/scripts/qdrant.sh status
```

Нормальные исходы `status`:

- `status: ok` — Qdrant жив, коллекция найдена;
- `status: collection_not_found` (exit 3) — Qdrant жив, коллекции ещё нет;
  она появится после первой индексации.

Не запускайте одновременно `qdrant.sh up` и полный compose BEAR: оба
занимают порты 6333/6334.

### 6.2. Окружение стенда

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
```

`QDRANT_URL` нужен `stand/scripts/reset_state.py`; стенд читает
`BEAR_QDRANT_URL`. Если Qdrant закрыт ключом, `reset_state` читает
`QDRANT_API_KEY`, стенд — `BEAR_QDRANT_API_KEY`.

### 6.3. Проверить модели

```bash
python -m stand.scripts.reset_state --hf-report
```

Отчёт покажет локальные веса и HF-кэш. Источник истины для стенда — только
`configs/models.yaml`; модель, лежащая в кэше, но отсутствующая в манифесте,
в UI не появится.

### 6.4. Запустить

```bash
streamlit run stand/app.py
```

Откройте URL из вывода (обычно `http://localhost:8501`). Полезные варианты:

```bash
streamlit run stand/app.py --server.port 8501 --server.headless true
BEAR_MODEL_DEVICE=cpu streamlit run stand/app.py
```

`BEAR_MODEL_DEVICE=auto|cpu|cuda|mps` (по умолчанию `auto`). `auto` выбирает
CUDA → MPS (Apple Silicon) → CPU; явные `cpu`/`cuda`/`mps` используются как
есть. Невалидное значение даёт `ConfigurationError` до загрузки моделей.

Проверено на Linux (GTX 1660, 6 ГБ): при `auto` Qwen3-Embedding, OpenSearch
sparse и Qwen3-Reranker загружаются на `cuda`, векторы возвращаются как
CPU-списки. Тексты документов и чанков стенд держит в RAM/`stand/runs/`, а не
в VRAM; в VRAM живут только веса и активации моделей. В `prod` при
`BEAR_EMBEDDING_MODE=infinity`/`BEAR_SPARSE_MODE=infinity` локальные веса не
загружаются вообще — инференс выполняет Infinity.

### 6.5. Страницы

| Страница | Что показывает |
|---|---|
| **Home** | активный run, `run_id`, `config_hash`, коллекция, точки, чанки, модели, статус Qdrant |
| **Upload** | выбор моделей/чанкинга, загрузка файла, разбор, переход к чанкингу |
| **Chunking** | Markdown, таблица чанков (`sequence`, `token_count`, `block_type`, `parent_id`, `parent_kind`, `chunk_order`, `breadcrumb`), `text` vs `text_for_embedding`, таблицы, дерево, метаданные |
| **Index** | `config_hash`, коллекция, число точек, `stats`, распределение `block_type`, индексация/переиндексация/удаление |
| **Chat** | retrieval-only поиск: ветки dense/sparse, RRF, кандидаты реранка, top-k детей, родители, `matched_children`, тайминги |
| **Runs** | список прогонов, открытие, сравнение, экспорт `run.json`/`report.md`, удаление локальных артефактов |

### 6.6. Сценарий проверки

1. **Upload** — выберите dense/sparse/rerank, стратегию и параметры
   чанкинга, загрузите документ, нажмите «Разобрать».
2. **Chunking** — проверьте, что таблицы дают отдельные чанки, breadcrumb
   есть только в `text_for_embedding`, `parent_kind` заполнен.
3. **Index** — нажмите «Индексировать»; `points == len(chunks)`, повторная
   индексация не создаёт дублей.
4. **Chat** — задайте `query`, `top_k=10`, `prefetch=50`,
   `rerank_candidates=20`; включите/выключите реранк; проверьте RRF,
   `delta`, top-k детей и родителей.
5. **Runs** — экспортируйте `run.json` и `report.md`; сравните два прогона.

### 6.7. Смена модели и очистка

Смена dense-модели/чанкинга меняет `config_hash` и коллекцию. Старый run
остаётся на диске и открывается из **Runs**. Для нового индекса нажмите
«Индексировать» ещё раз.

Безопасная очистка:

```bash
# инвентаризация, ничего не удаляет (режим по умолчанию)
python -m stand.scripts.reset_state --dry-run

# удалить только экспериментальные коллекции
python -m stand.scripts.reset_state --apply --yes \
  --prefix rag_eval_ --prefix rag_stand_

# удалить локальные артефакты прогонов
python -m stand.scripts.reset_state --apply --yes --delete-runs

# отчёт по весам/кэшу
python -m stand.scripts.reset_state --hf-report
```

`--apply` требует `--yes` или интерактивного подтверждения. `rag_dev` и
прод-коллекции `rag_<hash>` по умолчанию не трогаются. Модели удаляются
только по `--delete-model` и только для `source: local_path`.

### 6.8. Матрица форматов

```bash
# все форматы (нужны веса/OCR для pdf/png/jpg)
python -m stand.scripts.acceptance --all-formats

# быстрый офлайн-прогон без весов
python -m stand.scripts.acceptance --only .md --stub-models

# только parse+chunk, без индекса/поиска
python -m stand.scripts.acceptance --only .docx --no-index
```

Отчёт: `stand/reports/acceptance-<date>.md` и `.json`. Фиксируются
`extension`, `status` (`ok/degraded/skipped`), причина, `parse_ms`,
`chunk_ms`, `index_ms`, `search_ms`, `search_p95_ms`, `points`, `chunks`,
распределение `block_type`. Итоговые замеры — в
`docs/specs/bear-stand-measurements.md` (шаблон; заполняется после живой
приёмки).

---

### 6.9. macOS (Apple Silicon / Intel)

Стенд и `bear` — обычный Python-код: на macOS работают Python 3.12,
Streamlit, FastAPI, worker, а Qdrant/PostgreSQL/MinIO/Redis поднимаются в
Docker Desktop.

```bash
xcode-select --install
brew install python@3.12
brew install --cask docker libreoffice
brew install poppler libmagic

cd <repo>
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -r rag_parser/requirements.txt -c rag_parser/constraints.txt
deploy/scripts/setup-embeddings.sh install --python "$(command -v python)"
python -m pip install -r bear/requirements.txt
```

На Darwin `setup-embeddings.sh` ставит обычное torch-колесо с MPS, а не
CPU-индекс. Проверка:

```bash
python -c "import torch; print(torch.__version__, torch.backends.mps.is_available())"
```

- **Apple Silicon:** `BEAR_MODEL_DEVICE=auto` → `mps`, если CUDA нет; можно
  явно `BEAR_MODEL_DEVICE=mps`. Если конкретная модель/оператор не поддержана
  MPS, запустите `BEAR_MODEL_DEVICE=cpu`.
- **Intel Mac:** MPS нет, `auto` → `cpu`; модели работают, но медленнее.
- **Docker Desktop for Mac:** Qdrant/PG/MinIO/Redis — в контейнерах, порты
  только loopback; `deploy/scripts/qdrant.sh up` и
  `docker compose -f deploy/bear/docker-compose.yml up -d` работают.
- **PDF/OCR:** `docling`/`easyocr` на Apple Silicon могут требовать нативные
  колёса; при проблемах используйте `--skip-images` в acceptance или
  `degraded`-статус. `.doc/.odt/.rtf` требуют LibreOffice.
- **Проверка:** в этом репозитории macOS-прогон не выполнялся (окружение —
  Linux). Инструкция основана на коде и зависимостях, MPS-путь покрыт
  fake-torch тестами; на реальном Mac прогоните
  `setup-embeddings.sh --check-only` и один прогон стенда.

---

## Прод-срез `bear/`

### 7.1. Инфраструктура

```bash
docker compose -f deploy/bear/docker-compose.yml up -d
docker compose -f deploy/bear/docker-compose.yml ps
```

Поднимаются PostgreSQL 16, MinIO, Redis 7 и Qdrant (через `include`).
Порты по умолчанию — только loopback. Проверка рендера compose без запуска:

```bash
docker compose --project-directory deploy/bear \
  --env-file deploy/bear/.env.example \
  -f deploy/bear/docker-compose.yml config --quiet
```

В `prod` оригиналы документов лежат в MinIO, метаданные/статусы/чанки — в
PostgreSQL, векторы — в Qdrant. В VRAM находятся только веса и активации
моделей; текст документа в виде тензоров на GPU не хранится. Стенд, наоборот,
держит тексты документа/чанков в RAM и `stand/runs/`, а векторы — в Qdrant.

### 7.2. Миграции

```bash
python -m alembic upgrade head
```

Проверка SQL без подключения к БД:

```bash
python -m alembic upgrade head --sql
```

`alembic.ini` лежит в корне; `script_location` указывает на
`bear/infrastructure/persistence/postgresql/migrations`. DSN берётся из
`BEAR_DATABASE_URL` или `-x url=...`.

### 7.3. Bootstrap space

```bash
set -a
. deploy/bear/.env
set +a
export BEAR_PROFILE=prod

python -m bear.scripts.bootstrap
```

Имена задаются переменными `BEAR_BOOTSTRAP_TENANT_NAME`,
`BEAR_BOOTSTRAP_SPACE_NAME`, `BEAR_BOOTSTRAP_USER_SUBJECT`,
`BEAR_BOOTSTRAP_USER_EMAIL`, `BEAR_BOOTSTRAP_USER_DISPLAY_NAME`. Скрипт
идемпотентен и печатает:

```text
space_id=<uuid>
config_hash=<64-hex>
collection=rag_<hash16>
```

В `prod` роль по умолчанию — `SPACE_ADMIN`; `SYSTEM_ADMIN` создаётся только
явно: `BEAR_BOOTSTRAP_ALLOW_SYSTEM_ADMIN=1` или
`python -m bear.scripts.bootstrap --allow-prod-system-admin`.

> В `stand`/`dev` репозитории in-memory: bootstrap проверяет конфиг и
> печатает идентификаторы, но данные не переживают процесс. Для
> persistent bootstrap и реального API используйте `prod`.

### 7.4. API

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

### 7.5. Worker

```bash
python -m bear.worker
```

Worker читает `BEAR_REDIS_STREAM`, выполняет `ProcessDocumentUseCase`,
делает `XACK`; после `BEAR_WORKER_MAX_ATTEMPTS` job уходит в
`BEAR_REDIS_DLQ_STREAM`, документ — `FAILED`.

### 7.6. Поток API

```text
POST /v1/spaces/{space_id}/documents   → 202 {document_id, job_id}
  → Redis Stream ingestion.jobs
  → worker: parse → chunk → embed dense/sparse → Qdrant → READY
POST /v1/spaces/{space_id}/search      → results + diagnostics/timings
GET  /v1/documents/{id}/original       → 302 presigned / stream
DELETE /v1/documents/{id}              → 204
```

Параметры поиска: `query`, `top_k`, `prefetch`, `rerank_candidates`,
`use_rerank`, `block_types`, `include_diagnostics`. `/v1/models` требует
админа.


## Тесты

Запускайте по каталогам, не из корня: в `temp/` лежат сторонние скрипты,
которые pytest иначе попытается собрать.

```bash
# unit/contract без живой инфраструктуры
python -m pytest bear/tests -m "not integration" -q
python -m pytest stand/tests -q

# быстрый smoke стенда на stub-моделях
python -m pytest bear/tests stand/tests -m stand_smoke -q

# integration (нужны PG/Qdrant/MinIO/Redis и веса)
BEAR_QDRANT_INTEGRATION=1 python -m pytest bear/tests -m integration -q
```

**Фактические результаты на 2026-11-12 (ветка `MVP_0.1`):**

| Проверка | Результат |
|---|---|
| `pytest bear/tests -m "not integration"` | **433 passed, 1 skipped, 6 deselected** |
| `pytest stand/tests` | **135 passed** |
| `pytest bear/tests stand/tests -m stand_smoke` | **20 passed, 1 skipped** |
| `pytest bear/tests/persistence` | **9 passed, 1 skipped** |
| `pytest rag_parser/tests -m "not integration"` | **1805 passed, 11 skipped, 3 failed** (pre-existing PDF parity, см. ниже) |
| `ruff check bear stand` | **All checks passed** |
| `alembic upgrade head --sql` | exit 0, ревизии 0001→0003 |
| `docker compose ... config --quiet` | exit 0 |
| `python -m bear.worker` (stand, 8 с) | старт/остановка без ошибок |
| `uvicorn ... create_app` (stand, 10 с) | старт/остановка без ошибок |
| `streamlit run stand/app.py` (stand, 12 с) | старт/остановка без ошибок |

Известные 3 падения `rag_parser` — **предсуществующие** и не связаны с
MVP 0.1: `test_format_parity[gost_report.pdf]` — Docling извлекает 10 таблиц
вместо эталонных 9. Они относятся к точности PDF-парсинга, а не к
архитектуре `bear/`/`stand/`; вынесены в отдельный разбор (обновить эталон
или найти лишнюю таблицу).

`mypy` не является блокирующим гейтом: в проекте остаются pre-existing
ошибки в `rag_parser` и тестовых фикстурах; новые модули проверяются
`ruff` и тестами.

---

## Security

- `.env`, ключи, токены не коммитятся; в git — только
  `deploy/bear/.env.example` с плейсхолдерами.
- `SecretStr` для DSN/паролей/API-ключей; секреты не попадают в `repr`/логи.
- `include_diagnostics` — только `SPACE_ADMIN`/`SYSTEM_ADMIN`.
- Trace не логируется; в логах только счётчики/тайминги.
- `trust_remote_code=true` — только `local_path` + `remote_code_sha256`.
- Presigned URL TTL ≤ 900 с.
- ACL-фильтр (`tenant_id`+`space_id`) — первая строка каждого
  поиска/удаления; неполный scope → `ConfigurationError` до чтения Qdrant.
- Security-гейт перед PR:

```bash
bandit -r bear stand -q
pip-audit -r bear/requirements.txt
gitleaks detect --no-git --source . --redact
grep -RInE "(api[_-]?key|token|secret|password)[[:space:]]*[:=][[:space:]]*['\"][^'\"]+" \
  bear stand deploy --include='*.py' --include='*.yml' --include='*.yaml'
```

**Результат на 2026-11-12:** bandit — 0 High/Critical (Medium: B615
`from_pretrained` без revision в локальных адаптерах и B108/B608 в тестах —
не блокирующие, разобраны в security-отчётах); pip-audit — уязвимостей не
найдено; gitleaks по **tracked**-файлам — 1 известный false positive
(`docs/eval/ac-matrix.md`, идентификатор прогона `Token: 2026...`, не
секрет); grep секретов — 0 совпадений.

---

## Готовность к релизу

### 11.1. Что готово

- **Архитектура:** Clean Architecture, зависимости `Presentation →
  Application → Domain ← Infrastructure`; домен не тянет тяжёлые библиотеки.
- **Функциональность:** upload → Redis Stream → worker → parse → chunk →
  embed dense/sparse → Qdrant → search (RRF + rerank + parent-child) →
  API/выдача; delete/get original; ACL.
- **Persistence:** PostgreSQL-схема и Alembic-миграции; репозитории для
  всех сущностей, включая `StoredObjectRepository` (PG + memory).
- **Адаптеры:** Qdrant, MinIO, Redis Streams/cache, Infinity, локальные
  HF-модели, dev/OIDC-auth, allow-all только stand/dev.
- **Тесты:** 433 bear + 135 stand, smoke 20; contract-тесты портов и
  репозиториев; API 401/403/404/202/200; security-гейт.
- **Эксплуатация:** `docker-compose`, `.env.example`, bootstrap, `/healthz`,
  `/readyz`, graceful shutdown worker, DLQ.
- **Стенд:** сквозной сценарий, диагностика, экспорт, acceptance-матрица,
  безопасная очистка.

### 11.2. Что остаётся для боевого запуска

Это **не дефекты кода**, а условия эксплуатационной приёмки:

1. **Живая приёмка** на PostgreSQL + MinIO + Redis + Qdrant + Infinity
   (или локальных весах): upload → READY, поиск, ACL, delete, readyz.
2. **Матрица всех 17 расширений** с реальными моделями:
   `python -m stand.scripts.acceptance --all-formats`; отчёт и `degraded`
   должны быть зафиксированы.
3. **Замеры** (`docs/specs/bear-stand-measurements.md`): p50/p95 по этапам,
   RSS/VRAM, размеры коллекций; сейчас это шаблон с `TBD`.
4. **Секреты и доступы**: заменить `change-me`, настроить OIDC issuer/audience,
   Qdrant API key, TLS/reverse proxy, loopback bind.
5. **PDF parity**: разобрать 3 pre-existing падения `gost_report.pdf`
   (10 таблиц vs 9) — важно для точности PDF, не для архитектуры.
6. **GPU/CPU-профиль**: на 6-ГБ GPU использовать `minilm-l6-v2`/CPU/без
   реранка; стенд уже умеет выгружать модели и кэшировать граф.

### 11.3. Release checklist

- [x] `ruff check bear stand` — чисто.
- [x] `pytest bear/tests -m "not integration"` — 433 passed.
- [x] `pytest stand/tests` — 135 passed.
- [x] `stand_smoke` — 20 passed.
- [x] `alembic upgrade head --sql` — exit 0.
- [x] `docker compose ... config --quiet` — exit 0.
- [x] security-гейт: 0 High/Critical, pip-audit чист, gitleaks 1 FP.
- [x] API/worker/stand стартуют в stand-профиле.
- [ ] живая приёмка PG/MinIO/Redis/Qdrant/Infinity.
- [ ] `acceptance --all-formats` с реальными весами.
- [ ] заполнены замеры и подписаны `degraded`-причины.
- [ ] секреты заменены, OIDC/TLS/ключи настроены.
- [ ] 3 PDF parity падения разобраны.

**Вердикт:** production-код `bear/` — **release candidate MVP 0.1**:
архитектура, тесты, миграции, API, worker и security-гейт готовы. Боевой
релиз — после закрытия эксплуатационного чек-листа выше; скрытых
архитектурных разрывов со схемой классов нет.

---

## Troubleshooting

| Симптом | Причина | Что делать |
|---|---|---|
| `collection is not created` | не вызван `ensure_collection`/неверное имя | проверить `config_hash`, `BEAR_QDRANT_URL`, коллекцию |
| `dimension mismatch` | модель не соответствует коллекции | новая коллекция (`config_hash`), переиндексация |
| `model is not available` | нет весов/пути | `--hf-report`, проверить манифест и `sha256` |
| Streamlit не видит модели | манифест не найден/битый | `BEAR_MODELS_MANIFEST`, `enabled/available` |
| Пустая выдача | неверный `space_id`/`document_id`, пустой индекс | проверить фильтры и `stats.points` |
| `rerank_ms=0` | `use_rerank=false`/нет реранкера | включить реранк, проверить манифест |
| OOM (`CUDA out of memory`) | несколько моделей/большая dense на 6 ГБ | «Выгрузить модели», `minilm-l6-v2`, отключить rerank, `BEAR_MODEL_DEVICE=cpu` |
| `MPS backend out of memory` / unsupported op | модель/оператор не поддержан Apple MPS | `BEAR_MODEL_DEVICE=cpu`, меньшая dense-модель, отключить rerank |
| 403 diagnostics | нет роли админа | выдать `SPACE_ADMIN`/`SYSTEM_ADMIN` |
| 401/403 в API | нет токена/membership | проверить `Authorization`/`X-User-Id` в dev |
| `readyz` 503 | PG/Redis/MinIO/Qdrant недоступны | `docker compose ps`, логи |
| PDF без текста | скан/OCR недоступен | установить Docling/OCR, проверить `--all-formats` |
| `.doc/.odt/.rtf` не парсятся | нет LibreOffice | установить LibreOffice / `degraded` |
| `uvicorn: bad interpreter` | чужой shebang в venv | `python -m uvicorn ...` |
| `reset_state --apply` ждёт ввод | нет `--yes`/TTY | добавить `--yes` |
| `status: collection_not_found` | коллекции ещё нет | нормально до первой индексации |
| `authentication required` | prod без токена | передать `Authorization`; dev — `X-User-Id` |

Диагностика:

```bash
PYTHON="$(command -v python)" deploy/scripts/qdrant.sh status
docker ps --filter name=qdrant
docker compose -f deploy/bear/docker-compose.yml ps
docker compose -f deploy/bear/docker-compose.yml logs --tail=100 postgres minio redis
```

