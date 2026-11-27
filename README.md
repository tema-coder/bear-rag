<p align="center">
  <img src="./docs/assets/banner.svg" alt="BEAR RAG — end-to-end RAG platform" width="100%">
</p>

<h1 align="center">BEAR RAG</h1>

<p align="center">
  <b>End-to-end RAG-платформа</b>: документ → парсинг → чанкинг → гибридный поиск → выдача.<br>
  Production-срез на FastAPI, интерактивный стенд на Streamlit и офлайн-бенчмарк retrieval-качества.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python_3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/Qdrant-DC244C?style=for-the-badge&logo=qdrant&logoColor=white" alt="Qdrant">
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white" alt="Docker">
</p>
<p align="center">
  <img src="https://img.shields.io/badge/tests-2_300+-0F766E?style=for-the-badge&logo=pytest&logoColor=white" alt="2300+ tests">
  <img src="https://img.shields.io/badge/MVP_0.1-release_candidate-7C3AED?style=for-the-badge" alt="MVP 0.1">
  <img src="https://img.shields.io/badge/formats-17-0891B2?style=for-the-badge" alt="17 formats">
</p>

<p align="center">
  <a href="#быстрый-старт">Быстрый старт</a> ·
  <a href="#архитектура">Архитектура</a> ·
  <a href="#тесты">Тесты</a> ·
  <a href="#документация">Документация</a>
</p>

> **Статус: MVP 0.1 — release candidate.** Архитектура, API, worker, миграции,
> security-гейт и стенд готовы; 433 теста `bear` + 135 тестов `stand` зелёные.
> Для боевого запуска остаётся эксплуатационная приёмка на живом контуре —
> чек-лист в [runbook](docs/RUNBOOK.md#готовность-к-релизу).

---

## Что это

BEAR RAG принимает документ, разбирает его с сохранением структуры, режет на
чанки и строит гибридный индекс в Qdrant. Поиск объединяет dense- и
sparse-ветки через RRF, при необходимости подключает реранкер и разворачивает
родительские секции — чтобы в выдачу попадали связные фрагменты, а не обрывки.

В репозитории три рабочих контура:

- **`bear/`** — production-срез: FastAPI, worker, PostgreSQL, MinIO, Redis, Qdrant, Alembic.
- **`stand/`** — Streamlit-стенд для диагностики: загрузка, чанкинг, индекс, retrieval-чат, прогоны.
- **`eval/`** — офлайн-бенчмарк retrieval на MIRACL RU, RuBQ 2.0 и MILCO.

![Стенд BEAR RAG: диагностика гибридного поиска](docs/assets/screens/stand-chat.png)

<p align="center">
  <sub>Стенд: ветки dense/sparse, RRF, кандидаты реранка, top-k детей, родители и тайминги.</sub>
</p>

## Возможности

| | Что внутри |
|:--|:--|
| **Парсинг** | 17 расширений: PDF, DOCX, DOC, ODT, RTF, XLSX, XLS, CSV, TSV, HTML, TXT, XML, MD, PNG, JPG, JPEG. Таблицы, объединённые ячейки, breadcrumb, метаданные. |
| **Чанкинг** | Стратегии `none` / `token` / `fixed` / `sentence` / `recursive` / `semantic`. Таблицы — отдельным чанкером: строка + заголовок, два представления (Markdown и natural language). |
| **Гибридный поиск** | Dense + sparse параллельно → RRF (`K=60`) → rerank → parent-child → дедупликация. ACL-фильтр применяется до чтения данных. |
| **Индексация** | Qdrant с named vectors `dense` + `sparse`, payload-индексы, идемпотентная `ensure_collection`, `config_hash` в имени коллекции. |
| **API и worker** | `POST /documents` → Redis Stream → worker → parse → chunk → embed → Qdrant. Retry, DLQ, идемпотентность, presigned URL для оригинала. |
| **Стенд** | Шесть страниц: Home, Upload, Chunking, Index, Chat, Runs. Видны `text` vs `text_for_embedding`, таблицы, дерево, статистика и экспорт прогонов. |
| **Eval** | Корпуса MIRACL RU, RuBQ 2.0, MILCO; метрики retrieval, ablation-эксперименты и отчёты. |
| **Security** | OIDC/dev-auth, роли `USER` / `SPACE_ADMIN` / `SYSTEM_ADMIN`, `SecretStr`, presigned TTL ≤ 900 с, security-гейт перед PR. |

## Архитектура

```mermaid
flowchart LR
    C["Клиент"] -->|upload / search| API["FastAPI"]
    API --> PG[("PostgreSQL")]
    API --> S3[("MinIO / S3")]
    API --> R[("Redis Streams")]
    R --> W["Worker"]
    W --> P["Парсинг<br/>Dedoc · Docling"]
    P --> CH["Чанкинг<br/>text · tables · parent-child"]
    CH --> E["Dense + sparse<br/>эмбеддинги"]
    E --> Q[("Qdrant")]
    API -->|гибридный поиск| Q
    Q --> RR["RRF + rerank"]
    RR --> API
    S["Streamlit-стенд"] -.-> P
    S -.-> CH
    S -.-> Q
```

Подробно — [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): этапы пайплайна,
границы слоёв, соответствие схеме классов и конфигурация.

## Быстрый старт

### Стенд на stub-моделях

```bash
git clone git@github.com:tema-coder/RAG_VERSION_1.git
cd RAG_VERSION_1
python3.12 -m venv .venv
source .venv/bin/activate

python -m pip install -r rag_parser/requirements.txt -c rag_parser/constraints.txt
python -m pip install -r bear/requirements.txt

deploy/scripts/qdrant.sh up
BEAR_DENSE_MODEL_ID=stub BEAR_SPARSE_MODEL_ID=lexical streamlit run stand/app.py
```

Откройте `http://localhost:8501`, загрузите документ на **Upload**, проверьте
чанки на **Chunking**, постройте индекс на **Index** и задайте запрос на **Chat**.
На странице **Chat** снимите галочку «Реранк»: stub- и lexical-модели не
используют реранкер.

### Полный ML-стек

```bash
deploy/scripts/setup-embeddings.sh install --python "$(command -v python)"
python -m stand.scripts.reset_state --hf-report
streamlit run stand/app.py
```

### Production-срез

```bash
cp deploy/bear/.env.example deploy/bear/.env
docker compose -f deploy/bear/docker-compose.yml up -d

set -a; . deploy/bear/.env; set +a
python -m alembic upgrade head
python -m bear.scripts.bootstrap

python -m uvicorn bear.presentation.api:create_app --factory --host 127.0.0.1 --port 8080
python -m bear.worker
```

Проверка: `curl -s http://127.0.0.1:8080/healthz`. Полная инструкция —
[docs/RUNBOOK.md](docs/RUNBOOK.md).

## Структура репозитория

| Каталог | Роль |
|:--|:--|
| `bear/` | Production-срез: домен, порты, use cases, адаптеры PostgreSQL/MinIO/Redis/Qdrant/Infinity, FastAPI, worker, Alembic |
| `stand/` | Интерактивный Streamlit-стенд: конфигурация, загрузка, чанкинг, индекс, retrieval-чат, прогоны |
| `rag_parser/` | Библиотека парсинга и чанкинга: Dedoc/Docling, таблицы, breadcrumb, parent-child, локальные dense/sparse/rerank-модели |
| `eval/` | Офлайн-бенчмарк retrieval-качества: MIRACL RU, RuBQ 2.0, MILCO |
| `deploy/` | Compose для Qdrant и полного стека BEAR, скрипты установки ML-стека |
| `configs/` | Единственный источник моделей — `models.yaml` |
| `docs/` | Архитектура, runbook, baseline, замеры и eval-отчёты |

## Тесты

Запускайте по каталогам: в `temp/` лежат сторонние скрипты, которые pytest
иначе попытается собрать.

| Проверка | Команда | Результат |
|:--|:--|:--|
| `bear`, unit/contract | `python -m pytest bear/tests -m "not integration" -q` | 433 passed, 1 skipped |
| `stand` | `python -m pytest stand/tests -q` | 135 passed |
| smoke на stub-моделях | `python -m pytest bear/tests stand/tests -m stand_smoke -q` | 20 passed, 1 skipped |
| `rag_parser` | `python -m pytest rag_parser/tests -m "not integration" -q` | 1805 passed, 3 known failures |

Три падения `rag_parser` — предсуществующие и не связаны с MVP 0.1:
`test_format_parity[gost_report.pdf]` (Docling извлекает 10 таблиц вместо 9).
Детали — в [runbook](docs/RUNBOOK.md#тесты).

## Документация

| Документ | Что внутри |
|:--|:--|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Компоненты, пайплайн, слои, контракты, конфигурация |
| [docs/RUNBOOK.md](docs/RUNBOOK.md) | Установка, стенд, production-срез, тесты, security, troubleshooting |
| [docs/specs/bear-stand-runbook.md](docs/specs/bear-stand-runbook.md) | Полный runbook: каждый шаг, числа, FAQ |
| [docs/specs/bear-stand-baseline.md](docs/specs/bear-stand-baseline.md) | Baseline окружения и Qdrant |
| [docs/specs/bear-stand-measurements.md](docs/specs/bear-stand-measurements.md) | Шаблон замеров после приёмки |
| [docs/eval/](docs/eval) | Отчёты по retrieval-бенчмаркам |
| [rag_parser/GUIDE.md](rag_parser/GUIDE.md) | Руководство по парсеру, чанкеру и векторному контуру |
| [deploy/qdrant/GUIDE.md](deploy/qdrant/GUIDE.md) | Локальный Qdrant: запуск, ключи, loopback, compose |
| [deploy/bear/.env.example](deploy/bear/.env.example) | Все переменные окружения с плейсхолдерами |

## Модели и лицензии

- Веса моделей не входят в репозиторий: скачиваются из Hugging Face или берутся
  из локальных каталогов, список — в `configs/models.yaml`.
- MILCO-снапшоты не имеют явной лицензии и помечены как `evaluation-only`.
- `trust_remote_code` разрешён только для `local_path` и проверяется по
  `remote_code_sha256`.
- Вендоренный BPE-файл `tiktoken` (`cl100k_base`) закоммичен для работы без
  сети; происхождение и sha256 описаны в `rag_parser/chunkers/data/tiktoken/`.

---

<p align="center">
  <a href="https://github.com/tema-coder">Профиль</a> ·
  <a href="https://github.com/tema-coder/commercial-products">Commercial Products</a> ·
  <a href="https://www.kaggle.com/nemo7zol7">Kaggle</a>
</p>
