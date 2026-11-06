# coder-S5-T1: runbook, README, handoff

- **ID:** S5-T1
- **Итерация:** S5
- **Роль:** coder
- **Статус:** done
- **Ветка:** `feat/bear-stand/S5-T1`
- **Зависимости:** S4-T4
- **REQ:** REQ-D3, REQ-D6
- **Контекст:** пользователь просил подробную инструкцию «как работает каждый шаг».

### Что сделать

1. `docs/specs/bear-stand-runbook.md` — финальная версия: prerequisites, установка, запуск Qdrant/стенда/bear, каждый шаг, каждый скор, смена модели, добавление модели, очистка, troubleshooting, FAQ.
2. `bear/README.md`, `stand/README.md` — краткие инструкции + ссылка на runbook.
3. `deploy/bear/.env.example` — все `BEAR_*` без значений секретов.
4. `docs/specs/bear-stand-measurements.md` — шаблон отчёта замеров; заполнить после acceptance.
5. Проверить все команды из runbook в чистом окружении; зафиксировать вывод.
6. Handoff-блок в task-файле (≤10 строк).

### AC

1. Новый инженер проходит runbook без вопросов.
2. Все команды копируются и работают.
3. `.env.example` не содержит секретов.
4. Runbook объясняет: `config_hash`, `text_for_embedding`, RRF, rerank score, parent_kind, dedupe, `include_diagnostics`, cleanup.
5. Ссылки на ADR/ТЗ корректны.

### Ожидаемый результат

Runbook + README + `.env.example` + шаблон замеров.

---

## Отчёт

**Статус:** done · 2026-11-06
**Ветка:** `feat/bear-stand/S5-T1`

### Что сделано

- `docs/specs/bear-stand-runbook.md` переписан в финальную версию: prerequisites,
  установка (корневого `requirements.txt` нет — команды исправлены на
  `rag_parser/requirements.txt` + `setup-embeddings.sh` + `bear/requirements.txt`),
  запуск Qdrant/стенда/bear (stand/dev/prod), каждый шаг и каждый скор,
  смена модели, добавление модели, очистка, troubleshooting, FAQ, security,
  verification log, handoff checklist, ссылки на ADR/ТЗ.
- Исправлены расхождения документации с кодом:
  - `alembic.ini` находится в корне, а не в `bear/infrastructure/...`;
  - bootstrap не принимает `--tenant/--space/--user`, имена задаются
    `BEAR_BOOTSTRAP_*`;
  - `reset_state --apply` требует `--yes` (или TTY-подтверждение);
  - `uvicorn`-бинарник в venv имеет чужой shebang → `python -m uvicorn`;
  - env-переменные поиска: `BEAR_TOP_K`, `BEAR_PREFETCH`,
    `BEAR_RERANK_CANDIDATES`, `BEAR_RRF_K` (а не `BEAR_SEARCH_*`);
  - `PARENT_MAX_CHARS` — константа кода (6000), не env;
  - `pydantic-settings` не читает `.env` автоматически → `set -a; . file; set +a`;
  - pytest из корня собирает `temp/*_test.py` → команды по каталогам.
- `bear/README.md`, `stand/README.md` — краткие инструкции и ссылка на runbook.
- `deploy/bear/.env.example` — все `BEAR_*` (settings, worker, compose,
  integration) с плейсхолдерами, без реальных секретов; проверена загрузка
  через `set -a; . deploy/bear/.env.example` и `BearSettings()`.
- `docs/specs/bear-stand-measurements.md` — шаблон: metadata, матрица 17
  расширений (parse/chunk/embed/index/search p50/p95), cold/warm модели,
  RSS/VRAM, размеры коллекций, scale, воспроизводимость, наблюдения.

### Изменённые файлы

- `docs/specs/bear-stand-runbook.md`
- `docs/specs/bear-stand-measurements.md` (новый)
- `bear/README.md` (новый)
- `stand/README.md` (новый)
- `deploy/bear/.env.example`
- `specs/tasks/coder-S5-T1-runbook-and-handoff.md` (статус/отчёт/handoff)

### Тесты / проверки

Код не менялся; unit-тесты не добавлялись. Проверены ключевые команды
(фактический вывод — раздел 20 runbook):

| Команда | Результат |
|---|---|
| `python -m stand.scripts.reset_state --dry-run` | exit 0; 8 коллекций, 39 358 точек, ничего не удалено |
| `python -m stand.scripts.reset_state --hf-report` | exit 0; 2 MILCO-каталога, 17 HF-моделей |
| `python -m alembic upgrade head --sql` | exit 0; SQL до `0003`, `COMMIT` |
| `python -m bear.scripts.bootstrap` | exit 0; `space_id`, `config_hash`, `collection` напечатаны |
| `python -m pytest bear/tests -m "not integration" -q` | 397 passed, 1 skipped, 6 deselected |
| `python -m pytest stand/tests -q` | 113 passed |
| `python -m pytest bear/tests stand/tests -m stand_smoke -q` | 20 passed, 1 skipped, 496 deselected |
| `python -m stand.scripts.acceptance --only .md --stub-models` | exit 0; `ok=1`, отчёт создан |
| `python -m uvicorn bear.presentation.api:create_app --factory` | старт/стоп без ошибок |
| `streamlit run stand/app.py --server.headless true` | старт без ошибок |
| `python -m bear.worker` | старт/остановка без ошибок |
| `python -m stand.scripts.reset_state --apply --yes --prefix rag_nonexistent_prefix_` | exit 0; `deleted_collections=0`, ничего не удалено |
| `deploy/scripts/qdrant.sh status` | Qdrant жив; `collection_not_found` для `rag_dev` (exit 3) |
| `deploy/scripts/setup-embeddings.sh --check-only` | exit 0; numpy 1.26.4, ML-стек импортируется |
| `docker compose -f deploy/bear/docker-compose.yml config --quiet` | exit 0 |

Coverage: не применимо (docs-only задача, код не менялся).

### Блокеры / известные ограничения

- `docling` не установлен → PDF/PNG/JPG в acceptance будут `degraded`.
- `uvicorn`-бинарник в venv сломан (чужой shebang); runbook использует
  `python -m uvicorn`.
- В `temp/` есть посторонние `*_test.py`; pytest из корня падает на collection.
- `bootstrap` в `stand`/`dev` использует in-memory репозитории: данные не
  переживают процесс. Persistent bootstrap — только `BEAR_PROFILE=prod`.
- `injection-suspect`: не обнаружено.

---

## Handoff

Сделано: runbook (финальный), README для `bear/` и `stand/`, полный
`.env.example`, шаблон замеров, отчёт в task-файле.
Проверено: reset_state dry-run/hf-report, alembic SQL, bootstrap, 3 набора
pytest, acceptance stub, uvicorn, streamlit, qdrant status, compose config.
Осталось: заполнить `bear-stand-measurements.md` фактическими числами после
acceptance (S5-T2).
Блокеры: `docling` не установлен (PDF degraded); `uvicorn`-бинарник в venv
сломан — использовать `python -m uvicorn`.
Следующий шаг: tester S5-T2 — acceptance + security gate.
