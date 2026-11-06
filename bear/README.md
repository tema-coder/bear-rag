# bear — прод-срез BEAR

`bear/` — async Clean Architecture для загрузки, обработки и поиска документов:
`domain` → `application` → `infrastructure`; `presentation` (FastAPI) и
`worker` — точки входа. Пакет не импортирует `streamlit` и `eval/`.

Полная инструкция: [`docs/specs/bear-stand-runbook.md`](../docs/specs/bear-stand-runbook.md).

## Быстрый старт

```bash
cd /home/artemi/project/RAG/RAG_VERSION_1
source /home/artemi/project/RAG/.venv/bin/activate

# зависимости (корневого requirements.txt нет)
python -m pip install -r rag_parser/requirements.txt -c rag_parser/constraints.txt
deploy/scripts/setup-embeddings.sh install --python "$(command -v python)"
python -m pip install -r bear/requirements.txt

# окружение: только плейсхолдеры, реальные секреты — локально
cp deploy/bear/.env.example deploy/bear/.env
set -a
. deploy/bear/.env
set +a
```

## Профили

| `BEAR_PROFILE` | Хранилища | Когда использовать |
|---|---|---|
| `stand` | память + Qdrant | стенд, smoke |
| `dev` | in-memory + Qdrant | unit/API-прогоны без PG/MinIO/Redis |
| `prod` | PostgreSQL + MinIO + Redis + Qdrant + Infinity | приёмка и прод |

Неизвестный профиль или неполный prod-конфиг дают `ConfigurationError` до
сетевых вызовов; «тихого» fallback нет.

## PostgreSQL, API, worker

```bash
docker compose -f deploy/bear/docker-compose.yml up -d

python -m alembic upgrade head
# проверка SQL без БД:
python -m alembic upgrade head --sql

# bootstrap читает имена из BEAR_BOOTSTRAP_*, CLI-флагов --tenant/--space нет
set -a
. deploy/bear/.env
set +a
export BEAR_PROFILE=prod
python -m bear.scripts.bootstrap

python -m uvicorn bear.presentation.api:create_app \
  --factory --host 127.0.0.1 --port 8080
python -m bear.worker
```

`bootstrap` идемпотентен и печатает `space_id`, `config_hash`, `collection`.
В профилях `stand`/`dev` репозитории in-memory: данные bootstrap не переживают
процесс. Для persistent bootstrap используйте `BEAR_PROFILE=prod`.

API: `POST /v1/spaces/{space_id}/documents` (multipart `file`, опциональный
`Idempotency-Key`), `POST /v1/spaces/{space_id}/search` (`query`, `top_k`,
`prefetch`, `rerank_candidates`, `use_rerank`, `block_types`,
`include_diagnostics`), `GET/DELETE /v1/documents/{id}`,
`GET /v1/documents/{id}/original`, `GET /v1/models`, `/healthz`, `/readyz`.
`include_diagnostics=true` — только `SPACE_ADMIN`/`SYSTEM_ADMIN`, иначе 403.

## Тесты

```bash
python -m pytest bear/tests -m "not integration" -q
python -m pytest bear/tests -m integration -q     # нужны PG/Qdrant/MinIO/Redis
```

Перед PR обязателен security gate (bandit, pip-audit, gitleaks, grep секретов);
см. `docs/specs/bear-stand-runbook.md`, раздел 16.
