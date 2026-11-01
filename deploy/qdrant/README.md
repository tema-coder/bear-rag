# Qdrant локального стенда (I3-T3)

Минимальный compose для векторного контура: один сервис `qdrant`
(v1.20.0, пин тегом **и** digest), named volume `qdrant_storage`, проверка
живости — с хоста по HTTP (`rag_parser/scripts/qdrant_healthcheck.py`), без
container-level `healthcheck`.

## Запуск

```bash
deploy/scripts/qdrant.sh up        # окружение + compose up + ожидание /healthz + проверка схемы
deploy/scripts/qdrant.sh status    # только health-check, без docker (--json / --quiet)
deploy/scripts/qdrant.sh check     # состояние окружения без docker: ключ set/not set, bind
deploy/scripts/qdrant.sh logs
deploy/scripts/qdrant.sh down      # named volume сохраняется
```

Прямой запуск без скрипта тоже возможен, но **обязательно с корневым `.env`**:

```bash
docker compose --env-file .env -f deploy/qdrant/docker-compose.yml up -d
```

Без `--env-file` интерполяция `${QDRANT_API_KEY}` берёт `.env` из каталога
compose-файла (`deploy/qdrant/`), а не из корня репозитория, и контейнер
поднимется **без аутентификации** (security-I3-T3, L-01). `qdrant.sh` добавляет
флаг автоматически (переопределяется через `ENV_FILE`).

## Порты: только loopback (security-I3-T3, M-01)

```yaml
ports:
  - "${QDRANT_HOST_BIND:-127.0.0.1}:6333:6333"   # REST/HTTP
  - "${QDRANT_HOST_BIND:-127.0.0.1}:6334:6334"   # gRPC
```

По умолчанию стенд слушает `127.0.0.1`. Qdrant без ключа отдаёт все коллекции,
а payload содержит `text` документов — публикация на `0.0.0.0` сделала бы
чтение/удаление/запись доступными любому узлу сети.

Внешний доступ — только осознанно и одновременно:

1. `QDRANT_HOST_BIND=0.0.0.0` (в окружении или корневом `.env`);
2. непустой `QDRANT_API_KEY`;
3. TLS-терминация на прокси (сам Qdrant здесь без TLS).

Если bind не loopback, а ключ пуст, `qdrant.sh up|check` печатает
предупреждение на stderr. Значение ключа не печатается никогда — только
`api key: set` / `api key: not set`.

## Ключ и `.env`

`QDRANT_API_KEY` передаётся в контейнер как `QDRANT__SERVICE__API_KEY`.
Источники (первый найденный «непустой» побеждает):

1. окружение шелла (`export QDRANT_API_KEY=...`);
2. корневой `.env` (`ENV_FILE`, по умолчанию `<repo>/.env`) — его читает
   pydantic `Settings` и его же `qdrant.sh` передаёт в compose как `--env-file`;
3. `deploy/qdrant/.env` — локальный оверрайд.

Сервис объявляет `env_file` на оба файла с `required: false`, поэтому compose
валиден и без них (CI, чистый клон), а переменные корневого `.env` попадают в
контейнер как есть.

> **Внимание.** `env_file: ../../.env` пробрасывает в контейнер Qdrant **весь**
> корневой `.env`, включая переменные, к Qdrant не относящиеся. Если там лежат
> чужие секреты, держите для стенда отдельный минимальный файл
> (`deploy/qdrant/.env` только с `QDRANT_*`) — он загружается вторым и
> перекрывает корневой.

## `docker compose config` печатает секреты (I-03)

`config` рендерит `QDRANT__SERVICE__API_KEY` **в открытом виде** — это
поведение compose, а не утечка кода. Поэтому:

* не запускать `docker compose config` с реальным ключом в CI и не публиковать
  его вывод в логах/issues;
* вывод `config` не коммитить;
* для проверки рендеринга использовать фейковый ключ
  (`QDRANT_API_KEY=test-key docker compose ... config`).

## Проверка без Docker и сети

```bash
pytest -q rag_parser/tests/test_qdrant_compose.py rag_parser/tests/test_qdrant_healthcheck.py
```

Compose-тесты, требующие CLI, автоматически пропускаются, если `docker` нет;
`up`/`pull` в тестах не выполняются.
