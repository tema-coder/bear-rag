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

`--env-file` нужен только для интерполяции `${…}` в compose-файле (I3-T3c):
compose-файл **не объявляет env-файлов** (блока `env_file` нет), поэтому в
окружение контейнера попадает только `QDRANT__SERVICE__API_KEY` из блока
`environment:`. Без флага интерполяция берёт окружение шелла и `${…:-}`-дефолты,
и контейнер поднимется **без аутентификации** (security-I3-T3, L-01).
`qdrant.sh` добавляет флаг автоматически, если файл существует
(переопределяется через `ENV_FILE`); при отсутствии файла флаг опускается.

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
   pydantic `Settings`, и его же `qdrant.sh` подставляет в compose через
   `--env-file` (только интерполяция, см. ниже);
3. `deploy/qdrant/.env` — локальный оверрайд, учитывается `qdrant.sh check`
   при определении состояния ключа.

Сервис **не** объявляет env-файлов (блока `env_file` нет, I3-T3c): раньше
`env_file: ../../.env` пробрасывал в контейнер Qdrant **весь** корневой `.env`,
включая чужие токены — они были видны в `docker compose config`. Сейчас
переменные корневого `.env` используются только для интерполяции `${…}` через
флаг `--env-file` в `qdrant.sh` и в контейнер не передаются. Compose валиден и
без `.env` (CI, чистый клон): работают `${…:-}`-дефолты — loopback и пустой ключ.

Если стенду нужны дополнительные переменные внутри контейнера, добавьте их
явно в блок `environment:` сервиса (по одному имени), а не через env-файл.

## `docker compose config` печатает секреты (I-03)

`config` рендерит `QDRANT__SERVICE__API_KEY` **в открытом виде** — это
поведение compose, а не утечка кода. Поэтому:

* **не запускать `docker compose config` с реальным ключом** в CI, на общих
  стендах и в чатах/логах/issues — флаг `--env-file` подставит ключ в вывод;
* вывод `config` не коммитить;
* для проверки рендеринга использовать фейковый ключ
  (`QDRANT_API_KEY=test-key docker compose ... config`) или временный env-файл.

## Проверка без Docker и сети

```bash
pytest -q rag_parser/tests/test_qdrant_compose.py rag_parser/tests/test_qdrant_healthcheck.py
```

Compose-тесты, требующие CLI, автоматически пропускаются, если `docker` нет;
`up`/`pull` в тестах не выполняются.
