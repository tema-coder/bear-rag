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

Прямой запуск без скрипта тоже возможен, но **с явным именем проекта** (и с
`--env-file`, если значения должны прийти из корневого `.env`):

```bash
docker compose --project-name rag_qdrant \
  --env-file .env -f deploy/qdrant/docker-compose.yml up -d
```

Чтобы приложение **действительно** использовало этот контейнер, выставьте
`VECTOR_STORE=qdrant` в корневом `.env` — дефолт `memory` (офлайн/тесты) иначе
держит индекс в памяти процесса, и Qdrant не задействован.

`--project-name rag_qdrant` обязателен: имя проекта задаёт префикс named volume,
и без него compose создаст **другой** volume (`qdrant_qdrant_storage` вместо
`rag_qdrant_qdrant_storage`) — оператор увидит «пустой» Qdrant (проверено
рендером, D-02).

`--env-file` нужен только для интерполяции `${…}` в compose-файле (I3-T3c):
compose-файл **не объявляет env-файлов** (блока `env_file` нет), поэтому в
окружение контейнера попадает только `QDRANT__SERVICE__API_KEY` из блока
`environment:`. Без флага интерполяция берёт окружение шелла и `${…:-}`-дефолты,
и контейнер поднимется **без аутентификации** (security-I3-T3, L-01).
`qdrant.sh` добавляет флаги автоматически, если файлы существуют
(переопределяются через `ENV_FILE` / `OVERRIDE_ENV_FILE`); при отсутствии файла
флаг опускается. Если нужен локальный оверрайд, добавьте второй флаг — в
compose при совпадении имён побеждает **последний** файл:

```bash
docker compose --project-name rag_qdrant \
  --env-file .env --env-file deploy/qdrant/.env \
  -f deploy/qdrant/docker-compose.yml up -d
```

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

1. `QDRANT_HOST_BIND=0.0.0.0` (в окружении, корневом `.env` или
   `deploy/qdrant/.env`);
2. непустой `QDRANT_API_KEY`;
3. TLS-терминация на прокси (сам Qdrant здесь без TLS).

Если bind не loopback, а ключ пуст, `qdrant.sh up|check` печатает
предупреждение на stderr. Значение ключа не печатается никогда — только
`api key: set` / `api key: not set`.

## Ключ и `.env`

`QDRANT_API_KEY` передаётся в контейнер как `QDRANT__SERVICE__API_KEY` по
вложенному дефолту compose:

```yaml
QDRANT__SERVICE__API_KEY: ${QDRANT__SERVICE__API_KEY:-${QDRANT_API_KEY:-}}
```

Поэтому приоритет источников такой (D-01; `qdrant.sh check` считает ровно так
же, как рендерит compose):

1. имя `QDRANT__SERVICE__API_KEY` важнее короткого `QDRANT_API_KEY`: короткое
   читается только если полное имя пусто;
2. для каждого имени: окружение шелла → `deploy/qdrant/.env` (локальный
   оверрайд, передаётся **вторым** `--env-file`, поэтому перекрывает корневой)
   → корневой `.env` (`ENV_FILE`, по умолчанию `<repo>/.env`). Заданная в
   шелле переменная перекрывает файлы даже пустым значением: compose проверяет
   наличие имени, а не непустоту;
3. пусто во всех источниках = локальный режим без аутентификации.

`check` печатает только `api key: set` / `api key: not set`, а источники —
строками `env file:` / `env file (override):`. Значение ключа не выводится
никогда (ни целиком, ни частями).

`status`/health-check — отдельный контур: pydantic `Settings` читает
`QDRANT_URL`/`QDRANT_API_KEY` из окружения и **корневого** `.env` (cwd — корень
репозитория); `deploy/qdrant/.env` клиентом не читается.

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
