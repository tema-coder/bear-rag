#!/usr/bin/env bash
# =============================================================================
# qdrant.sh — локальный стенд Qdrant (REQ-18): up / down / status / logs / check.
#
#   up      проверка окружения (ключ/bind), docker compose up -d, ожидание
#           /healthz (QDRANT_WAIT_S, по умолчанию 60 с), затем проверка
#           коллекции (dense+sparse, REQ-18/RISK-7);
#   down    docker compose down — named volume qdrant_storage сохраняется;
#   status  ТОЛЬКО health-check, без docker: работает и при остановленном демоне;
#   logs    docker compose logs -f qdrant;
#   check   проверка окружения без docker и без Python: задан ли ключ (set/not
#           set, значение не печатается) и на каком адресе публикуются порты.
#
# Коллекцию создаёт клиент (I3-T2), а не этот скрипт: до первого создания
# `status` вернёт collection_not_found (exit 3) — это диагностика, не ошибка
# стенда.
#
# Переменные окружения:
#   PYTHON          интерпретатор (по умолчанию `python`);
#   QDRANT_WAIT_S   сколько ждать /healthz после `up` (по умолчанию 60);
#   QDRANT_URL / QDRANT_COLLECTION / QDRANT_TIMEOUT_S / QDRANT_API_KEY
#                   читаются health-check'ом из ENV/`.env` (pydantic Settings);
#   QDRANT_HOST_BIND
#                   адрес публикации портов 6333/6334 (по умолчанию 127.0.0.1;
#                   0.0.0.0 — только вместе с непустым ключом и TLS за прокси);
#   ENV_FILE        файл для интерполяции compose (по умолчанию `<repo>/.env`);
#   OVERRIDE_ENV_FILE
#                   локальный оверрайд (по умолчанию `deploy/qdrant/.env`):
#                   передаётся compose ВТОРЫМ `--env-file`, поэтому перекрывает
#                   ENV_FILE; отсутствует — флаг опускается;
#   COMPOSE_FILE    переопределить путь к compose-файлу;
#   COMPOSE_PROJECT имя проекта compose (по умолчанию rag_qdrant).
#
# API key на экран НЕ выводится и в аргументы командной строки не передаётся
# (иначе он был бы виден в `ps`). Печатается только состояние: `api key: set`
# или `api key: not set`. Никаких `sudo`, `eval`, `curl | bash`.
#
# Примеры:
#   deploy/scripts/qdrant.sh up
#   deploy/scripts/qdrant.sh check
#   PYTHON=/home/artemi/project/RAG/.venv/bin/python deploy/scripts/qdrant.sh status --json
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

COMPOSE_FILE="${COMPOSE_FILE:-${REPO_ROOT}/deploy/qdrant/docker-compose.yml}"
COMPOSE_PROJECT="${COMPOSE_PROJECT:-rag_qdrant}"
PYTHON="${PYTHON:-python}"
QDRANT_WAIT_S="${QDRANT_WAIT_S:-60}"
# Источники интерполяции `${...}` (I3-T3, L-01, D-01). Порядок = порядок
# флагов `--env-file`: в compose при совпадении имён побеждает ПОСЛЕДНИЙ файл,
# поэтому локальный оверрайд идёт вторым. Оба файла нужны ТОЛЬКО для
# подстановки в compose-файл: сам compose-файл env-файлов не объявляет, в
# контейнер эти переменные не попадают.
ENV_FILE="${ENV_FILE:-${REPO_ROOT}/.env}"
OVERRIDE_ENV_FILE="${OVERRIDE_ENV_FILE:-${REPO_ROOT}/deploy/qdrant/.env}"

usage() {
    cat <<'USAGE'
Usage: qdrant.sh <up|down|status|logs|check> [options]

  up       start the stack and wait for /healthz, then check the collection
  down     stop the stack (the qdrant_storage volume is kept)
  status   health-check only, no docker (accepts --json / --quiet)
  logs     follow container logs
  check    print env state (api key set/not set, host bind), no docker
  -h, --help

ENV: PYTHON, QDRANT_WAIT_S, COMPOSE_FILE, COMPOSE_PROJECT, ENV_FILE,
     OVERRIDE_ENV_FILE, QDRANT_HOST_BIND, QDRANT_URL, QDRANT_COLLECTION,
     QDRANT_TIMEOUT_S, QDRANT_API_KEY, QDRANT__SERVICE__API_KEY
USAGE
}

die() {
    printf 'error: %s\n' "$*" >&2
    exit 1
}

# Запуск Python из корня репозитория: `-m rag_parser...` работает из любого
# cwd, PYTHONPATH дополняется (а не перетирается).
py() {
    ( cd "${REPO_ROOT}" && PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" "${PYTHON}" "$@" )
}

require_docker() {
    command -v docker >/dev/null 2>&1 || die "docker CLI не найден в PATH"
    docker compose version >/dev/null 2>&1 || die "плагин docker compose недоступен"
    [[ -f "${COMPOSE_FILE}" ]] || die "compose-файл не найден: ${COMPOSE_FILE}"
}

# `--env-file`: compose ищет `.env` в каталоге своего файла, поэтому без этого
# флага `${QDRANT_API_KEY}` из корневого `.env` не интерполировался (L-01),
# а неявно подхватывался `deploy/qdrant/.env` (D-01). Порядок флагов важен:
# compose перекрывает значения последним файлом, поэтому оверрайд — вторым.
# I3-T3c: флаги влияют ТОЛЬКО на подстановку в compose-файл — в окружение
# контейнера переменные отсюда не передаются (в контейнер идёт лишь
# `QDRANT__SERVICE__API_KEY` из блока `environment:`). Файлов может не быть
# (CI, чистый клон): тогда флаг опускается и работают `${…:-}`-дефолты
# (loopback + пустой ключ).
COMPOSE_ARGS=(--project-name "${COMPOSE_PROJECT}" -f "${COMPOSE_FILE}")
# Файлы в том же порядке, что и флаги: их читает dotenv_get() для диагностики,
# чтобы `check` совпадал с рендером compose (D-01).
ENV_FILES=()
if [[ -f "${ENV_FILE}" ]]; then
    COMPOSE_ARGS+=(--env-file "${ENV_FILE}")
    ENV_FILES+=("${ENV_FILE}")
fi
if [[ -f "${OVERRIDE_ENV_FILE}" ]]; then
    COMPOSE_ARGS+=(--env-file "${OVERRIDE_ENV_FILE}")
    ENV_FILES+=("${OVERRIDE_ENV_FILE}")
fi

compose() {
    docker compose "${COMPOSE_ARGS[@]}" "$@"
}

healthcheck() {
    py -m rag_parser.scripts.qdrant_healthcheck "$@"
}

# --- Состояние окружения -----------------------------------------------------
# Значение переменной читается ТОЛЬКО для проверки «пусто/непусто» и никогда не
# печатается (ни целиком, ни частями).
#
# dotenv_get повторяет приоритет интерполяции compose (D-01):
#   1) окружение процесса: заданная переменная перекрывает файлы, даже если
#      она пустая (compose проверяет НАЛИЧИЕ, а не непустоту);
#   2) env-файлы в порядке флагов `--env-file` — значения последнего файла
#      перекрывают предыдущие;
#   3) внутри файла побеждает последнее вхождение (как в dotenv-парсере
#      compose): снимаются `\r`, внешние пробелы, кавычки, `export ` и
#      inline-комментарий ` #…` у некавыченного значения.
dotenv_get() {
    local name="$1" file raw key value found="" seen=0
    if [[ -v "${name}" ]]; then
        printf '%s' "${!name}"
        return 0
    fi
    for file in ${ENV_FILES[@]+"${ENV_FILES[@]}"}; do
        while IFS= read -r raw || [[ -n "${raw}" ]]; do
            raw="${raw%$'\r'}"
            raw="${raw#"${raw%%[![:space:]]*}"}"
            if [[ -z "${raw}" || "${raw}" == \#* ]]; then
                continue
            fi
            if [[ "${raw}" =~ ^export[[:space:]]+(.*)$ ]]; then
                raw="${BASH_REMATCH[1]}"
            fi
            [[ "${raw}" == *=* ]] || continue
            key="${raw%%=*}"
            key="${key%"${key##*[![:space:]]}"}"
            [[ "${key}" == "${name}" ]] || continue
            value="${raw#*=}"
            value="${value#"${value%%[![:space:]]*}"}"
            value="${value%"${value##*[![:space:]]}"}"
            case "${value}" in
                \"*\")
                    value="${value#\"}"
                    value="${value%\"}"
                    ;;
                \'*\')
                    value="${value#\'}"
                    value="${value%\'}"
                    ;;
                *)
                    # `KEY=value # comment` — комментарий только после пробела;
                    # `abc#def` остаётся значением целиком.
                    if [[ "${value}" =~ ^([^[:space:]]*)[[:space:]]+# ]]; then
                        value="${BASH_REMATCH[1]}"
                    fi
                    ;;
            esac
            found="${value}"
            seen=1
        done < "${file}"
    done
    if [[ "${seen}" -eq 1 ]]; then
        printf '%s' "${found}"
    fi
    return 0
}

# Ключ в контейнер попадает как `${QDRANT__SERVICE__API_KEY:-${QDRANT_API_KEY:-}}`:
# сначала полное имя, затем короткое, и только если оба пусты — auth выключен.
api_key_state() {
    local name value
    for name in QDRANT__SERVICE__API_KEY QDRANT_API_KEY; do
        value="$(dotenv_get "${name}")"
        if [[ -n "${value}" ]]; then
            printf 'set'
            return 0
        fi
    done
    printf 'not set'
}

# `${QDRANT_HOST_BIND:-127.0.0.1}`: пустое/отсутствующее значение = loopback.
host_bind() {
    local value
    value="$(dotenv_get QDRANT_HOST_BIND)"
    printf '%s' "${value:-127.0.0.1}"
}

is_loopback_bind() {
    case "$(host_bind)" in
        127.0.0.1|localhost|::1) return 0 ;;
        *) return 1 ;;
    esac
}

env_report() {
    local key_state="${1:-}" bind
    [[ -n "${key_state}" ]] || key_state="$(api_key_state)"
    bind="$(host_bind)"
    printf 'api key: %s\n' "${key_state}"
    printf 'host bind: %s\n' "${bind}"
    if [[ -f "${ENV_FILE}" ]]; then
        printf 'env file: %s\n' "${ENV_FILE}"
    else
        printf 'env file: not found (%s)\n' "${ENV_FILE}"
    fi
    if [[ -f "${OVERRIDE_ENV_FILE}" ]]; then
        printf 'env file (override): %s\n' "${OVERRIDE_ENV_FILE}"
    fi
    if [[ "${key_state}" != "set" ]] && ! is_loopback_bind; then
        printf 'warning: QDRANT_HOST_BIND=%s и QDRANT_API_KEY не задан: стенд без аутентификации виден по сети. Оставьте loopback или задайте ключ.\n' \
            "${bind}" >&2
    fi
}

wait_for_healthz() {
    # Ожидание по HTTP, а не через `docker inspect health`: у образа нет
    # container-level healthcheck (может не быть curl) — см. compose-файл.
    [[ "${QDRANT_WAIT_S}" =~ ^[0-9]+$ ]] || die "QDRANT_WAIT_S должен быть целым числом секунд: ${QDRANT_WAIT_S}"
    if ! py - "${QDRANT_WAIT_S}" <<'PY'
import sys
import time

try:
    # ``core.config`` создаёт Settings() на уровне модуля: невалидный ENV
    # должен давать код возврата и одну строку, а не traceback (REQ-17).
    from rag_parser.core.config import Settings
    from rag_parser.scripts.qdrant_healthcheck import healthz_reachable

    settings = Settings()
except Exception as exc:  # noqa: BLE001 - REQ-17
    print(f"error=invalid_configuration: {type(exc).__name__}", file=sys.stderr)
    raise SystemExit(2)

total = float(sys.argv[1])
deadline = time.monotonic() + total
while time.monotonic() < deadline:
    if healthz_reachable(settings):
        raise SystemExit(0)
    time.sleep(1.0)
raise SystemExit(2)
PY
    then
        die "qdrant не ответил на /healthz за ${QDRANT_WAIT_S} с (см. 'qdrant.sh logs')"
    fi
}

cmd_up() {
    [[ $# -eq 0 ]] || die "up не принимает аргументов"
    require_docker
    env_report
    compose up -d
    wait_for_healthz
    healthcheck
}

cmd_down() {
    [[ $# -eq 0 ]] || die "down не принимает аргументов"
    require_docker
    compose down
}

cmd_status() {
    # Без docker: проверка работает и когда демон остановлен/недоступен.
    healthcheck "$@"
}

cmd_logs() {
    [[ $# -eq 0 ]] || die "logs не принимает аргументов"
    require_docker
    compose logs -f --tail=100 qdrant
}

cmd_check() {
    # Без docker и без Python: диагностика окружения на любом хосте.
    [[ $# -eq 0 ]] || die "check не принимает аргументов"
    env_report
}

case "${1:-}" in
    up)
        shift
        cmd_up "$@"
        ;;
    down)
        shift
        cmd_down "$@"
        ;;
    status)
        shift
        cmd_status "$@"
        ;;
    logs)
        shift
        cmd_logs "$@"
        ;;
    check)
        shift
        cmd_check "$@"
        ;;
    -h|--help|help)
        usage
        ;;
    "")
        usage >&2
        exit 2
        ;;
    *)
        die "неизвестная подкоманда: $1 (up|down|status|logs|check)"
        ;;
esac
