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
# Корневой `.env` — единый источник конфигурации (I3-T3, L-01). Он нужен
# ТОЛЬКО для интерполяции `${...}` в compose-файл: compose-файл больше не
# объявляет env-файлы, поэтому переменные отсюда в контейнер не попадают.
ENV_FILE="${ENV_FILE:-${REPO_ROOT}/.env}"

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
     QDRANT_HOST_BIND, QDRANT_URL, QDRANT_COLLECTION, QDRANT_TIMEOUT_S,
     QDRANT_API_KEY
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
# флага `${QDRANT_API_KEY}` из корневого `.env` не интерполировался (L-01).
# I3-T3c: флаг влияет ТОЛЬКО на подстановку в compose-файл — в окружение
# контейнера переменные отсюда не передаются (в контейнер идёт лишь
# `QDRANT__SERVICE__API_KEY` из блока `environment:`). Файла может не быть
# (CI, чистый клон): тогда флаг опускается и работают `${…:-}`-дефолты
# (loopback + пустой ключ).
COMPOSE_ARGS=(--project-name "${COMPOSE_PROJECT}" -f "${COMPOSE_FILE}")
if [[ -f "${ENV_FILE}" ]]; then
    COMPOSE_ARGS+=(--env-file "${ENV_FILE}")
fi

compose() {
    docker compose "${COMPOSE_ARGS[@]}" "$@"
}

healthcheck() {
    py -m rag_parser.scripts.qdrant_healthcheck "$@"
}

# --- Состояние окружения -----------------------------------------------------
# Значение ключа читается ТОЛЬКО для проверки «пусто/непусто» и никогда не
# печатается (ни целиком, ни частями).
api_key_state() {
    if [[ -n "${QDRANT_API_KEY:-}" ]]; then
        printf 'set'
        return 0
    fi
    local file value
    for file in "${ENV_FILE}" "${REPO_ROOT}/deploy/qdrant/.env"; do
        [[ -f "${file}" ]] || continue
        value="$(sed -n 's/^[[:space:]]*QDRANT_API_KEY[[:space:]]*=[[:space:]]*//p' "${file}" | tail -n 1)"
        value="${value%$'\r'}"
        value="${value#\"}"; value="${value%\"}"
        value="${value#\'}"; value="${value%\'}"
        if [[ -n "${value//[[:space:]]/}" ]]; then
            printf 'set'
            return 0
        fi
    done
    printf 'not set'
}

is_loopback_bind() {
    case "${QDRANT_HOST_BIND:-127.0.0.1}" in
        127.0.0.1|localhost|::1) return 0 ;;
        *) return 1 ;;
    esac
}

env_report() {
    local key_state="${1:-}"
    [[ -n "${key_state}" ]] || key_state="$(api_key_state)"
    printf 'api key: %s\n' "${key_state}"
    printf 'host bind: %s\n' "${QDRANT_HOST_BIND:-127.0.0.1}"
    if [[ -f "${ENV_FILE}" ]]; then
        printf 'env file: %s\n' "${ENV_FILE}"
    else
        printf 'env file: not found (%s)\n' "${ENV_FILE}"
    fi
    if [[ "${key_state}" != "set" ]] && ! is_loopback_bind; then
        printf 'warning: QDRANT_HOST_BIND=%s и QDRANT_API_KEY не задан: стенд без аутентификации виден по сети. Оставьте loopback или задайте ключ.\n' \
            "${QDRANT_HOST_BIND:-127.0.0.1}" >&2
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
