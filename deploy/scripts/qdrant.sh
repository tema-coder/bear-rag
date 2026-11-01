#!/usr/bin/env bash
# =============================================================================
# qdrant.sh — локальный стенд Qdrant (REQ-18): up / down / status / logs.
#
#   up      docker compose up -d, ожидание /healthz (QDRANT_WAIT_S, по умолчанию
#           60 с), затем проверка коллекции (dense+sparse, REQ-18/RISK-7);
#   down    docker compose down — named volume qdrant_storage сохраняется;
#   status  ТОЛЬКО health-check, без docker: работает и при остановленном демоне;
#   logs    docker compose logs -f qdrant.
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
#   COMPOSE_FILE    переопределить путь к compose-файлу;
#   COMPOSE_PROJECT имя проекта compose (по умолчанию rag_qdrant).
#
# API key на экран НЕ выводится и в аргументы командной строки не передаётся
# (иначе он был бы виден в `ps`). Никаких `sudo`, `eval`, `curl | bash`.
#
# Примеры:
#   deploy/scripts/qdrant.sh up
#   PYTHON=/home/artemi/project/RAG/.venv/bin/python deploy/scripts/qdrant.sh status --json
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

COMPOSE_FILE="${COMPOSE_FILE:-${REPO_ROOT}/deploy/qdrant/docker-compose.yml}"
COMPOSE_PROJECT="${COMPOSE_PROJECT:-rag_qdrant}"
PYTHON="${PYTHON:-python}"
QDRANT_WAIT_S="${QDRANT_WAIT_S:-60}"

usage() {
    cat <<'USAGE'
Usage: qdrant.sh <up|down|status|logs> [options]

  up       start the stack and wait for /healthz, then check the collection
  down     stop the stack (the qdrant_storage volume is kept)
  status   health-check only, no docker (accepts --json / --quiet)
  logs     follow container logs
  -h, --help

ENV: PYTHON, QDRANT_WAIT_S, COMPOSE_FILE, COMPOSE_PROJECT,
     QDRANT_URL, QDRANT_COLLECTION, QDRANT_TIMEOUT_S, QDRANT_API_KEY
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

compose() {
    docker compose --project-name "${COMPOSE_PROJECT}" -f "${COMPOSE_FILE}" "$@"
}

healthcheck() {
    py -m rag_parser.scripts.qdrant_healthcheck "$@"
}

wait_for_healthz() {
    # Ожидание по HTTP, а не через `docker inspect health`: у образа нет
    # container-level healthcheck (может не быть curl) — см. compose-файл.
    if ! py - "${QDRANT_WAIT_S}" <<'PY'
import sys
import time

from rag_parser.core.config import Settings
from rag_parser.scripts.qdrant_healthcheck import healthz_reachable

total = float(sys.argv[1])
settings = Settings()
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
    -h|--help|help)
        usage
        ;;
    "")
        usage >&2
        exit 2
        ;;
    *)
        die "неизвестная подкоманда: $1 (up|down|status|logs)"
        ;;
esac
