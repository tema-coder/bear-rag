#!/usr/bin/env bash
# =============================================================================
# setup-embeddings.sh — воспроизводимая установка ML-стека векторного контура.
#
# Компенсация M-03 (security-I2-T6): chonkie>=1.6 требует numpy>=2.0.0, а
# рабочий venv эксплуатируется на numpy 1.26.4. Порядок установки:
#   1) torch: на Linux — CPU-сборка с официального CPU-индекса (паритет с
#      rag_parser/requirements.txt — иначе на чистом Linux-venv приедет CUDA);
#      на macOS (Darwin) — обычное колесо (включает MPS для Apple Silicon);
#   2) ML-стек из rag_parser/requirements-embeddings.txt под constraints.txt;
#   3) явный пин numpy==1.26.4;
#   4) chonkie==1.7.0 без зависимостей (он и тянет numpy>=2);
#   5) прогрев токенайзера tiktoken cl100k_base (M-01: offline-first, opt-in);
#   6) smoke-проверка фактических версий и наличия BPE-файла (без сети).
#
# Режимы:
#   install        (по умолчанию) — установка + прогрев + smoke;
#   --check-only   — только smoke без установки (exit 1 при дрейфе numpy или
#                    отсутствии локального BPE-файла tiktoken).
#                    Если torch собран не как `+cpu`, печатается WARNING и
#                    exit 0 (нестрогий режим: сборка может быть осознанным
#                    выбором для CUDA-хоста). На macOS проверка `+cpu`
#                    пропускается: колесо под MPS идёт без локальной метки.
#
# Интерпретатор: переменная PYTHON (по умолчанию `python`) или --python PATH.
# Сеть используется ТОЛЬКО в режиме install; --check-only полностью офлайновый.
#
# Примеры:
#   deploy/scripts/setup-embeddings.sh --check-only \
#       --python /home/artemi/project/RAG/.venv/bin/python
#   PYTHON=/path/to/python deploy/scripts/setup-embeddings.sh install
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

REQUIREMENTS_FILE="${REPO_ROOT}/rag_parser/requirements-embeddings.txt"
CONSTRAINTS_FILE="${REPO_ROOT}/rag_parser/constraints.txt"

PYTHON="${PYTHON:-python}"
MODE="install"
UNAME="$(uname -s)"

usage() {
    cat <<'USAGE'
Usage: setup-embeddings.sh [install|--check-only] [--python PATH]

  install        install torch (CPU build on Linux, MPS-capable wheel on macOS),
                 ML stack, pin numpy==1.26.4, chonkie --no-deps, warm the
                 tiktoken encoding (offline-first)
  --check-only   smoke-test installed versions and the local tiktoken cache
                 without touching the network; warning (exit 0) if torch is not
                 a `+cpu` build (skipped on macOS)
  --python PATH  interpreter to use (default: $PYTHON or `python`)
  -h, --help     show this help
USAGE
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        install)
            MODE="install"
            ;;
        --check-only)
            MODE="check"
            ;;
        --python)
            if [[ $# -lt 2 || -z "${2:-}" ]]; then
                echo "error: --python requires a path" >&2
                exit 2
            fi
            PYTHON="$2"
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "error: unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
    shift
done

smoke_check() {
    # Версии печатаются, numpy сверяется с рабочим значением. HF-токены сюда
    # не передаются и не печатаются: проверка не ходит в сеть.
    REPO_ROOT="${REPO_ROOT}" UNAME="${UNAME}" "$PYTHON" - <<'PY'
import os
import sys

import numpy

sys.path.insert(0, os.environ["REPO_ROOT"])

print(f"python {sys.version.split()[0]}")
print(f"numpy {numpy.__version__}")

missing = []
versions = {}
for module_name in ("torch", "transformers", "chonkie", "tokie"):
    try:
        module = __import__(module_name)
    except Exception as exc:  # noqa: BLE001 - smoke сообщает причину и падает
        missing.append(f"{module_name}: {type(exc).__name__}")
        continue
    try:
        from importlib.metadata import version as _distribution_version

        value = _distribution_version(module_name)
    except Exception:  # noqa: BLE001 - у tokie нет __version__
        value = str(getattr(module, "__version__", "unknown"))
    versions[module_name] = value
    print(f"{module_name} {value}")

if missing:
    print("ОШИБКА: ML-стек неполный:", file=sys.stderr)
    for item in missing:
        print(f"  - {item}", file=sys.stderr)
    raise SystemExit(1)

# M-01 (security-I5-T5): проверяем локальный кэш/вендор tiktoken, НЕ скачивая.
from rag_parser.chunkers.tokenization import find_cached_encoding

cached = find_cached_encoding()
if cached is None:
    print(
        "ОШИБКА: BPE-файл tiktoken cl100k_base не найден "
        "(TIKTOKEN_CACHE_DIR/DATA_GYM_CACHE_DIR/вендор); "
        "offline-гарантия нарушена, запустите install",
        file=sys.stderr,
    )
    raise SystemExit(1)
print(f"tiktoken cl100k_base cached: {cached}")

# R-3 (I2-T7b): эксплуатируется CPU-сборка `+cpu`; CUDA-сборка — это
# другой билд и ~2.5 ГБ nvidia-*. Нестрогий режим: WARNING, exit 0.
# На macOS колёса не имеют локальной метки `+cpu` (там MPS), предупреждение
# неуместно — вместо него печатаем доступность MPS.
uname = os.environ.get("UNAME", "")
if uname == "Darwin":
    import torch as _torch

    mps_backend = getattr(getattr(_torch, "backends", None), "mps", None)
    mps_check = getattr(mps_backend, "is_available", None)
    mps_available = bool(mps_check()) if callable(mps_check) else False
    print(f"mps available: {'yes' if mps_available else 'no'}")
elif "+cpu" not in versions.get("torch", ""):
    print(
        "ПРЕДУПРЕЖДЕНИЕ: torch собран не для CPU "
        f"(torch {versions.get('torch', 'unknown')}); install ставит "
        "2.x+cpu с https://download.pytorch.org/whl/cpu",
        file=sys.stderr,
    )

if numpy.__version__ != "1.26.4":
    print(
        "ОШИБКА: дрейф окружения; см. specs/iterations.md B4 "
        f"(ожидался numpy 1.26.4, фактически {numpy.__version__})",
        file=sys.stderr,
    )
    raise SystemExit(1)

print("ok: numpy 1.26.4, ML-стек импортируется")
PY
}

if [[ "${MODE}" == "check" ]]; then
    smoke_check
    exit 0
fi

if [[ ! -f "${REQUIREMENTS_FILE}" ]]; then
    echo "error: requirements file not found: ${REQUIREMENTS_FILE}" >&2
    exit 1
fi
if [[ ! -f "${CONSTRAINTS_FILE}" ]]; then
    echo "error: constraints file not found: ${CONSTRAINTS_FILE}" >&2
    exit 1
fi

if [[ "${UNAME}" == "Darwin" ]]; then
    echo "==> installing torch (macOS wheel, MPS-enabled — no CPU index)"
    "$PYTHON" -m pip install "torch>=2.1.0,<3"
else
    echo "==> installing CPU-only torch (parity with rag_parser/requirements.txt)"
    "$PYTHON" -m pip install "torch>=2.1.0,<3" --index-url https://download.pytorch.org/whl/cpu
fi

echo "==> installing ML stack from ${REQUIREMENTS_FILE}"
"$PYTHON" -m pip install -r "${REQUIREMENTS_FILE}" -c "${CONSTRAINTS_FILE}"

echo "==> pinning numpy==1.26.4 (B4/M-03)"
"$PYTHON" -m pip install "numpy==1.26.4"

echo "==> installing chonkie==1.7.0 without deps (it requires numpy>=2)"
"$PYTHON" -m pip install --no-deps "chonkie==1.7.0"

# M-01: прогреваем кодировку. explicit opt-in разрешает скачивание, но при
# вендоренном файле (rag_parser/chunkers/data/tiktoken) сеть не нужна.
echo "==> warming tiktoken cl100k_base (offline-first, explicit opt-in)"
TIKTOKEN_ALLOW_DOWNLOAD=1 PYTHONPATH="${REPO_ROOT}" "$PYTHON" -c \
    "from rag_parser.chunkers.tokenization import ensure_encoding; ensure_encoding('cl100k_base')"

echo "==> smoke check"
smoke_check
