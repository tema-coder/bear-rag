"""Офлайн-проверки стенда Qdrant: compose-файл и ``deploy/scripts/qdrant.sh``.

Демон Docker в CI/на агенте может быть не запущен, поэтому:

* содержимое compose проверяется как текст (пин тега+digest, порты, volume);
* ``docker compose config -q`` выполняется только при наличии CLI — он
  валидирует файл без демона; при отсутствии ``docker`` тест пропускается;
* ``up`` не запускается никогда (нужна сеть и демон).
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
COMPOSE_FILE = REPO_ROOT / "deploy" / "qdrant" / "docker-compose.yml"
SCRIPT = REPO_ROOT / "deploy" / "scripts" / "qdrant.sh"

IMAGE_TAG = "qdrant/qdrant:v1.20.0"
IMAGE_DIGEST = "9bfc89f9914fc14876a88c05270685921a55b8877b254a98bcc1cc2f0a424cd2"


# --------------------------------------------------------------------------- #
# compose
# --------------------------------------------------------------------------- #
def test_compose_file_exists() -> None:
    assert COMPOSE_FILE.is_file(), COMPOSE_FILE


def test_image_is_pinned_by_tag_and_digest() -> None:
    """Тег + digest: тег мутабелен, digest фиксирует слой (supply-chain)."""
    content = COMPOSE_FILE.read_text(encoding="utf-8")

    assert f"{IMAGE_TAG}@sha256:{IMAGE_DIGEST}" in content


def test_rest_and_grpc_ports_are_published() -> None:
    content = COMPOSE_FILE.read_text(encoding="utf-8")

    assert "6333:6333" in content  # REST/HTTP
    assert "6334:6334" in content  # gRPC


def test_named_volume_is_declared_and_mounted() -> None:
    content = COMPOSE_FILE.read_text(encoding="utf-8")

    assert "qdrant_storage:/qdrant/storage" in content
    # Раздел верхнего уровня: без него compose создаст анонимный volume.
    assert re.search(r"^volumes:\s*$", content, flags=re.MULTILINE)


def test_no_container_level_healthcheck() -> None:
    """Health-check с хоста: у образа может не быть curl → ложный unhealthy."""
    content = COMPOSE_FILE.read_text(encoding="utf-8")

    assert "healthcheck:" not in content
    assert "qdrant_healthcheck" in content  # ссылка на хостовую проверку в comments


def test_api_key_comes_from_environment_only() -> None:
    """Ключ не захардкожен: только интерполяция ENV с пустым дефолтом."""
    content = COMPOSE_FILE.read_text(encoding="utf-8")

    assert "QDRANT__SERVICE__API_KEY: ${QDRANT_API_KEY:-}" in content
    assert not re.search(r"api[-_]?key\D+[A-Za-z0-9]{16,}", content, re.IGNORECASE)


@pytest.mark.skipif(
    shutil.which("docker") is None, reason="docker CLI не установлен"
)
def test_compose_config_is_valid() -> None:
    """``config -q`` валидирует файл без демона (AC-1)."""
    result = subprocess.run(
        ["docker", "compose", "-f", str(COMPOSE_FILE), "config", "-q"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr


# --------------------------------------------------------------------------- #
# deploy/scripts/qdrant.sh
# --------------------------------------------------------------------------- #
def test_script_exists_and_is_executable() -> None:
    assert SCRIPT.is_file(), SCRIPT
    assert SCRIPT.stat().st_mode & 0o111, "qdrant.sh должен быть исполняемым"


def test_script_has_no_bash_syntax_errors() -> None:
    result = subprocess.run(
        ["bash", "-n", str(SCRIPT)], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stderr


def test_script_supports_required_subcommands() -> None:
    content = SCRIPT.read_text(encoding="utf-8")

    for subcommand in ("up)", "down)", "status)", "logs)"):
        assert subcommand in content, subcommand


def test_script_help_exits_zero_without_docker() -> None:
    """``--help`` не требует демона и не читает секреты."""
    result = subprocess.run(
        ["bash", str(SCRIPT), "--help"], capture_output=True, text=True, timeout=60
    )

    assert result.returncode == 0, result.stderr
    assert "up|down|status|logs" in result.stdout


def test_script_does_not_leak_secrets_or_bypass_safety() -> None:
    content = SCRIPT.read_text(encoding="utf-8")
    # Комментарии упоминают запрещённые конструкции как правило — проверяем
    # только исполняемые строки.
    code = "\n".join(
        line for line in content.splitlines() if not line.lstrip().startswith("#")
    )

    # Опасные конструкции: sudo, eval, скачивание и запуск.
    for forbidden in ("sudo", "eval ", "curl ", "wget ", "| bash", "| sh"):
        assert forbidden not in code, forbidden
    # Ключ упоминается только как имя ENV (комментарии/проброс), не печатается.
    assert "QDRANT_API_KEY" in content
    assert 'echo "${QDRANT_API_KEY' not in code
    assert "printf '%s\\n' \"${QDRANT_API_KEY" not in code
