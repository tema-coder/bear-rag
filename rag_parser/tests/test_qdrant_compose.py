"""Офлайн-проверки стенда Qdrant: compose-файл и ``deploy/scripts/qdrant.sh``.

Демон Docker в CI/на агенте может быть не запущен, поэтому:

* содержимое compose проверяется как текст (пин тега+digest, порты, volume);
* ``docker compose config -q`` выполняется только при наличии CLI — он
  валидирует файл без демона; при отсутствии ``docker`` тест пропускается;
* ``up`` не запускается никогда (нужна сеть и демон).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
COMPOSE_FILE = REPO_ROOT / "deploy" / "qdrant" / "docker-compose.yml"
SCRIPT = REPO_ROOT / "deploy" / "scripts" / "qdrant.sh"

IMAGE_TAG = "qdrant/qdrant:v1.20.0"
IMAGE_DIGEST = "9bfc89f9914fc14876a88c05270685921a55b8877b254a98bcc1cc2f0a424cd2"

TEST_KEY = "s3cr3t-api-key-value"

requires_docker = pytest.mark.skipif(
    shutil.which("docker") is None, reason="docker CLI не установлен"
)


def _compose_config(*extra: str, cwd: Path | None = None, env: dict | None = None):
    """``docker compose config`` (рендеринг без демона) с чистым окружением."""
    clean_env = {k: v for k, v in os.environ.items() if k != "QDRANT_HOST_BIND"}
    clean_env.update(env or {})
    return subprocess.run(
        ["docker", "compose", "-f", str(COMPOSE_FILE), "config", *extra],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=str(cwd or REPO_ROOT),
        env=clean_env,
    )


def _unused_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


# --------------------------------------------------------------------------- #
# compose
# --------------------------------------------------------------------------- #
def test_compose_file_exists() -> None:
    assert COMPOSE_FILE.is_file(), COMPOSE_FILE


def test_image_is_pinned_by_tag_and_digest() -> None:
    """Тег + digest: тег мутабелен, digest фиксирует слой (supply-chain)."""
    content = COMPOSE_FILE.read_text(encoding="utf-8")

    assert f"{IMAGE_TAG}@sha256:{IMAGE_DIGEST}" in content


def test_rest_and_grpc_ports_are_published_on_loopback() -> None:
    """M-01: оба порта — только на loopback по умолчанию, bind настраиваемый."""
    content = COMPOSE_FILE.read_text(encoding="utf-8")

    assert "${QDRANT_HOST_BIND:-127.0.0.1}:6333:6333" in content  # REST/HTTP
    assert "${QDRANT_HOST_BIND:-127.0.0.1}:6334:6334" in content  # gRPC
    # Публикация на все интерфейсы без переменной недопустима.
    assert not re.search(r'^\s*-\s*"6333:6333"', content, flags=re.MULTILINE)
    assert not re.search(r'^\s*-\s*"6334:6334"', content, flags=re.MULTILINE)


def test_env_file_loads_root_dotenv_if_present() -> None:
    """L-01: корневой ``.env`` и локальный — оба опциональны."""
    content = COMPOSE_FILE.read_text(encoding="utf-8")

    assert "path: ../../.env" in content
    assert "path: ./.env" in content
    # Ровно два объявления (комментарии не считаем): оба файла опциональны.
    assert len(re.findall(r"^\s+required: false\s*$", content, re.M)) == 2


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

    assert (
        "QDRANT__SERVICE__API_KEY: ${QDRANT__SERVICE__API_KEY:-${QDRANT_API_KEY:-}}"
        in content
    )
    assert not re.search(r"api[-_]?key\D+[A-Za-z0-9]{16,}", content, re.IGNORECASE)


@requires_docker
def test_compose_config_is_valid() -> None:
    """``config -q`` валидирует файл без демона (AC-1)."""
    result = _compose_config("-q")
    assert result.returncode == 0, result.stderr


@requires_docker
def test_compose_config_renders_loopback_host_ip() -> None:
    """AC-1: реальный рендер даёт ``host_ip: 127.0.0.1`` на оба порта."""
    result = _compose_config("--format", "json")
    assert result.returncode == 0, result.stderr

    ports = json.loads(result.stdout)["services"]["qdrant"]["ports"]
    rendered = {(p["target"], p.get("host_ip"), p["published"]) for p in ports}
    assert rendered == {
        (6333, "127.0.0.1", "6333"),
        (6334, "127.0.0.1", "6334"),
    }


@requires_docker
def test_compose_config_host_bind_override_is_explicit() -> None:
    """``QDRANT_HOST_BIND=0.0.0.0`` расширяет bind только по явной установке."""
    result = _compose_config(
        "--format", "json", env={"QDRANT_HOST_BIND": "0.0.0.0"}
    )
    assert result.returncode == 0, result.stderr

    ports = json.loads(result.stdout)["services"]["qdrant"]["ports"]
    assert {p.get("host_ip") for p in ports} == {"0.0.0.0"}


# --------------------------------------------------------------------------- #
# AC-2: env_file подхватывает корневой .env (в изолированном дереве)
# --------------------------------------------------------------------------- #
def _copy_compose_tree(tmp_path: Path) -> Path:
    """Копия compose в ``<tmp>/deploy/qdrant/``: ``../../.env`` — это ``<tmp>/.env``."""
    target = tmp_path / "deploy" / "qdrant" / "docker-compose.yml"
    target.parent.mkdir(parents=True)
    target.write_text(COMPOSE_FILE.read_text(encoding="utf-8"), encoding="utf-8")
    return target


def _render_tree_compose(
    compose: Path, tmp_path: Path, global_args: tuple[str, ...] = (), env: dict | None = None
):
    clean_env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"QDRANT_HOST_BIND", "QDRANT_API_KEY"}
    }
    clean_env.update(env or {})
    return subprocess.run(
        [
            "docker",
            "compose",
            *global_args,
            "-f",
            str(compose),
            "config",
            "--format",
            "json",
        ],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=str(tmp_path),
        env=clean_env,
    )


@requires_docker
def test_root_dotenv_reaches_container_environment(tmp_path: Path) -> None:
    """Корневой ``.env`` читается именно compose (не только шеллом)."""
    compose = _copy_compose_tree(tmp_path)
    (tmp_path / ".env").write_text(f"QDRANT_API_KEY={TEST_KEY}\n", encoding="utf-8")

    result = _render_tree_compose(compose, tmp_path)
    assert result.returncode == 0, result.stderr

    environment = json.loads(result.stdout)["services"]["qdrant"]["environment"]
    assert environment["QDRANT_API_KEY"] == TEST_KEY
    # Без `--env-file` интерполяция корневой `.env` не видит — поэтому
    # qdrant.sh передаёт флаг (см. следующий тест).
    assert environment["QDRANT__SERVICE__API_KEY"] == ""


@requires_docker
def test_env_file_flag_interpolates_api_key_from_root_dotenv(
    tmp_path: Path,
) -> None:
    """То же, что делает ``qdrant.sh``: ``--env-file <repo>/.env`` → ключ в auth."""
    compose = _copy_compose_tree(tmp_path)
    dotenv = tmp_path / ".env"
    dotenv.write_text(f"QDRANT_API_KEY={TEST_KEY}\n", encoding="utf-8")

    result = _render_tree_compose(
        compose, tmp_path, global_args=("--env-file", str(dotenv))
    )
    assert result.returncode == 0, result.stderr

    environment = json.loads(result.stdout)["services"]["qdrant"]["environment"]
    assert environment["QDRANT__SERVICE__API_KEY"] == TEST_KEY


@requires_docker
def test_compose_is_valid_without_any_dotenv(tmp_path: Path) -> None:
    """``required: false``: без ``.env`` файл остаётся валидным (CI/клон)."""
    compose = _copy_compose_tree(tmp_path)

    result = subprocess.run(
        ["docker", "compose", "-f", str(compose), "config", "-q"],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=str(tmp_path),
        env={k: v for k, v in os.environ.items() if k != "QDRANT_HOST_BIND"},
    )

    assert result.returncode == 0, result.stderr
    assert not (tmp_path / ".env").exists()


@requires_docker
def test_exported_key_wins_without_dotenv(tmp_path: Path) -> None:
    """Ключ из окружения тоже доходит до ``QDRANT__SERVICE__API_KEY``."""
    compose = _copy_compose_tree(tmp_path)

    result = _render_tree_compose(
        compose, tmp_path, env={"QDRANT_API_KEY": TEST_KEY}
    )
    assert result.returncode == 0, result.stderr

    environment = json.loads(result.stdout)["services"]["qdrant"]["environment"]
    assert environment["QDRANT__SERVICE__API_KEY"] == TEST_KEY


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

    for subcommand in ("up)", "down)", "status)", "logs)", "check)"):
        assert subcommand in content, subcommand


def test_script_help_exits_zero_without_docker() -> None:
    """``--help`` не требует демона и не читает секреты."""
    result = subprocess.run(
        ["bash", str(SCRIPT), "--help"], capture_output=True, text=True, timeout=60
    )

    assert result.returncode == 0, result.stderr
    assert "up|down|status|logs|check" in result.stdout


def _run_check(tmp_path: Path, env: dict) -> subprocess.CompletedProcess:
    """``check`` не требует docker/Python и не читает cwd."""
    clean_env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"QDRANT_API_KEY", "QDRANT_HOST_BIND", "ENV_FILE"}
    }
    clean_env.update(env)
    return subprocess.run(
        ["bash", str(SCRIPT), "check"],
        capture_output=True,
        text=True,
        timeout=60,
        cwd=str(tmp_path),
        env=clean_env,
    )


def test_check_reports_key_set_without_printing_value(tmp_path: Path) -> None:
    """L-01: состояние ключа видно, значение — нет (set/not set)."""
    dotenv = tmp_path / "root.env"
    dotenv.write_text(f'QDRANT_API_KEY="{TEST_KEY}"\n', encoding="utf-8")

    result = _run_check(tmp_path, {"ENV_FILE": str(dotenv)})

    assert result.returncode == 0, result.stderr
    assert "api key: set" in result.stdout
    assert "host bind: 127.0.0.1" in result.stdout
    assert TEST_KEY not in result.stdout + result.stderr


def test_check_reports_key_not_set(tmp_path: Path) -> None:
    result = _run_check(
        tmp_path, {"ENV_FILE": str(tmp_path / "missing.env")}
    )

    assert result.returncode == 0, result.stderr
    assert "api key: not set" in result.stdout
    assert "env file: not found" in result.stdout


def test_check_warns_when_bind_is_not_loopback_and_key_empty(
    tmp_path: Path,
) -> None:
    """Предупреждение «открыто без аутентификации» — на stderr, без значений."""
    result = _run_check(
        tmp_path,
        {
            "ENV_FILE": str(tmp_path / "missing.env"),
            "QDRANT_HOST_BIND": "0.0.0.0",
        },
    )

    assert result.returncode == 0, result.stderr
    assert "api key: not set" in result.stdout
    assert "warning:" in result.stderr
    assert "0.0.0.0" in result.stderr
    assert "QDRANT_API_KEY" in result.stderr


def test_check_does_not_warn_when_key_is_set(tmp_path: Path) -> None:
    result = _run_check(
        tmp_path,
        {"QDRANT_HOST_BIND": "0.0.0.0", "QDRANT_API_KEY": TEST_KEY},
    )

    assert result.returncode == 0, result.stderr
    assert "api key: set" in result.stdout
    assert "warning:" not in result.stderr
    assert TEST_KEY not in result.stdout + result.stderr


def test_check_does_not_warn_on_loopback_without_key(tmp_path: Path) -> None:
    result = _run_check(tmp_path, {"ENV_FILE": str(tmp_path / "missing.env")})

    assert result.returncode == 0, result.stderr
    assert "warning:" not in result.stderr


def test_status_works_from_foreign_cwd(tmp_path: Path) -> None:
    """AC-4: ``status`` запускается из любого каталога, без docker."""
    port = _unused_port()
    clean_env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"QDRANT_URL", "QDRANT_API_KEY", "QDRANT_COLLECTION"}
    }
    clean_env.update(
        {
            "PYTHON": sys.executable,
            "QDRANT_URL": f"http://127.0.0.1:{port}",
            "QDRANT_TIMEOUT_S": "1",
        }
    )
    result = subprocess.run(
        ["bash", str(SCRIPT), "status", "--json"],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=str(tmp_path),
        env=clean_env,
    )

    assert result.returncode == 2, result.stdout + result.stderr
    payload = json.loads(result.stdout)
    assert payload["status"] == "qdrant_unavailable"
    assert "Traceback" not in result.stdout + result.stderr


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
