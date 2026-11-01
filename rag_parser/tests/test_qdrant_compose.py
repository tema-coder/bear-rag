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


def test_compose_declares_no_env_file() -> None:
    """I3-T3c: env-файлы не объявляются — чужие секреты не попадают в контейнер.

    Раньше `env_file: ../../.env` затягивал в Qdrant ВЕСЬ корневой `.env`
    (HF_TOKEN и прочее) и это было видно в `docker compose config`.
    Интерполяция `${…}` — задача скрипта (`--env-file`), а не compose-файла.
    """
    content = COMPOSE_FILE.read_text(encoding="utf-8")

    assert "env_file" not in content
    assert "required: false" not in content
    # Комментарий фиксирует фактический механизм подстановки (п.1 задачи).
    assert "--env-file" in content
    assert "--env-file" in SCRIPT.read_text(encoding="utf-8")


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
# I3-T3c: рендер изолированного дерева — секреты не утекают, ключ только в auth
# --------------------------------------------------------------------------- #
def _copy_compose_tree(tmp_path: Path) -> Path:
    """Копия compose в ``<tmp>/deploy/qdrant/``: рендер не видит корень репо."""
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
def test_render_without_env_file_contains_only_qdrant_variables(
    tmp_path: Path,
) -> None:
    """AC-2/AC-3: без ``--env-file`` — только ``${…:-}``-дефолты, без чужих ключей."""
    compose = _copy_compose_tree(tmp_path)
    # Даже присутствующий в дереве `.env` не должен попасть в контейнер.
    (tmp_path / ".env").write_text(
        f"QDRANT_API_KEY={TEST_KEY}\nHF_TOKEN=hf-leaked-token\n", encoding="utf-8"
    )

    result = _render_tree_compose(compose, tmp_path)
    assert result.returncode == 0, result.stderr

    environment = json.loads(result.stdout)["services"]["qdrant"]["environment"]
    assert environment == {
        "QDRANT__LOG_LEVEL": "INFO",
        "QDRANT__SERVICE__API_KEY": "",
    }
    # Ни имён, ни значений посторонних переменных в рендере нет.
    for foreign in ("HF_TOKEN", "hf-leaked-token", TEST_KEY):
        assert foreign not in result.stdout
    # Дефолт портов — loopback (M-01).
    ports = json.loads(result.stdout)["services"]["qdrant"]["ports"]
    assert {p.get("host_ip") for p in ports} == {"127.0.0.1"}


@requires_docker
def test_env_file_flag_interpolates_api_key_only_into_service_environment(
    tmp_path: Path,
) -> None:
    """AC-2: ``--env-file <temp>`` подставляет ключ в auth и больше никуда."""
    compose = _copy_compose_tree(tmp_path)
    dotenv = tmp_path / "stand.env"  # не `.env`: флаг указываем явно
    dotenv.write_text(
        f"QDRANT_API_KEY={TEST_KEY}\nHF_TOKEN=hf-leaked-token\n", encoding="utf-8"
    )

    result = _render_tree_compose(
        compose, tmp_path, global_args=("--env-file", str(dotenv))
    )
    assert result.returncode == 0, result.stderr

    environment = json.loads(result.stdout)["services"]["qdrant"]["environment"]
    assert environment["QDRANT__SERVICE__API_KEY"] == TEST_KEY
    # Ключ ровно в одном месте — в `environment` сервиса.
    assert result.stdout.count(TEST_KEY) == 1
    # Остальные переменные env-файла в контейнер не передаются.
    assert "HF_TOKEN" not in result.stdout
    assert "hf-leaked-token" not in result.stdout


@requires_docker
def test_compose_is_valid_without_any_dotenv(tmp_path: Path) -> None:
    """``required: false`` больше нет: без ``.env`` файл просто валиден (CI/клон)."""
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


def test_all_compose_invocations_go_through_env_file_args() -> None:
    """п.2: единственная точка вызова compose — ``compose()`` с ``COMPOSE_ARGS``.

    ``COMPOSE_ARGS`` содержит ``--env-file`` для корневого ``.env`` и для
    локального оверрайда ``deploy/qdrant/.env`` (D-01: второй флаг перекрывает
    первый, как и в compose); прямых вызовов `docker compose` в обход него нет
    (кроме ``version``).
    """
    code = "\n".join(
        line
        for line in SCRIPT.read_text(encoding="utf-8").splitlines()
        if not line.lstrip().startswith("#")
    )

    assert 'COMPOSE_ARGS=(--project-name "${COMPOSE_PROJECT}" -f "${COMPOSE_FILE}")' in code
    assert 'COMPOSE_ARGS+=(--env-file "${ENV_FILE}")' in code
    assert 'COMPOSE_ARGS+=(--env-file "${OVERRIDE_ENV_FILE}")' in code
    assert 'docker compose "${COMPOSE_ARGS[@]}" "$@"' in code

    calls = [line.strip() for line in code.splitlines() if "docker compose" in line]
    assert calls, "вызов compose должен быть"
    for call in calls:
        assert "version" in call or '"${COMPOSE_ARGS[@]}"' in call, call


def test_script_help_exits_zero_without_docker() -> None:
    """``--help`` не требует демона и не читает секреты."""
    result = subprocess.run(
        ["bash", str(SCRIPT), "--help"], capture_output=True, text=True, timeout=60
    )

    assert result.returncode == 0, result.stderr
    assert "up|down|status|logs|check" in result.stdout


def _copy_script_tree(tmp_path: Path) -> Path:
    """Копия ``deploy/`` в ``tmp_path``: ``REPO_ROOT`` скрипта = ``tmp_path``.

    Так ``check`` не увидит реальные ``deploy/qdrant/.env`` и корневой ``.env``
    разработчика (D-01: локальный оверрайд — реальный источник, проверять его
    можно только в изолированном дереве).
    """
    script = tmp_path / "deploy" / "scripts" / "qdrant.sh"
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text(SCRIPT.read_text(encoding="utf-8"), encoding="utf-8")
    script.chmod(0o755)

    compose = tmp_path / "deploy" / "qdrant" / "docker-compose.yml"
    compose.parent.mkdir(parents=True, exist_ok=True)
    compose.write_text(COMPOSE_FILE.read_text(encoding="utf-8"), encoding="utf-8")
    return script


_CHECK_ENV_BLOCKLIST = {
    "QDRANT_API_KEY",
    "QDRANT__SERVICE__API_KEY",
    "QDRANT_HOST_BIND",
    "ENV_FILE",
    "OVERRIDE_ENV_FILE",
}


def _run_check(tmp_path: Path, env: dict) -> subprocess.CompletedProcess:
    """``check`` не требует docker/Python и не читает cwd (изолированное дерево)."""
    script = _copy_script_tree(tmp_path)
    clean_env = {
        key: value for key, value in os.environ.items() if key not in _CHECK_ENV_BLOCKLIST
    }
    clean_env.update(env)
    return subprocess.run(
        ["bash", str(script), "check"],
        capture_output=True,
        text=True,
        timeout=60,
        cwd=str(tmp_path),
        env=clean_env,
    )


def _script_compose_args(tmp_path: Path) -> list[str]:
    """Те же глобальные флаги, что собирает ``qdrant.sh`` (``COMPOSE_ARGS``)."""
    args = [
        "--project-name",
        "rag_qdrant",
        "-f",
        str(tmp_path / "deploy" / "qdrant" / "docker-compose.yml"),
    ]
    for env_file in (tmp_path / ".env", tmp_path / "deploy" / "qdrant" / ".env"):
        if env_file.is_file():
            args.extend(["--env-file", str(env_file)])
    return args


def _render_with_script_args(
    tmp_path: Path, env: dict
) -> subprocess.CompletedProcess:
    """``docker compose config`` с теми же args/env, что у скрипта (D-01)."""
    clean_env = {
        key: value for key, value in os.environ.items() if key not in _CHECK_ENV_BLOCKLIST
    }
    clean_env.update(env)
    return subprocess.run(
        ["docker", "compose", *_script_compose_args(tmp_path), "config", "--format", "json"],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=str(tmp_path),
        env=clean_env,
    )


def test_check_reads_host_bind_from_env_file(tmp_path: Path) -> None:
    """D-01 (1): ``QDRANT_HOST_BIND`` из env-файла, а не только из окружения."""
    dotenv = tmp_path / ".env"
    dotenv.write_text("QDRANT_HOST_BIND=0.0.0.0\n", encoding="utf-8")

    result = _run_check(tmp_path, {})

    assert result.returncode == 0, result.stderr
    assert "host bind: 0.0.0.0" in result.stdout
    assert "api key: not set" in result.stdout
    assert "warning:" in result.stderr
    assert "0.0.0.0" in result.stderr


def test_check_reads_full_api_key_name(tmp_path: Path) -> None:
    """D-01 (3): ``QDRANT__SERVICE__API_KEY`` — имя из ``environment:`` compose."""
    dotenv = tmp_path / ".env"
    dotenv.write_text(f"QDRANT__SERVICE__API_KEY={TEST_KEY}\n", encoding="utf-8")

    result = _run_check(tmp_path, {})

    assert result.returncode == 0, result.stderr
    assert "api key: set" in result.stdout
    assert TEST_KEY not in result.stdout + result.stderr


def test_check_honours_local_override_env_file(tmp_path: Path) -> None:
    """D-01 (2): ``deploy/qdrant/.env`` — реальный оверрайд (второй ``--env-file``)."""
    (tmp_path / ".env").write_text("QDRANT_HOST_BIND=127.0.0.1\n", encoding="utf-8")
    override = tmp_path / "deploy" / "qdrant" / ".env"
    override.parent.mkdir(parents=True, exist_ok=True)
    override.write_text(f'QDRANT_API_KEY="{TEST_KEY}"\n', encoding="utf-8")

    result = _run_check(tmp_path, {})

    assert result.returncode == 0, result.stderr
    assert "api key: set" in result.stdout
    assert "env file (override):" in result.stdout
    assert TEST_KEY not in result.stdout + result.stderr


def test_check_treats_set_but_empty_shell_key_as_empty(tmp_path: Path) -> None:
    """Compose проверяет наличие: пустая ENV-переменная перекрывает файл."""
    (tmp_path / ".env").write_text(f"QDRANT_API_KEY={TEST_KEY}\n", encoding="utf-8")

    result = _run_check(tmp_path, {"QDRANT_API_KEY": ""})

    assert result.returncode == 0, result.stderr
    assert "api key: not set" in result.stdout
    assert TEST_KEY not in result.stdout + result.stderr


@requires_docker
@pytest.mark.parametrize(
    ("shell_env", "root_env", "override_env"),
    [
        ({}, None, None),
        ({}, "QDRANT_HOST_BIND=0.0.0.0\n", None),
        ({}, f"QDRANT_API_KEY={TEST_KEY}\n", None),
        ({}, f"QDRANT__SERVICE__API_KEY={TEST_KEY}\n", None),
        ({}, f'QDRANT_HOST_BIND="0.0.0.0"\r\nQDRANT_API_KEY={TEST_KEY}\r\n', None),
        ({}, "", f"QDRANT_API_KEY={TEST_KEY}\n"),
        ({}, "QDRANT_API_KEY=FAKE-root-key\n", f"QDRANT_API_KEY={TEST_KEY}\n"),
        ({}, "QDRANT_API_KEY=FAKE-root-key\n", f"QDRANT__SERVICE__API_KEY={TEST_KEY}\n"),
        ({"QDRANT__SERVICE__API_KEY": TEST_KEY}, "", None),
        ({"QDRANT_API_KEY": TEST_KEY}, "", None),
        ({"QDRANT_API_KEY": ""}, f"QDRANT_API_KEY={TEST_KEY}\n", ""),
        (
            {"QDRANT__SERVICE__API_KEY": ""},
            "",
            f"QDRANT_API_KEY={TEST_KEY}\n",
        ),
        ({"QDRANT_HOST_BIND": "0.0.0.0"}, "", None),
    ],
    ids=[
        "nothing",
        "host-bind-in-root",
        "short-key-in-root",
        "long-key-in-root",
        "quoted-crlf-root",
        "key-only-in-override",
        "override-wins",
        "long-beats-short",
        "long-key-in-shell",
        "short-key-in-shell",
        "shell-empty-short",
        "shell-empty-long-falls-back",
        "host-bind-in-shell",
    ],
)
def test_check_matches_compose_render(
    tmp_path: Path, shell_env: dict, root_env: str | None, override_env: str | None
) -> None:
    """D-01 (инвариант): ``check`` == рендер ``compose config`` для тех же args.

    Сравниваются только состояния (``set/not set``, ``host bind``), значения
    ключа наружу не печатаются ни скриптом, ни тестом.
    """
    if root_env is not None:
        (tmp_path / ".env").write_text(root_env, encoding="utf-8")
    if override_env is not None:
        override = tmp_path / "deploy" / "qdrant" / ".env"
        override.parent.mkdir(parents=True, exist_ok=True)
        override.write_text(override_env, encoding="utf-8")

    check = _run_check(tmp_path, shell_env)
    render = _render_with_script_args(tmp_path, shell_env)

    assert check.returncode == 0, check.stderr
    assert render.returncode == 0, render.stderr

    rendered = json.loads(render.stdout)["services"]["qdrant"]
    rendered_key = rendered["environment"]["QDRANT__SERVICE__API_KEY"]
    rendered_binds = {port.get("host_ip") for port in rendered["ports"]}

    check_state = "set" if "api key: set" in check.stdout else "not set"
    assert check_state == ("set" if rendered_key else "not set"), check.stdout

    host_bind = next(
        line.split(": ", 1)[1] for line in check.stdout.splitlines() if line.startswith("host bind: ")
    )
    assert rendered_binds == {host_bind}, (check.stdout, rendered_binds)

    open_to_network = bool(rendered_binds - {"127.0.0.1", "localhost", "::1"})
    assert ("warning:" in check.stderr) == (
        open_to_network and rendered_key == ""
    ), check.stderr

    for secret in (TEST_KEY, "FAKE-root-key"):
        assert secret not in check.stdout + check.stderr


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
