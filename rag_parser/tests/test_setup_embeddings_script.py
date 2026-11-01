"""Офлайн-проверки ``deploy/scripts/setup-embeddings.sh`` (M-03, AC-5).

Скрипт — исполняемый артефакт компенсации дрейфа ``numpy`` (chonkie 1.7.0
требует numpy>=2, рабочий venv — 1.26.4). Здесь проверяется ровно то, что
можно проверить без сети:

* синтаксис ``bash -n``;
* режим ``--check-only`` импортирует ML-стек и печатает версии, exit 0 на
  рабочем venv (numpy 1.26.4);
* режим ``install`` в тестах не запускается — он ходит в сеть.

Тесты пропускаются, если ML-стек или ожидаемый numpy недоступны в текущем
интерпретаторе: тогда smoke-контракт скрипта проверить нечем.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "deploy" / "scripts" / "setup-embeddings.sh"

ML_MODULES = ("numpy", "torch", "transformers", "chonkie", "tokie")


def _expected_environment() -> bool:
    if not SCRIPT.is_file():
        return False
    if any(importlib.util.find_spec(name) is None for name in ML_MODULES):
        return False
    import numpy

    return numpy.__version__ == "1.26.4"


pytestmark = pytest.mark.skipif(
    not _expected_environment(),
    reason="ML-стек с numpy 1.26.4 недоступен: smoke-контракт не проверить",
)


def test_script_has_no_bash_syntax_errors() -> None:
    result = subprocess.run(
        ["bash", "-n", str(SCRIPT)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


def test_check_only_reports_versions_without_install() -> None:
    result = subprocess.run(
        [str(SCRIPT), "--check-only", "--python", sys.executable],
        capture_output=True,
        text=True,
        timeout=300,
    )

    assert result.returncode == 0, result.stderr
    assert "numpy 1.26.4" in result.stdout
    for module_name in ("torch", "transformers", "chonkie", "tokie"):
        assert any(
            line.startswith(f"{module_name} ") for line in result.stdout.splitlines()
        ), result.stdout
    assert "tiktoken cl100k_base cached:" in result.stdout
