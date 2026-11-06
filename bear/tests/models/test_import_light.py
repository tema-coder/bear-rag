"""Лёгкий импорт реестра: ML-стек не должен грузиться (AC S1-T2)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
HEAVY_MODULES = ("torch", "transformers", "sentence_transformers", "qdrant_client", "sqlalchemy")


def test_import_models_package_does_not_load_ml_stack() -> None:
    code = (
        "import sys\n"
        "import bear.infrastructure.models\n"
        "heavy = [name for name in "
        f"{HEAVY_MODULES!r} if name in sys.modules]\n"
        "print(';'.join(heavy))\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "", (
        "bear.infrastructure.models imported heavy modules: " + result.stdout.strip()
    )


def test_import_domain_remains_light_after_models_package() -> None:
    code = (
        "import sys\n"
        "import bear.infrastructure.models\n"
        "import bear.domain\n"
        "heavy = [name for name in "
        f"{HEAVY_MODULES!r} if name in sys.modules]\n"
        "print(';'.join(heavy))\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == ""
