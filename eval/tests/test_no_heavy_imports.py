"""REQ-17/TECH-4: импорт ``eval`` не поднимает тяжёлый ML-стек.

Проверка выполняется в отдельном процессе: ``sys.modules`` основного процесса
загрязнён самим pytest и ``rag_parser``-тестами, поэтому subprocess —
единственный достоверный способ.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import eval as eval_package

#: Модули, которых не должно быть в ``sys.modules`` после импорта ``eval``.
HEAVY_MODULES = ("torch", "transformers", "qdrant_client", "numpy")

#: Парсеры документов не должны импортироваться на импорте конфига (REQ-17).
PARSER_MODULES = ("dedoc", "docling")

REPO_ROOT = Path(__file__).resolve().parents[2]

_SCRIPT = """
import sys
sys.path.insert(0, {root!r})
import eval as eval_package
import eval.config
import eval.io.jsonl
import eval.text.normalize
import eval.text.tokens
heavy = [name for name in {heavy!r} if name in sys.modules]
if heavy:
    raise SystemExit("heavy modules imported: " + ",".join(heavy))
parsers = [name for name in {parsers!r} if name in sys.modules]
if parsers:
    raise SystemExit("parser modules imported: " + ",".join(parsers))
print(eval_package.__version__)
"""


def _run_isolated_import(tmp_path: Path) -> subprocess.CompletedProcess[str]:
    script = _SCRIPT.format(
        root=str(REPO_ROOT),
        heavy=list(HEAVY_MODULES),
        parsers=list(PARSER_MODULES),
    )
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    env["PYTHONPATH"] = str(REPO_ROOT)
    return subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        cwd=str(tmp_path),
        env=env,
        timeout=120,
        check=False,
    )


def test_eval_import_has_no_heavy_dependencies(tmp_path: Path) -> None:
    result = _run_isolated_import(tmp_path)
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert result.stdout.strip() == eval_package.__version__


def test_eval_package_exposes_version_only() -> None:
    assert eval_package.__version__ == "0.1.0"
    assert eval_package.__all__ == ["__version__"]
    # Сам пакет остаётся лёгким и в процессе pytest: подмодули не реэкспортируются.
    assert "eval.config" not in dir(eval_package)
