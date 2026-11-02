"""Общие фикстуры тестов ``eval/``.

Корень репозитория добавляется в ``sys.path``, чтобы ``import eval`` работал
и при запуске ``pytest eval/tests`` из любого каталога. Тесты не требуют
сети, весов и Qdrant (REQ-15, AC-9) — только stdlib и вендоренный BPE.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

#: ``eval/tests/conftest.py`` → ``eval/tests`` → ``eval`` → корень репозитория.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@pytest.fixture()
def repo_root() -> Path:
    """Корень репозитория (там же лежат ``eval/`` и ``rag_parser/``)."""
    return REPO_ROOT


@pytest.fixture()
def eval_paths(tmp_path: Path):
    """Пути харнесса внутри ``tmp_path``: ничего не пишется в репозиторий."""
    from eval.config import EvalPaths

    root = tmp_path / "eval"
    return EvalPaths(
        root=root,
        datasets=root / "datasets" / "local",
        results=root / "results",
    )


@pytest.fixture()
def eval_config(eval_paths):
    """``EvalConfig`` с путями в ``tmp_path`` (дефолтные значения остальных полей)."""
    from eval.config import EvalConfig

    return EvalConfig(paths=eval_paths)
