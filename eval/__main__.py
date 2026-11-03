"""``python -m eval`` — точка входа CLI харнесса.

Тонкая обёртка над :func:`eval.cli.main`: ``python -m eval index ...``
эквивалентно ``python -m eval.cli index ...``. Тяжёлых импортов нет —
``eval.cli`` загружает контур только внутри обработчика команды.
"""

from __future__ import annotations

from eval.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
