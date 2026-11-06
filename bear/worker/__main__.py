"""Entrypoint: ``python -m bear.worker`` (REQ-B10).

Собирает граф по ``BEAR_PROFILE``, запускает ``IngestionWorker`` и
устанавливает обработчики SIGTERM/SIGINT для graceful shutdown. Логи не
содержат DSN, токенов и текста документов.
"""

from __future__ import annotations

import asyncio
import logging

from bear.composition import build_ingestion_worker, build_services
from bear.infrastructure.config import BearSettings

__all__ = ["main", "run"]


async def run(settings: BearSettings | None = None) -> None:
    settings = settings or BearSettings()
    services = await build_services(settings)
    try:
        worker = build_ingestion_worker(services)
        worker.install_signal_handlers()
        try:
            await worker.run_forever()
        finally:
            worker.restore_signal_handlers()
    finally:
        await services.aclose()


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    asyncio.run(run())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
