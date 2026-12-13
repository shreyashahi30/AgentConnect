"""Redis Streams worker process (only needed when EVENT_BUS=redis).

    python -m backend.worker            # consume forever
    python -m backend.worker --once     # process pending messages and exit

Run several copies with different --name values to scale out; the consumer group
spreads messages across them.
"""
from __future__ import annotations

import argparse
import logging
import socket

from backend.config import get_settings
from backend.database import init_db
from backend.events import RedisStreamsEventBus
from backend.services.pipeline import register_handlers


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default=f"worker-{socket.gethostname()}")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    s = get_settings()
    logging.basicConfig(level=s.log_level)
    init_db()
    bus = RedisStreamsEventBus(s.redis_url, s.redis_stream)
    register_handlers(bus)
    logging.info("Worker %s consuming %s", args.name, s.redis_stream)
    bus.consume(args.name, once=args.once)


if __name__ == "__main__":
    main()
