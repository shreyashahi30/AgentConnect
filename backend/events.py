"""Event bus abstraction.

    inline  - handlers run synchronously inside the publishing request (tests, debugging)
    thread  - in-process queue + background worker thread (default local mode, no Redis)
    redis   - Redis Streams (XADD); a separate worker process consumes with a consumer
              group (python -m backend.worker). Survives API restarts; scales horizontally.

Handlers receive (event_type, payload) and open their own DB session. They must be
idempotent because the redis mode is at-least-once.
"""
from __future__ import annotations

import json
import logging
import queue
import threading
import time
from collections import defaultdict
from typing import Callable

from backend.config import get_settings

logger = logging.getLogger(__name__)
Handler = Callable[[str, dict], None]


class EventBus:
    name = "base"

    def __init__(self):
        self.handlers: dict[str, list[Handler]] = defaultdict(list)

    def subscribe(self, event_type: str, handler: Handler) -> None:
        if handler not in self.handlers[event_type]:
            self.handlers[event_type].append(handler)

    def dispatch(self, event_type: str, payload: dict) -> None:
        for h in self.handlers.get(event_type, []):
            try:
                h(event_type, payload)
            except Exception:
                logger.exception("Handler %s failed for %s", getattr(h, "__name__", h), event_type)

    def publish(self, event_type: str, payload: dict) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def drain(self, timeout: float = 30.0) -> bool:
        return True

    def stop(self) -> None:
        pass


class InlineEventBus(EventBus):
    name = "inline"

    def publish(self, event_type: str, payload: dict) -> None:
        self.dispatch(event_type, payload)


class ThreadedEventBus(EventBus):
    name = "thread"

    def __init__(self):
        super().__init__()
        self._q: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    def _ensure_worker(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="agentconnect-events", daemon=True)
            self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                event_type, payload = self._q.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                self.dispatch(event_type, payload)
            finally:
                self._q.task_done()

    def publish(self, event_type: str, payload: dict) -> None:
        self._ensure_worker()
        self._q.put((event_type, payload))

    def drain(self, timeout: float = 30.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._q.unfinished_tasks == 0:
                return True
            time.sleep(0.05)
        return False

    def stop(self) -> None:
        self._stop.set()


class RedisStreamsEventBus(EventBus):
    name = "redis"
    GROUP = "agentconnect-workers"

    def __init__(self, url: str, stream: str, client=None):
        super().__init__()
        if client is None:
            import redis  # optional dependency
            client = redis.Redis.from_url(url, decode_responses=True)
        self.r = client
        self.stream = stream
        try:
            self.r.xgroup_create(self.stream, self.GROUP, id="0", mkstream=True)
        except Exception as exc:  # BUSYGROUP: already exists
            if "BUSYGROUP" not in str(exc):
                raise

    def publish(self, event_type: str, payload: dict) -> None:
        self.r.xadd(self.stream, {"type": event_type, "payload": json.dumps(payload, default=str)}, maxlen=100_000)

    def consume(self, consumer: str, *, block_ms: int = 5000, count: int = 10, once: bool = False) -> int:
        """Worker loop: read new messages, dispatch, XACK. Returns messages processed (when once=True)."""
        processed = 0
        while True:
            # first reclaim our own un-acked messages (crash recovery), then new ones
            for start in ("0", ">"):
                resp = self.r.xreadgroup(self.GROUP, consumer, {self.stream: start}, count=count,
                                         block=None if start == "0" else block_ms)
                for _stream, messages in resp or []:
                    for msg_id, fields in messages:
                        self.dispatch(fields["type"], json.loads(fields["payload"]))
                        self.r.xack(self.stream, self.GROUP, msg_id)
                        processed += 1
            if once:
                return processed


_bus: EventBus | None = None


def get_event_bus() -> EventBus:
    global _bus
    if _bus is None:
        s = get_settings()
        if s.event_bus == "inline":
            _bus = InlineEventBus()
        elif s.event_bus == "redis":
            try:
                _bus = RedisStreamsEventBus(s.redis_url, s.redis_stream)
            except Exception as exc:
                logger.warning("Redis unavailable (%s); falling back to in-process thread bus", exc)
                _bus = ThreadedEventBus()
        else:
            _bus = ThreadedEventBus()
        from backend.services.pipeline import register_handlers
        register_handlers(_bus)
    return _bus


def set_event_bus(bus: EventBus | None) -> None:
    global _bus
    if _bus is not None and bus is not _bus:
        _bus.stop()
    _bus = bus
    if bus is not None:
        from backend.services.pipeline import register_handlers
        register_handlers(bus)
