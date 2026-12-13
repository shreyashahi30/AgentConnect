"""Signed webhook delivery with retries, exponential backoff, SSRF guard and a circuit breaker.

Signature scheme (Stripe-style):
    X-AgentConnect-Timestamp: <unix seconds>
    X-AgentConnect-Signature: sha256=<hex HMAC-SHA256(secret, f"{timestamp}.{raw_body}")>
Receivers verify with ``verify_signature`` and reject stale timestamps (replay protection).
"""
from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import logging
import random
import socket
import threading
import time
from dataclasses import dataclass
from typing import Callable
from urllib.parse import urlparse

import httpx

from backend.config import get_settings

logger = logging.getLogger(__name__)


def sign_payload(secret: str, timestamp: int, body: bytes) -> str:
    mac = hmac.new(secret.encode("utf-8"), f"{timestamp}.".encode("utf-8") + body, hashlib.sha256)
    return "sha256=" + mac.hexdigest()


def verify_signature(secret: str, body: bytes, timestamp: str | int, signature: str,
                     tolerance_seconds: int | None = None, now: float | None = None) -> bool:
    tolerance = get_settings().webhook_signature_tolerance_seconds if tolerance_seconds is None else tolerance_seconds
    try:
        ts = int(timestamp)
    except (TypeError, ValueError):
        return False
    if abs((now or time.time()) - ts) > tolerance:
        return False
    expected = sign_payload(secret, ts, body)
    return hmac.compare_digest(expected, signature or "")


class WebhookURLRejected(ValueError):
    pass


def validate_webhook_url(url: str) -> None:
    """Block non-HTTPS and internal targets (SSRF) unless explicitly allowed for local dev."""
    s = get_settings()
    parsed = urlparse(url)
    if parsed.scheme not in ("https", "http"):
        raise WebhookURLRejected("Webhook URL must be http(s)")
    if parsed.scheme == "http" and not s.webhook_allow_http:
        raise WebhookURLRejected("Webhook URL must use https (set WEBHOOK_ALLOW_HTTP=true for local dev)")
    host = parsed.hostname or ""
    if not host:
        raise WebhookURLRejected("Webhook URL has no host")
    if s.webhook_allow_private_hosts:
        return
    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))
    except socket.gaierror as exc:
        raise WebhookURLRejected(f"Cannot resolve webhook host {host}") from exc
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            raise WebhookURLRejected(f"Webhook host {host} resolves to a non-public address")


class CircuitBreaker:
    """Per-host breaker: after N consecutive failures, fail fast for a cool-down period."""

    def __init__(self, threshold: int, reset_seconds: float):
        self.threshold = threshold
        self.reset_seconds = reset_seconds
        self._state: dict[str, tuple[int, float | None]] = {}
        self._lock = threading.Lock()

    def allow(self, host: str) -> bool:
        with self._lock:
            failures, opened = self._state.get(host, (0, None))
            if opened is None:
                return True
            if time.monotonic() - opened >= self.reset_seconds:  # half-open: let one try through
                self._state[host] = (failures, None)
                return True
            return False

    def record(self, host: str, success: bool) -> None:
        with self._lock:
            failures, _ = self._state.get(host, (0, None))
            if success:
                self._state[host] = (0, None)
            else:
                failures += 1
                opened = time.monotonic() if failures >= self.threshold else None
                self._state[host] = (failures, opened)


@dataclass
class DeliveryResult:
    success: bool
    attempts: int
    status_code: int | None = None
    error: str | None = None


_breaker: CircuitBreaker | None = None


def get_breaker() -> CircuitBreaker:
    global _breaker
    if _breaker is None:
        s = get_settings()
        _breaker = CircuitBreaker(s.webhook_circuit_failure_threshold, s.webhook_circuit_reset_seconds)
    return _breaker


def reset_breaker() -> None:
    global _breaker
    _breaker = None


def deliver(url: str, secret: str, payload: dict, *, client: httpx.Client | None = None,
            sleep: Callable[[float], None] = time.sleep) -> DeliveryResult:
    s = get_settings()
    try:
        validate_webhook_url(url)
    except WebhookURLRejected as exc:
        return DeliveryResult(False, 0, error=f"rejected: {exc}")
    host = urlparse(url).hostname or ""
    breaker = get_breaker()
    if not breaker.allow(host):
        return DeliveryResult(False, 0, error="circuit open: host is failing, delivery deferred")

    body = json.dumps(payload, separators=(",", ":"), default=str).encode("utf-8")
    own_client = client is None
    client = client or httpx.Client(timeout=s.webhook_timeout_seconds, follow_redirects=False)
    last_error, status_code, attempt = None, None, 0
    try:
        for attempt in range(1, s.webhook_max_attempts + 1):
            ts = int(time.time())
            headers = {
                "Content-Type": "application/json",
                "User-Agent": "AgentConnect-Webhooks/1.0",
                "X-AgentConnect-Event": str(payload.get("event", "notification.created")),
                "X-AgentConnect-Delivery": str(payload.get("delivery_id", "")),
                "X-AgentConnect-Timestamp": str(ts),
                "X-AgentConnect-Signature": sign_payload(secret, ts, body),
            }
            try:
                resp = client.post(url, content=body, headers=headers)
                status_code = resp.status_code
                if 200 <= resp.status_code < 300:
                    breaker.record(host, True)
                    return DeliveryResult(True, attempt, status_code)
                last_error = f"HTTP {resp.status_code}"
                if 400 <= resp.status_code < 500 and resp.status_code != 429:
                    break  # client error: retrying will not help
            except httpx.HTTPError as exc:
                last_error = f"{type(exc).__name__}: {exc}"
            if attempt < s.webhook_max_attempts:
                delay = s.webhook_backoff_base_seconds * (2 ** (attempt - 1))
                sleep(delay + random.uniform(0, delay * 0.25))  # exponential backoff + jitter
    finally:
        if own_client:
            client.close()
    breaker.record(host, False)
    return DeliveryResult(False, attempt, status_code, last_error)
