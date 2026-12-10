"""Per-user sliding-window rate limits for /api/chat.

All traffic reaches this API through one SSH tunnel from the drugcentral.org server,
so the TCP peer address is the same for every visitor. A user is therefore identified
from what that server forwards, in order of preference:

1. X-Real-IP, then X-Forwarded-For (counting API_FORWARDED_HOPS entries from the right),
2. the chat session_id,
3. otherwise the request is not limited (and logged), so a frontend that forwards
   nothing never collapses every visitor into one shared bucket.

Forwarded headers are trusted because only the bearer-authenticated drugcentral.org
server can reach the API. Keys are hashed; raw IPs and session ids are never stored.
State is in memory, which matches the single uvicorn worker; a restart clears it.
"""
import hashlib
import math
import os
from collections import deque
from threading import Lock
from time import monotonic

HOUR = 3600
DAY = 86400


def _int_env(name, default):
    try:
        return max(0, int(os.getenv(name, default)))
    except ValueError:
        return default


def client_identity(headers, session_id):
    """Return (raw identity, source) for the visitor, or (None, 'none'). Never log the raw value."""
    real_ip = headers.get("x-real-ip", "").strip()
    if real_ip:
        return "ip:" + real_ip, "x-real-ip"
    forwarded = [part.strip() for part in headers.get("x-forwarded-for", "").split(",") if part.strip()]
    if forwarded:
        hops = max(1, _int_env("API_FORWARDED_HOPS", 1))
        return "ip:" + forwarded[-min(hops, len(forwarded))], "x-forwarded-for"
    if session_id:
        return "session:" + str(session_id), "session"
    return None, "none"


def client_key(headers, session_id):
    """Return (hashed key, source) for the visitor, or (None, 'none')."""
    identity, source = client_identity(headers, session_id)
    return (_hash(identity) if identity else None), source


def _hash(value):
    return hashlib.sha256(value.encode()).hexdigest()[:32]


class RateLimiter:
    """Allows `per_hour` and `per_day` requests per key over rolling windows (0 disables a window)."""

    def __init__(self, per_hour=10, per_day=100, clock=monotonic, max_keys=100_000):
        self.per_hour, self.per_day = per_hour, per_day
        self.clock, self.max_keys = clock, max_keys
        self.hits = {}
        self.lock = Lock()
        self._last_sweep = clock()

    @classmethod
    def from_env(cls):
        return cls(_int_env("API_RATE_LIMIT_PER_HOUR", 10), _int_env("API_RATE_LIMIT_PER_DAY", 100))

    def check(self, key):
        """Record a request for `key`. Returns 0 if allowed, else seconds until it would be."""
        if key is None or not (self.per_hour or self.per_day):
            return 0
        now = self.clock()
        with self.lock:
            self._sweep(now)
            hits = self.hits.setdefault(key, deque())
            while hits and now - hits[0] >= DAY:
                hits.popleft()
            wait = 0.0
            if self.per_day and len(hits) >= self.per_day:
                wait = max(wait, hits[-self.per_day] + DAY - now)
            if self.per_hour:
                recent = sum(1 for t in hits if now - t < HOUR)
                if recent >= self.per_hour:
                    wait = max(wait, hits[-self.per_hour] + HOUR - now)
            if wait > 0:
                return max(1, math.ceil(wait))
            hits.append(now)
            return 0

    def _sweep(self, now):
        # Drop idle keys every few minutes, and the stalest ones if the map grows too large.
        if now - self._last_sweep < 300 and len(self.hits) < self.max_keys:
            return
        self._last_sweep = now
        for key in [k for k, h in self.hits.items() if not h or now - h[-1] >= DAY]:
            del self.hits[key]
        if len(self.hits) >= self.max_keys:
            for key in sorted(self.hits, key=lambda k: self.hits[k][-1])[: len(self.hits) - self.max_keys // 2]:
                del self.hits[key]
