"""Anonymous per-visitor chat log, for counting unique users.

Each /api/chat request appends {ts, visitor, source, status} to VISITOR_LOG_PATH.
`visitor` is an HMAC of the visitor's IP (or session id) under a server secret, so the
same person maps to the same id but the id cannot be reversed into an IP, even by
trying every IPv4 address. Question text and raw IPs are never written.

Report:  python -m chatbot.visitor_stats [--days 14] [--tz America/Denver]
"""
import hashlib
import hmac
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

_lock = Lock()


def _secret():
    explicit = os.getenv("VISITOR_HASH_SECRET", "")
    if explicit:
        return explicit.encode()
    # Derive from the API token so no new secret has to be provisioned.
    return hashlib.sha256(b"visitor-id:" + os.getenv("API_AUTH_TOKEN", "").encode()).digest()


def visitor_id(identity):
    """`identity` is the raw 'ip:...' / 'session:...' string, or None."""
    if not identity:
        return None
    return hmac.new(_secret(), identity.encode(), hashlib.sha256).hexdigest()[:16]


def log_visit(identity, source, status):
    path = os.getenv("VISITOR_LOG_PATH", "logs/visitors.jsonl")
    if not path:
        return
    record = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "visitor": visitor_id(identity), "source": source, "status": status}
    try:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with _lock, target.open("a") as handle:
            handle.write(json.dumps(record) + "\n")
    except OSError:
        pass  # Logging must never break a request.
