"""Anonymous visitor log and daily report, without models or databases."""

import json
import os
import tempfile
import unittest
from datetime import datetime
from unittest.mock import patch
from zoneinfo import ZoneInfo

from fastapi.testclient import TestClient

from api import app
from chatbot.rate_limit import RateLimiter
from chatbot.visitor_log import visitor_id
from chatbot.visitor_stats import daily


class VisitorLogTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "visitors.jsonl")
        self.patches = [
            patch.dict(os.environ, {"API_AUTH_TOKEN": "t", "VISITOR_LOG_PATH": self.path}),
            patch.object(app.state, "rate_limiter", RateLimiter(per_hour=1, per_day=100)),
            patch.object(app.state, "fast_answer", lambda q: "ok", create=True),
        ]
        for p in self.patches:
            p.start()
        self.client = TestClient(app)

    def tearDown(self):
        self.client.close()
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def post(self, headers=None, auth="Bearer t"):
        return self.client.post("/api/chat", json={"question": "hi"},
                                headers={"Authorization": auth, **(headers or {})})

    def records(self):
        with open(self.path) as handle:
            return [json.loads(line) for line in handle]

    def test_logs_anonymous_id_and_status_for_answers_limits_and_unidentified(self):
        self.post({"X-Real-IP": "203.0.113.9"})
        self.post({"X-Real-IP": "203.0.113.9"})  # over the 1/hour test limit
        self.post()
        self.post(auth="Bearer wrong")           # rejected before logging
        rows = self.records()
        self.assertEqual([r["status"] for r in rows], [200, 429, 200])
        self.assertEqual([r["source"] for r in rows], ["x-real-ip", "x-real-ip", "none"])
        self.assertEqual(rows[0]["visitor"], rows[1]["visitor"])
        self.assertIsNone(rows[2]["visitor"])
        with open(self.path) as handle:
            self.assertNotIn("203.0.113.9", handle.read())
        self.assertEqual(set(rows[0]), {"ts", "visitor", "source", "status"})  # no question text

    def test_ids_are_stable_distinct_and_keyed(self):
        self.assertEqual(visitor_id("ip:1.2.3.4"), visitor_id("ip:1.2.3.4"))
        self.assertNotEqual(visitor_id("ip:1.2.3.4"), visitor_id("ip:1.2.3.5"))
        default = visitor_id("ip:1.2.3.4")
        with patch.dict(os.environ, {"VISITOR_HASH_SECRET": "other"}):
            self.assertNotEqual(visitor_id("ip:1.2.3.4"), default)  # depends on the server secret
        self.assertIsNone(visitor_id(None))


class DailyReportTests(unittest.TestCase):
    def test_counts_unique_visitors_per_local_day(self):
        tz = ZoneInfo("America/Denver")
        lines = [json.dumps(r) for r in (
            {"ts": "2026-11-30T05:45:00+00:00", "visitor": "a", "status": 200},  # Nov 29 in Denver
            {"ts": "2026-11-30T19:00:00+00:00", "visitor": "a", "status": 200},
            {"ts": "2026-11-30T19:05:00+00:00", "visitor": "a", "status": 429},
            {"ts": "2026-11-30T19:10:00+00:00", "visitor": "b", "status": 200},
            {"ts": "2026-11-30T19:20:00+00:00", "visitor": None, "status": 200},
        )] + ["not json"]
        rows = daily(lines, tz, days=7, now=datetime(2026, 11, 30, 13, tzinfo=tz))
        nov29, nov30 = rows.values()
        self.assertEqual((len(nov29["visitors"]), nov29["questions"]), (1, 1))
        self.assertEqual((len(nov30["visitors"]), nov30["questions"], nov30["limited"], nov30["unidentified"]),
                         (2, 4, 1, 1))


if __name__ == "__main__":
    unittest.main()
