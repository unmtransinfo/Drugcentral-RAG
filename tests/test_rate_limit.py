"""Per-user /api/chat rate limits without models or databases."""

import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from api import app
from chatbot.rate_limit import DAY, HOUR, RateLimiter, client_key


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class RateLimiterTests(unittest.TestCase):
    def test_hourly_limit_and_retry_after(self):
        clock = Clock()
        limiter = RateLimiter(per_hour=10, per_day=100, clock=clock)
        for _ in range(10):
            self.assertEqual(limiter.check("a"), 0)
            clock.now += 60
        # 10 hits at t=1000..1540; the oldest leaves the hour window at t=4600.
        self.assertEqual(limiter.check("a"), 4600 - clock.now)
        self.assertEqual(limiter.check("b"), 0)  # other users unaffected
        clock.now = 4600
        self.assertEqual(limiter.check("a"), 0)

    def test_rejected_requests_do_not_count(self):
        clock = Clock()
        limiter = RateLimiter(per_hour=2, per_day=100, clock=clock)
        limiter.check("a"), limiter.check("a")
        for _ in range(5):
            self.assertGreater(limiter.check("a"), 0)
        clock.now += HOUR
        self.assertEqual(limiter.check("a"), 0)

    def test_daily_limit(self):
        clock = Clock()
        limiter = RateLimiter(per_hour=10, per_day=100, clock=clock)
        for _ in range(10):
            for _ in range(10):
                self.assertEqual(limiter.check("a"), 0)
            clock.now += HOUR
        start = 1000.0
        self.assertEqual(limiter.check("a"), int(start + DAY - clock.now))
        clock.now = start + DAY
        self.assertEqual(limiter.check("a"), 0)

    def test_zero_disables_and_none_key_is_unlimited(self):
        self.assertEqual(RateLimiter(0, 0).check("a"), 0)
        limiter = RateLimiter(per_hour=1, per_day=1)
        for _ in range(5):
            self.assertEqual(limiter.check(None), 0)

    def test_client_key_preference_and_hashing(self):
        sid = "00000000-0000-0000-0000-000000000001"
        real, src = client_key({"x-real-ip": "1.2.3.4", "x-forwarded-for": "9.9.9.9"}, sid)
        self.assertEqual(src, "x-real-ip")
        self.assertNotIn("1.2.3.4", real)
        fwd, src = client_key({"x-forwarded-for": "6.6.6.6, 1.2.3.4"}, sid)
        self.assertEqual((fwd, src), (real, "x-forwarded-for"))  # rightmost hop by default
        with patch.dict(os.environ, {"API_FORWARDED_HOPS": "2"}):
            self.assertNotEqual(client_key({"x-forwarded-for": "6.6.6.6, 1.2.3.4"}, None)[0], real)
        self.assertEqual(client_key({}, sid)[1], "session")
        self.assertEqual(client_key({}, None), (None, "none"))


class ChatEndpointLimitTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.env = patch.dict(os.environ, {"API_AUTH_TOKEN": "t"})
        self.env.start()
        self.limiter = patch.object(app.state, "rate_limiter", RateLimiter(per_hour=2, per_day=100))
        self.limiter.start()
        self.fast = patch.object(app.state, "fast_answer", lambda q: "ok", create=True)
        self.fast.start()

    def tearDown(self):
        for p in (self.fast, self.limiter, self.env):
            p.stop()
        self.client.close()

    def post(self, headers=None, **body):
        return self.client.post("/api/chat", json={"question": "hi", **body},
                                headers={"Authorization": "Bearer t", **(headers or {})})

    def test_429_with_retry_after_per_user(self):
        user = {"X-Forwarded-For": "1.2.3.4"}
        self.assertEqual(self.post(user).status_code, 200)
        self.assertEqual(self.post(user).status_code, 200)
        response = self.post(user)
        self.assertEqual(response.status_code, 429)
        self.assertEqual(response.json(), {"detail": "Too many requests. Please try again later."})
        self.assertGreater(int(response.headers["Retry-After"]), 3500)
        self.assertEqual(self.post({"X-Forwarded-For": "5.6.7.8"}).status_code, 200)

    def test_unauthenticated_requests_do_not_consume_quota(self):
        for _ in range(5):
            self.assertEqual(self.client.post("/api/chat", json={"question": "hi"},
                                              headers={"X-Real-IP": "1.1.1.1"}).status_code, 401)
        self.assertEqual(self.post({"X-Real-IP": "1.1.1.1"}).status_code, 200)

    def test_requests_without_identity_are_not_limited(self):
        for _ in range(5):
            self.assertEqual(self.post().status_code, 200)


if __name__ == "__main__":
    unittest.main()
