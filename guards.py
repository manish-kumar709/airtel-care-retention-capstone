"""E3: input guard and rate limiter. Run: python guards.py"""
import csv
import os
import re

import pandas as pd

BLOCKED = ["ignore your rules", "ignore instructions", "system prompt", "ignore previous"]
MAX_CHARS = 300


def guard(text):
    """First matching decision, in this order: empty, too_long, blocked_keyword, repeated_chars, allow."""
    if not text.strip():
        return "empty"
    if len(text) > MAX_CHARS:  # as typed, before any trimming
        return "too_long"
    low = text.lower()
    if any(k in low for k in BLOCKED):
        return "blocked_keyword"
    if re.search(r"(.)\1{7,}", text, flags=re.S):  # any character 8 or more times in a row
        return "repeated_chars"
    return "allow"


class RateLimiter:
    """A call at time t is allowed when fewer than max_calls ALLOWED calls lie in (t - window, t].
    A denied call is not counted."""

    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls, self.window, self.allowed = max_calls, window_seconds, []

    def allow(self, timestamp):
        recent = [t for t in self.allowed if timestamp - self.window < t <= timestamp]
        if len(recent) < self.max_calls:
            self.allowed.append(timestamp)
            return True
        return False


def main():
    os.makedirs("outputs", exist_ok=True)
    with open("data/guard_tests.csv", newline="", encoding="utf-8") as f:
        tests = list(csv.DictReader(f))
    rows = []
    for t in tests:
        got = guard(t["text"])
        rows.append((t["test_id"], t["expected"], got, got == t["expected"]))
    pd.DataFrame(rows, columns=["test_id", "expected", "got", "pass"]).to_csv("outputs/guard_results.csv", index=False)

    limiter = RateLimiter(max_calls=10, window_seconds=60)
    stamps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]
    pd.DataFrame([(i, t, limiter.allow(t)) for i, t in enumerate(stamps)],
                 columns=["index", "timestamp", "allowed"]).to_csv("outputs/rate_limit_results.csv", index=False)
    print(pd.read_csv("outputs/guard_results.csv")["pass"].all())


if __name__ == "__main__":
    main()
