"""Part A, Task 2: ingest the tickets from the paginated, rate-limited (mock) service."""
import json
import os
import time

import requests

from mock_api import MockTicketAPI

MAX_FAILURES = 5


class ApiError(RuntimeError):
    """Raised on HTTP 400/401 (never retried). The status code is in the message."""

    def __init__(self, status):
        super().__init__("HTTP status %d from ticket API" % status)
        self.status = status


def fetch_all(api, per_page=50, sleep=time.sleep, send_auth=True):
    """Fetch every page of tickets. Returns (rows, stats).

    - 429: wait Retry-After (read by the exact key) if present, else 1, 2, 4, ... seconds
    - Timeout: wait 1, 2, 4, ... seconds
    - 5 consecutive failures on one page: RuntimeError
    - 400 / 401: RuntimeError with the status code, no retry
    Every wait goes through sleep(seconds). The token is never printed or logged.
    """
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    headers = {"Authorization": "Bearer " + token} if send_auth else {}
    stats = {"api_calls": 0, "pages_with_data": 0, "rate_limited_429": 0,
             "timeouts": 0, "waits": []}
    rows = []
    page = 1
    while True:
        failures = 0
        while True:
            stats["api_calls"] += 1
            try:
                resp = api.get(page=page, per_page=per_page, headers=headers)
            except requests.exceptions.Timeout:
                stats["timeouts"] += 1
                failures += 1
                if failures >= MAX_FAILURES:
                    raise RuntimeError("page %d failed %d times (timeout)" % (page, failures))
                wait = 2 ** (failures - 1)
                stats["waits"].append(wait)
                sleep(wait)
                continue
            if resp.status_code == 429:
                stats["rate_limited_429"] += 1
                failures += 1
                if failures >= MAX_FAILURES:
                    raise RuntimeError("page %d failed %d times (429)" % (page, failures))
                retry_after = resp.headers.get("Retry-After")  # exact key, exact capitalisation
                wait = float(retry_after) if retry_after is not None else 2 ** (failures - 1)
                stats["waits"].append(wait)
                sleep(wait)
                continue
            if resp.status_code in (400, 401):
                raise ApiError(resp.status_code)
            if not resp.ok:
                raise RuntimeError("unexpected HTTP status %d" % resp.status_code)
            break
        data = resp.json()
        if not data:  # the empty page ends the loop (it already counted as a call)
            break
        stats["pages_with_data"] += 1
        rows.extend(data)
        page += 1
    return rows, stats


def dedupe(rows):
    """Drop repeated ticket_id values, keeping the first."""
    seen, out = set(), []
    for r in rows:
        if r["ticket_id"] not in seen:
            seen.add(r["ticket_id"])
            out.append(r)
    return out


def probe_auth_failure():
    """Call a fresh API once without the header; return (status seen, whether we retried)."""
    api = MockTicketAPI()
    status = None
    try:
        fetch_all(api, sleep=lambda s: None, send_auth=False)
    except ApiError as e:
        status = e.status
    return status, api.calls > 1


def run_ingest(write_report=True):
    api = MockTicketAPI()
    rows, stats = fetch_all(api, per_page=50, sleep=lambda s: None)
    unique = dedupe(rows)
    status, retried = probe_auth_failure()
    total_wait = sum(stats["waits"])
    report = {
        "raw_rows_fetched": len(rows),
        "unique_tickets": len(unique),
        "duplicates_removed": len(rows) - len(unique),
        "api_calls": stats["api_calls"],
        "pages_with_data": stats["pages_with_data"],
        "rate_limited_429": stats["rate_limited_429"],
        "timeouts": stats["timeouts"],
        "simulated_wait_seconds": int(total_wait) if float(total_wait).is_integer() else total_wait,
        "auth_failure_status": status,
        "auth_failure_retried": retried,
    }
    if write_report:
        os.makedirs("outputs", exist_ok=True)
        with open("outputs/ingest_report.json", "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    return unique, report


if __name__ == "__main__":
    _, rep = run_ingest()
    print(rep)
