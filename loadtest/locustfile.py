"""Replay a query stream against POST /v1/query and log one CSV row per request.

    STREAM_PATH=data/stream_default.jsonl RESULTS_CSV=results/run.csv \
      locust -f loadtest/locustfile.py --headless -u 20 -r 20 --host http://localhost:8000

Each user sends USER_RPS requests per second (default 1), so -u 20 is 20 req/s.
USER_RPS=0 removes the wait (max throughput, E3). The run ends when the stream is
exhausted or at --run-time. Single process only: the stream cursor is shared in memory.

Env: STREAM_PATH, RESULTS_CSV, USER_RPS, STREAM_LIMIT, BYPASS_CACHE=1, FORCE_MODEL=small|large.
"""

from __future__ import annotations

import csv
import itertools
import json
import os
import time
from pathlib import Path

import gevent
from locust import HttpUser, events, task
from locust.exception import StopUser

STREAM_PATH = os.environ.get("STREAM_PATH", "data/stream_default.jsonl")
RESULTS_CSV = os.environ.get("RESULTS_CSV", "results/loadtest.csv")
USER_RPS = float(os.environ.get("USER_RPS", "1"))
STREAM_LIMIT = int(os.environ.get("STREAM_LIMIT", "0"))
BYPASS_CACHE = os.environ.get("BYPASS_CACHE", "0") == "1"
FORCE_MODEL = os.environ.get("FORCE_MODEL") or None
REQUEST_TIMEOUT_S = float(os.environ.get("REQUEST_TIMEOUT_S", "180"))

COLUMNS = [
    "ts", "seq", "kind", "group_id", "prompt", "status", "ok", "source", "similarity",
    "matched_prompt", "latency_ms", "client_ms", "est_cost_usd", "cluster_id", "shard_nodes", "model", "complexity", "cache_node",
    "error",
]  # fmt: skip

_user_ids = itertools.count()
_state: dict = {"rows": None, "file": None, "writer": None, "done": False}


def _stream():
    with open(STREAM_PATH, encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if STREAM_LIMIT and i >= STREAM_LIMIT:
                return
            if line.strip():
                yield json.loads(line)


@events.test_start.add_listener
def _open(environment, **_):
    Path(RESULTS_CSV).parent.mkdir(parents=True, exist_ok=True)
    _state["file"] = open(RESULTS_CSV, "w", newline="", encoding="utf-8")  # noqa: SIM115
    _state["writer"] = csv.DictWriter(_state["file"], fieldnames=COLUMNS)
    _state["writer"].writeheader()
    _state["rows"] = _stream()
    _state["done"] = False


@events.test_stop.add_listener
def _close(environment, **_):
    if _state["file"]:
        _state["file"].close()
        _state["file"] = None


class StreamUser(HttpUser):
    """Sends USER_RPS requests per second on its own fixed schedule.

    User k of n fires at phase k/n of the interval, so n users give an evenly spaced
    stream. (Locust's constant_throughput lets users drift into the same instant, and
    the gateway then sees bursts instead of a steady rate.)
    """

    def on_start(self) -> None:
        if USER_RPS > 0:
            interval = 1.0 / USER_RPS
            n = max(self.environment.runner.target_user_count or 1, 1)
            phase = (next(_user_ids) % n) / n * interval
            gevent.sleep(phase)
            self._next_at = time.time()

    def wait_time(self) -> float:
        if USER_RPS <= 0:
            return 0.0
        self._next_at += 1.0 / USER_RPS
        now = time.time()
        if self._next_at < now - 5:  # far behind (slow server): do not fire a catch-up burst
            self._next_at = now
        return max(0.0, self._next_at - now)

    @task
    def query(self) -> None:
        row = next(_state["rows"], None)
        if row is None:
            if not _state["done"]:
                _state["done"] = True
                # Stream exhausted: end the run. From its own greenlet, because quit()
                # kills the user greenlets, including the one that would be calling it.
                gevent.spawn(self.environment.runner.quit)
            raise StopUser()

        body: dict = {"prompt": row["prompt"]}
        if BYPASS_CACHE:
            body["bypass_cache"] = True
        if FORCE_MODEL:
            body["force_model"] = FORCE_MODEL

        out = {
            "ts": round(time.time(), 3), "seq": row["seq"], "kind": row["kind"],
            "group_id": row["group_id"], "prompt": row["prompt"], "ok": 0,
        }  # fmt: skip
        t0 = time.perf_counter()
        with self.client.post(
            "/v1/query", json=body, name="/v1/query", timeout=REQUEST_TIMEOUT_S,
            catch_response=True,
        ) as resp:  # fmt: skip
            out["client_ms"] = round((time.perf_counter() - t0) * 1000, 2)
            out["status"] = resp.status_code or 0
            if resp.status_code == 200:
                data = resp.json()
                out.update(
                    ok=1, source=data["source"], similarity=data["similarity"],
                    matched_prompt=data["matched_prompt"], latency_ms=data["latency_ms"],
                    est_cost_usd=data["est_cost_usd"], cluster_id=data.get("cluster_id"), model=data.get("model"),
                    complexity=(data.get("classification") or {}).get("complexity"),
                    cache_node=(data.get("cache_node") or {}).get("node_id"),
                    shard_nodes="|".join(data["shard_nodes"]),
                )  # fmt: skip
                resp.success()
            else:
                out["error"] = (str(resp.error) if resp.error else resp.text)[:200]
                resp.failure(out["error"])
        if _state["writer"]:
            _state["writer"].writerow(out)
