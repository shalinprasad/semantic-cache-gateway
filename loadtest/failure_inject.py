"""Stop and start a cache node on a schedule, and log when it happened.

    python -m loadtest.failure_inject --target cache-node-2 --node-id node-2 \
        --stop-at 120 --start-at 210 --events-csv results/e5/run.events.csv

Defaults run `docker stop/start <target>`. --stop-cmd / --start-cmd replace them
(e.g. for a stack that runs as local processes); "{target}" is substituted.
"""

from __future__ import annotations

import argparse
import csv
import json
import shlex
import subprocess
import time
from pathlib import Path

import httpx

EVENT_COLUMNS = ["ts", "event", "node", "detail"]


def node_stats(gateway: str, node_id: str) -> dict:
    """What the gateway knows about the node right now (entries, hits, ...)."""
    try:
        nodes = httpx.get(f"{gateway}/admin/nodes", timeout=5).json()["nodes"]
        return next((n for n in nodes if n["node_id"] == node_id), {})
    except (httpx.HTTPError, KeyError, ValueError):
        return {}


def run_schedule(
    target: str,
    node_id: str,
    stop_at_s: float,
    start_at_s: float,
    events_csv: str | Path,
    gateway: str = "http://localhost:8000",
    stop_cmd: str = "docker stop {target}",
    start_cmd: str = "docker start {target}",
) -> None:
    t0 = time.time()
    events_csv = Path(events_csv)
    events_csv.parent.mkdir(parents=True, exist_ok=True)
    with events_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=EVENT_COLUMNS)
        writer.writeheader()
        for at_s, event, cmd in (
            (stop_at_s, "node_stop", stop_cmd),
            (start_at_s, "node_start", start_cmd),
        ):
            time.sleep(max(0.0, t0 + at_s - time.time()))
            detail = node_stats(gateway, node_id) if event == "node_stop" else {}
            ts = time.time()
            proc = subprocess.run(
                shlex.split(cmd.format(target=target)), capture_output=True, text=True
            )
            if proc.returncode != 0:
                detail["command_error"] = (proc.stderr or proc.stdout).strip()[:200]
            writer.writerow(
                {"ts": round(ts, 3), "event": event, "node": node_id, "detail": json.dumps(detail)}
            )
            fh.flush()
            print(f"[failure_inject] t+{ts - t0:.1f}s {event} {node_id} rc={proc.returncode}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--target", default="cache-node-2", help="container (or process) name")
    ap.add_argument("--node-id", default="node-2")
    ap.add_argument("--stop-at", type=float, default=120, help="seconds after start")
    ap.add_argument("--start-at", type=float, default=210)
    ap.add_argument("--events-csv", required=True)
    ap.add_argument("--gateway", default="http://localhost:8000")
    ap.add_argument("--stop-cmd", default="docker stop {target}")
    ap.add_argument("--start-cmd", default="docker start {target}")
    a = ap.parse_args()
    run_schedule(a.target, a.node_id, a.stop_at, a.start_at, a.events_csv, a.gateway,
                 a.stop_cmd, a.start_cmd)  # fmt: skip


if __name__ == "__main__":
    main()
