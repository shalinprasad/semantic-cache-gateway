"""Run the gateway and cache nodes as local processes (no Docker).

    python -m loadtest.local_stack up                 # gateway :8000, nodes :8101-8103; Ctrl-C stops
    python -m loadtest.local_stack stop-node node-2   # kill one node (failure injection)
    python -m loadtest.local_stack start-node node-2  # bring it back, empty

Used by the integration tests, and handy on a laptop without Docker. Prometheus, Grafana
and Jaeger are not started. Extra settings come from the environment (LLM__MODE=recorded ...).
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx

STATE_DIR = Path("results/.local_stack")


class LocalStack:
    def __init__(
        self,
        gateway_port: int = 8000,
        node_base_port: int = 8101,
        n_nodes: int = 3,
        env: dict[str, str] | None = None,
        state_dir: Path | None = None,
    ):
        self.gateway_port = gateway_port
        self.node_ports = {f"node-{i + 1}": node_base_port + i for i in range(n_nodes)}
        self.env = env or {}
        # One directory of pid files and logs per stack, so two stacks can run side by side.
        self.state_dir = Path(state_dir) if state_dir else STATE_DIR / str(gateway_port)
        self.gateway_url = f"http://localhost:{gateway_port}"
        self._gateway: subprocess.Popen | None = None

    # ---- processes --------------------------------------------------------

    def _spawn(self, name: str, module: str, env: dict[str, str]) -> subprocess.Popen:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        log = (self.state_dir / f"{name}.log").open("ab")
        proc = subprocess.Popen(
            [sys.executable, "-m", module],
            env=os.environ | self.env | env,
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
        )  # fmt: skip
        (self.state_dir / f"{name}.pid").write_text(str(proc.pid))
        return proc

    def _kill(self, name: str) -> None:
        pid_file = self.state_dir / f"{name}.pid"
        if not pid_file.exists():
            return
        pid = int(pid_file.read_text())
        try:
            os.kill(pid, signal.SIGKILL)  # a crash, not a graceful shutdown
        except ProcessLookupError:
            pass
        try:
            os.waitpid(pid, 0)  # reap it if it is our child
        except ChildProcessError:
            pass
        pid_file.unlink()

    @staticmethod
    def _wait_healthy(url: str, timeout_s: float) -> None:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            try:
                if httpx.get(f"{url}/health", timeout=1).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.2)
        raise TimeoutError(f"{url} did not become healthy in {timeout_s:.0f}s")

    def node_url(self, node_id: str) -> str:
        return f"http://localhost:{self.node_ports[node_id]}"

    def start_node(self, node_id: str, wait: bool = True) -> None:
        port = self.node_ports[node_id]
        self._spawn(node_id, "cache_node.main", {"NODE_ID": node_id, "PORT": str(port)})
        if wait:
            self._wait_healthy(self.node_url(node_id), 30)

    def stop_node(self, node_id: str) -> None:
        self._kill(node_id)

    def start(self) -> LocalStack:
        for node_id in self.node_ports:
            self.start_node(node_id, wait=False)
        for node_id in self.node_ports:
            self._wait_healthy(self.node_url(node_id), 30)
        nodes = ",".join(f"{n}=http://localhost:{p}" for n, p in self.node_ports.items())
        self._gateway = self._spawn(
            "gateway", "gateway.main",
            {"GATEWAY_PORT": str(self.gateway_port), "CACHE_NODES": nodes},
        )  # fmt: skip
        self._wait_healthy(self.gateway_url, 180)  # loading the embedding model takes a while
        return self

    def stop(self) -> None:
        self._kill("gateway")
        for node_id in self.node_ports:
            self._kill(node_id)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["up", "stop-node", "start-node", "down"])
    ap.add_argument("node", nargs="?", help="node id for stop-node / start-node")
    ap.add_argument("--gateway-port", type=int, default=8000)
    ap.add_argument("--node-base-port", type=int, default=8101)
    ap.add_argument("--nodes", type=int, default=3)
    args = ap.parse_args()
    stack = LocalStack(args.gateway_port, args.node_base_port, args.nodes)

    if args.command == "up":
        stack.start()
        print(f"gateway {stack.gateway_url}  nodes {stack.node_ports}  logs {stack.state_dir}/")

        def interrupt(*_):
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, interrupt)
        try:
            while True:  # not signal.pause(): a killed child (SIGCHLD) must not end the stack
                time.sleep(1)
        except KeyboardInterrupt:
            pass
        finally:
            stack.stop()
    elif args.command == "down":
        stack.stop()
    elif args.command == "stop-node":
        stack.stop_node(args.node)
    else:
        stack.start_node(args.node)


if __name__ == "__main__":
    main()
