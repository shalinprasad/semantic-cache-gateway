"""Integration tests against real services with RecordedAnswerClient.

Two ways to run:
  pytest tests/integration                       # spawns gateway + 3 nodes as local processes
  GATEWAY_URL=http://localhost:8000 pytest tests/integration
                                                 # uses a running `docker compose up` stack
                                                 # (start it with LLM__MODE=recorded)
"""

from __future__ import annotations

import os
import subprocess
import time

import httpx
import pytest

from loadtest.local_stack import LocalStack

pytestmark = [pytest.mark.integration, pytest.mark.model]

GATEWAY_URL = os.environ.get("GATEWAY_URL")
HEALTH_WINDOW_S = 6  # 3 missed checks, 2 s apart


class Stack:
    """One interface over the two ways of running the system."""

    def __init__(self, tmp_path_factory):
        self.local: LocalStack | None = None
        if GATEWAY_URL:
            self.url = GATEWAY_URL.rstrip("/")
        else:
            tmp = tmp_path_factory.mktemp("stack")
            self.local = LocalStack(
                gateway_port=18000, node_base_port=18101, state_dir=tmp,
                env={
                    "LLM__MODE": "recorded",
                    "LLM__RECORDED_PATH": str(tmp / "answers.jsonl"),  # absent: placeholders
                    "LLM__RECORDED_LATENCY_SCALE": "0",
                    "OTEL_EXPORTER_OTLP_ENDPOINT": "",
                },
            )  # fmt: skip
            self.local.start()
            self.url = self.local.gateway_url
        self.http = httpx.Client(base_url=self.url, timeout=30)

    def stop_node(self, node_id: str) -> None:
        if self.local:
            self.local.stop_node(node_id)
        else:
            subprocess.run(["docker", "stop", f"cache-{node_id}"], check=True, capture_output=True)

    def start_node(self, node_id: str) -> None:
        if self.local:
            self.local.start_node(node_id)
        else:
            subprocess.run(["docker", "start", f"cache-{node_id}"], check=True, capture_output=True)

    def ask(self, prompt: str) -> dict:
        resp = self.http.post("/v1/query", json={"prompt": prompt})
        assert resp.status_code == 200, resp.text
        return resp.json()

    def nodes(self) -> dict[str, dict]:
        return {n["node_id"]: n for n in self.http.get("/admin/nodes").json()["nodes"]}

    def wait_for(self, predicate, timeout_s: float) -> float:
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            if predicate():
                return time.time() - t0
            time.sleep(0.25)
        raise AssertionError(f"condition not met within {timeout_s}s")

    def reset(self) -> None:
        assert self.http.post("/admin/reset").json()["ok"]

    def close(self) -> None:
        self.http.close()
        if self.local:
            self.local.stop()


@pytest.fixture(scope="module")
def stack(tmp_path_factory):
    pytest.importorskip("sentence_transformers")
    s = Stack(tmp_path_factory)
    yield s
    s.close()


@pytest.fixture(autouse=True)
def clean(stack):
    stack.wait_for(lambda: all(n["up"] for n in stack.nodes().values()), 30)
    stack.reset()


# 100 unrelated topics, so every prompt is a real miss the first time it is asked.
TOPICS = """volcanoes jazz chess honeybees glaciers origami submarines saffron tornadoes violins
penguins bridges coffee comets denim elevators fireworks giraffes harbors igloos jellyfish kites
lighthouses mushrooms nebulae octopuses pyramids quilts railways sourdough telescopes umbrellas
vaccines windmills xylophones yoga zeppelins acupuncture ballet cathedrals dinosaurs espresso
falconry geysers hieroglyphs insulin javelins kimchi lasers marathons neurons opera parachutes
quasars rainforests samurai tattoos uranium vinegar whales yachts zippers almonds bonsai
calligraphy dolphins earthquakes fencing graffiti hurricanes icebergs judo kangaroos limestone
magnets nutmeg orchids passports quartz radar skateboards tsunamis unicycles vanilla wetlands
yogurt zinc anchors barometers cinnamon dams eclipses ferries gondolas helium ivory jade koalas
lacrosse monsoons""".split()
PROMPTS = [f"What is the history of {topic}?" for topic in TOPICS]


def test_paraphrase_is_a_cache_hit(stack):
    first = stack.ask("How do I reset my password?")
    time.sleep(0.5)  # write-back is asynchronous
    second = stack.ask("How can I reset my password?")
    assert first["source"] in ("small", "large")
    assert second["source"] == "cache"
    assert second["matched_prompt"] == "How do I reset my password?"
    assert second["answer"] == first["answer"]
    assert second["est_cost_usd"] == 0.0
    print(f"paraphrase hit: similarity {second['similarity']:.3f}, {second['latency_ms']:.1f} ms")


def test_unrelated_question_is_a_miss(stack):
    stack.ask("How do I reset my password?")
    time.sleep(0.5)
    other = stack.ask("What is the tallest mountain in South America?")
    assert other["source"] != "cache"


def test_new_entry_is_on_exactly_two_nodes(stack):
    resp = stack.ask("What is a consistent hash ring?")
    time.sleep(0.5)
    entries = {n: info["stats"]["entries"] for n, info in stack.nodes().items()}
    assert sum(entries.values()) == 2
    assert sorted(n for n, c in entries.items() if c == 1) == sorted(resp["shard_nodes"])


def test_node_failure_and_recovery(stack):
    prompts = PROMPTS
    for p in prompts[:20]:
        stack.ask(p)

    stack.stop_node("node-2")
    for p in prompts[20:40]:  # requests succeed even before the failure is detected
        stack.ask(p)
    took = stack.wait_for(lambda: not stack.nodes()["node-2"]["up"], HEALTH_WINDOW_S + 4)
    print(f"node-2 marked down after {took:.1f}s")

    for p in prompts[40:]:  # 60 writes while node-2 is down
        resp = stack.ask(p)
        assert "node-2" not in resp["shard_nodes"]
    time.sleep(0.5)
    pending = stack.nodes()["node-2"]["hints_pending"]
    assert pending > 0

    stack.start_node("node-2")
    stack.wait_for(lambda: stack.nodes()["node-2"]["up"], HEALTH_WINDOW_S + 4)
    stack.wait_for(lambda: stack.nodes()["node-2"]["hints_pending"] == 0, 10)
    node = stack.nodes()["node-2"]
    assert node["stats"]["entries"] >= pending  # it restarted empty and got its share back
    print(f"node-2 back with {node['stats']['entries']} entries from {pending} hints")

    for p in prompts[20:]:  # everything written during the outage was replayed
        assert stack.ask(p)["source"] == "cache"
    # Entries written before the crash survive on the other replica (N = 2). node-2 came
    # back empty, so reading both replicas (R = 2) finds them; R = 1 may ask node-2 only.
    stack.http.post("/admin/config", json={"read_quorum_r": 2})
    try:
        for p in prompts[:20]:
            assert stack.ask(p)["source"] == "cache"
    finally:
        stack.http.post("/admin/config", json={"read_quorum_r": 1})


def test_live_threshold_change(stack):
    stack.ask("How do I learn to play the guitar?")
    time.sleep(0.5)
    cfg = stack.http.post("/admin/config", json={"threshold": 0.999}).json()
    assert cfg["config"]["threshold"] == 0.999
    assert stack.ask("What is the best way to learn guitar?")["source"] != "cache"
    stack.http.post("/admin/config", json={"threshold": 0.85})


@pytest.mark.skipif(bool(GATEWAY_URL), reason="stops every node; local stack only")
def test_fail_open_when_every_node_is_down(stack):
    for node in ("node-1", "node-2", "node-3"):
        stack.stop_node(node)
    try:
        assert stack.ask("Is anyone there?")["source"] != "cache"
    finally:
        for node in ("node-1", "node-2", "node-3"):
            stack.start_node(node)
