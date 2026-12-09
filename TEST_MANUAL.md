# Test Manual

How to check that the semantic cache gateway works, from unit tests to the full experiment
suite. Each section lists the command, the expected result and what to do when it differs.

| Proposal name | Milestone name | Repo name | Config |
|---|---|---|---|
| E1 cache correctness | — | E1 | `e1.yaml` |
| E2 performance and cost | — | E2, E2 live | `e2.yaml`, `e2_live.yaml` |
| E5 fault tolerance | E3 | E5 | `e5_quick.yaml` (`e5.yaml` is the longer 9-setting version) |
| Scalability | E4 | E3 | `e3.yaml` |
| Hot-key replication (stretch) | — | E4 | `e4.yaml` |
| Eviction policies (stretch) | — | E6 | `e6.yaml` |
| Global vs adaptive τ (stretch) | — | E7 | `e7.yaml` |

## 1. Setup

```bash
python3.11 -m venv .venv && source .venv/bin/activate   # or: conda create -n cs532-final python=3.11
cp .env.example .env
pip install -e ".[dev]"
```

The Quora data, centroids, streams, recorded answers and per-shard thresholds are already
in `data/`. Only the two extra E3 streams need building once:

```bash
python -m workloads.build_stream --name zipf06 --zipf 0.6 --n 3000
python -m workloads.build_stream --name zipf10 --zipf 1.0 --n 3000
```

## 2. Unit tests

```bash
pytest tests/unit
```

Expected: `97 passed`. The first run downloads the embedding model (~90 MB).

## 3. Integration tests

```bash
pytest tests/integration                                      # own stack on ports 18000/18101+
GATEWAY_URL=http://localhost:8000 pytest tests/integration    # against a running docker stack
```

They cover a paraphrase hit, an unrelated miss, an entry stored on exactly N = 2 nodes, a
node failure and recovery, a live threshold change, and fail-open when every node is down.
Against docker, start the stack in recorded mode first (section 4), and don't run them while
an experiment is running: they write to the same cache.

## 4. Start the stack

```bash
LLM__MODE=recorded docker compose up -d --build        # gateway, 3 nodes, Ollama, Prometheus, Grafana, Jaeger
LLM__MODE=recorded docker compose -f docker-compose.yml -f docker-compose.e3.yml up -d --build   # 4 nodes
LLM__MODE=recorded python -m loadtest.local_stack up   # no Docker: gateway + 3 nodes as processes
```

Add `CACHE__SHARD_THRESHOLDS_PATH=data/shard_thresholds.json` before E7. For live LLM calls,
use `LLM__MODE=live`. To use an Ollama running on the host (faster on a Mac, where it gets the
GPU) instead of the container, also set `GATEWAY_OLLAMA_URL=http://host.docker.internal:11434`.

Health checks:

```bash
curl -s localhost:8000/health                 # {"status":"ok"}
curl -s localhost:8000/admin/nodes            # every node "up": true
curl -s localhost:8000/admin/config           # current τ, N/W/R, router, eviction
```

## 5. Manual smoke test (also the video demo)

```bash
q() { curl -s localhost:8000/v1/query -H 'content-type: application/json' -d "{\"prompt\":\"$1\"}" \
      | python -c "import json,sys; d=json.load(sys.stdin); print(d['source'], d['similarity'], d['shard_nodes'], round(d['latency_ms']))"; }
q "How do I lose 15 kilograms in a period of 3 months?"    # small  None   [...]  ~6500 ms (miss)
q "How do I lose 15 kilograms in a period of 3 months?"    # cache  1.0    [...]  ~100 ms  (exact hit)
q "How can I lose 15 kg in three months?"                  # cache  ~0.9   [...]           (paraphrase hit)
q "What is the capital of Australia?"                      # small  None   [...]           (unrelated miss)
```

Node failure, with N = 2, W = 1, R = 1 (the defaults):

```bash
q "How do I lose 15 kilograms in a period of 3 months?"    # note shard_nodes, e.g. [node-3, node-2]
docker stop cache-node-2                                    # local stack: python -m loadtest.local_stack stop-node node-2
sleep 6                                                     # 3 missed health checks, 2 s apart
curl -s localhost:8000/admin/nodes                          # node-2 "up": false
q "How do I lose 15 kilograms in a period of 3 months?"    # still "cache": served by the other replica
docker start cache-node-2                                   # comes back empty; hinted handoff replays missed writes
```

Grafana (localhost:3000) shows the node going DOWN, the hit-rate dip and the recovery.
Jaeger (localhost:16686, service `gateway`) shows one trace per request: embed → lookup on
the shard nodes → LLM call on a miss.

## 6. Experiments

Run one at a time: each run resets the caches and pushes its config through `/admin/config`.
Every setting runs 3 times and writes `results/<exp>/<setting>_r<k>.csv` plus
`results/<exp>/summary.csv`. Re-run a cut-off setting with `--only <setting>`, never by
editing CSVs. Plot with `python -m experiments.plots <exp>`, which writes
`results/figures/<exp>.png`.

| Exp | Stack | Command | Rows | Time |
|---|---|---|---|---|
| E2 | 3 nodes, recorded | `python -m experiments.run_experiment experiments/configs/e2.yaml --only small_no_cache small_with_cache` | 6 | ~8 min |
| E5 | 3 nodes, recorded | `python -m experiments.run_experiment experiments/configs/e5_quick.yaml` (`--local-stack` without Docker) | 15 | ~65 min |
| E3 | 4 nodes, recorded | `python -m experiments.run_experiment experiments/configs/e3.yaml` | 27 | ~20 min |
| E7 | 4 nodes, recorded, shard thresholds loaded | `python -m experiments.run_experiment experiments/configs/e7.yaml --limit 4000` | 9 | ~20 min |
| E6 | 4 nodes, recorded | `python -m experiments.run_experiment experiments/configs/e6.yaml` (full stream) | 9 | ~20 min |
| E4 | 4 nodes, recorded | `python -m experiments.run_experiment experiments/configs/e4.yaml` | 6 | ~10 min |
| E2 live | live, Ollama with `qwen2.5:1.5b` | `python -m experiments.run_experiment experiments/configs/e2_live.yaml --limit 60` | 6 | ~25 min on a Mac GPU |

Checks after every experiment:

- `requests` equals the stream length or the `--limit` you gave.
- `failed_requests` is 0, except in E5 where failures during the outage are the result.
- E2: `small_with_cache` has a lower `p50_ms` and `cost_usd` than `small_no_cache`, and
  `avoided_llm_calls` equals its hits.
- E5: N = 1 loses node-2's entries (`lost_entries_est` > 0). N ≥ 2 with W = 1, R = 1 keeps
  `availability` at 1.0. W = 2 or R = 2 can fail while the node is down.
- E3: `throughput_rps` per node count, and the `shard_requests` spread at Zipf 1.4. If the
  gateway's CPU saturates before the nodes do, throughput stays flat as nodes are added.
- E7: whether `per_shard` gets a higher `hit_rate` than `global_0.85` at a similar or
  lower `wrong_hit_rate`.
- E6: every node reaches its 2,000-entry cap (`curl localhost:810{1..4}/stats` shows
  `evictions` > 0), otherwise the policies can't differ.

### Measured results (Dec 8 2026, M3 MacBook, Colima VM with 4 CPUs)

Means over 3 repeats, taken from each `summary.csv`. Use these as the reference when
re-running.

| Exp | Setting | Requests | Failed | Hit rate | p50 | p99 | Other |
|---|---|---|---|---|---|---|---|
| E2 | small_no_cache | 1,000 | 0.7 | 0% | 6,485 ms | 10,529 ms | cost $0.0261 |
| E2 | small_with_cache | 1,000 | 0 | 32.5% | 5,905 ms | 7,883 ms | cost $0.0177, 2.4% wrong hits |
| E2 live | small_no_cache | 60 | 0 | 0% | 8,628 ms | 13,164 ms | cost $0.0027 |
| E2 live | small_with_cache | 60 | 0 | 26.7% | 7,340 ms | 13,018 ms | cost $0.0019 |
| E3 | 1 / 2 / 4 nodes, Zipf 1.0 | 3,000 | 0 | ~45% | ~600 ms | — | 73 / 80 / 77 req/s |
| E3 | 4 nodes, Zipf 1.4 | 3,000 | 0 | ~44% | 618 ms | — | shard max/mean 1.52 |
| E4 | plain_ring → hot_replication | 3,000 | 0 | 44.2% | ~230 ms | — | shard max/mean 1.52 → 1.40 |
| E5 | n1_w1_r1 | 3,597 | 0 | 43.2% | 14 ms | — | dip 42.9% → 34.3%, recovery 10 s, 225 entries lost |
| E5 | n2_w1_r1 | 3,597 | 0 | 44.4% | 14 ms | — | dip 43.3% → 39.3%, recovery 0 s, 0 lost |
| E5 | n2_w2_r2 | 3,597 | 0 | 46.2% | 14 ms | — | dip 44.0% → 41.5%, recovery 0 s, 0 lost |
| E5 | n3_w1_r1 | 3,597 | 0 | 44.6% | 14 ms | — | dip 43.9% → 38.2%, recovery 0 s, 0 lost |
| E5 | n3_w2_r2 | 3,596 | 0 | 46.2% | 14 ms | — | dip 43.9% → 42.0%, recovery 0 s, 0 lost |
| E7 | global_0.85 | 4,000 | 0 | 45.8% | ~40 ms | — | 4.2% wrong hits, precision 0.91, recall 0.69 |
| E7 | global_0.90 | 4,000 | 0 | 37.2% | ~47 ms | — | 2.1% wrong hits, precision 0.94, recall 0.58 |
| E7 | per_shard | 4,000 | 0 | 31.1% | ~50 ms | — | 1.3% wrong hits, precision 0.96, recall 0.49 |
| E6 | lru | 10,000 | 0 | 45.6% | 33 ms | — | cost saved $0.0615, 4.2% wrong hits |
| E6 | ttl (60 s) | 10,000 | 0 | 41.8% | 36 ms | — | cost saved $0.0540, 3.9% wrong hits |
| E6 | cost_aware | 10,000 | 0 | 45.8% | 37 ms | — | cost saved $0.0624, 4.2% wrong hits |

Notes for reading them:

- E2's dollar values use the placeholder prices in `config/settings.yaml`. With one model,
  the percentage saved doesn't depend on the price.
- E2's no-cache failures (1 per 1,000 in two of three runs) are `RemoteDisconnected` errors
  on the client, raised within 60 ms of sending. They come from a keep-alive race: users
  sit idle ~3.5 s between requests, close to uvicorn's 5 s keep-alive timeout. The gateway
  logged no error.
- E2 live ran against Ollama on the Mac GPU with 2 concurrent users. Each stream got about
  24 tokens/s, against 61 alone.
- E3 throughput stays flat as nodes are added: the gateway's embedding step saturates the
  VM's CPU before the cache nodes do.
- E5 replays answers with no LLM delay, so its latency covers the gateway and cache only.
  No setting failed a request, not even W = 2 or R = 2: when a quorum can't be reached, the
  gateway treats the lookup as a miss and calls the LLM instead of returning an error.
- E6 runs the full 10,000-request stream: with `--limit 4000` the nodes stay under the
  2,000-entry cap and nothing is evicted. Only 1,904 of the 10,000 requests have a recorded
  answer; the rest get a short placeholder, so the cost figures are approximate. LRU and
  TTL hit rates don't depend on the answer text; cost-aware's do, because it ranks entries
  by answer cost and size.
- E5 `n1_w1_r1` and `n2_w1_r1` were re-run on the 4-node stack with node-4 left out of the
  ring (`nodes: [node-1, node-2, node-3]`), after an overlapping live run had slowed the
  first attempt. The other E5 settings ran on the 3-node stack.

## 7. Screenshots

`results/screenshots/` holds the Grafana dashboards around an E5 node stop, plus one
cache-hit and one cache-miss trace from Jaeger. To retake them, open Grafana and Jaeger in
a browser while an experiment runs, or capture them headless:

```bash
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --hide-scrollbars \
  --window-size=1800,1400 --virtual-time-budget=15000 --screenshot=grafana.png \
  "http://localhost:3000/d/semantic-cache-gateway?orgId=1&from=now-5m&to=now&kiosk"
```

## 8. Troubleshooting

- **Everything is slow, or a cache hit takes seconds.** Something else is using the CPU. A
  local Ollama generating answers in the background raised embedding time from 8 ms to
  about 100 ms per query. Stop other heavy jobs before running timing experiments.
- **`docker compose` is not a command** (Colima without the plugin): use `docker-compose`.
  If the build then fails on `docker-buildx` or `docker-credential-desktop` (leftovers from
  an uninstalled Docker Desktop), build with `DOCKER_BUILDKIT=0`, and point `DOCKER_CONFIG`
  at a directory whose `config.json` is `{}`.
- **`[no recorded answer ...]` in answers:** the stream has prompts without a recorded
  answer. Run `python -m workloads.record_answers --streams <stream>` with Ollama up.
- **A node stays DOWN after `docker start`:** wait 6 s for the health checker, then check
  `curl -s localhost:8000/admin/nodes`.
