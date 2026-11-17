# LLM Semantic Cache Gateway

A gateway in front of LLMs that remembers answers in a distributed semantic cache and calls
an LLM only when it has to (CS 532). `question → FastAPI gateway → embed → pick cache node →
hit? return saved answer : router → small or big LLM → save to cache → return answer`.

## Run it

```bash
cp .env.example .env
pip install -e ".[dev]"                        # offline scripts and tests (Python 3.11)
python -m workloads.prepare_quora              # → data/quora_{train,test}.parquet
python -m workloads.fit_clusters               # → data/centroids.npy
docker compose up -d ollama
docker compose exec ollama ollama pull qwen2.5:1.5b
docker compose exec ollama ollama pull llama3.1:8b
docker compose up -d --build                   # gateway, 3 nodes, prometheus, grafana, jaeger
curl -s localhost:8000/v1/query -H 'content-type: application/json' \
     -d '{"prompt":"How do I reset my password?"}'
```

Ask a paraphrase ("I forgot my password, what now?") and the response has `"source": "cache"`.

Ports: gateway 8000 · cache nodes 8101–8103 · Ollama 11434 · Prometheus 9090 ·
Grafana 3000 (dashboard opens as the home page) · Jaeger 16686.

## Experiments

```bash
python -m workloads.build_stream --name default     # Zipf query stream → data/stream_default.jsonl
python -m workloads.record_answers                  # one answer per prompt per model → data/answers.jsonl
LLM__MODE=recorded docker compose up -d gateway     # replay recorded answers during load tests
python -m experiments.run_experiment experiments/configs/e1.yaml   # also e2.yaml, e5.yaml
python -m experiments.plots                         # → results/figures/
```

Each experiment is one YAML file in `experiments/configs/`; every setting runs 3 times and
writes `results/<exp>/<setting>_r<k>.csv` plus `results/<exp>/summary.csv`.
E1 = threshold sweep, E2 = cache × router benefit, E5 = node kill mid-load (MVR);
E3, E4, E6 are stretch (their YAML headers list what they need).

## Tests

```bash
pytest tests/unit                               # pure logic + an in-process 3-node cluster
pytest tests/integration                        # spawns gateway + 3 nodes as local processes
GATEWAY_URL=http://localhost:8000 pytest tests/integration   # against docker compose
```

## Configuration

Every tunable is in `config/settings.yaml` (τ, N/W/R, eviction, models, prices). Env vars
override it with `__` for nesting (`CACHE__THRESHOLD=0.9`, `LLM__MODE=recorded`), and
`POST /admin/config` changes τ, router, eviction, N/W/R and ring membership at runtime.
The prices in `settings.yaml` are placeholders: replace them with current public API rates
and cite the source in the report.

No Docker? `python -m loadtest.local_stack up` runs the gateway and three nodes as local
processes (no Prometheus/Grafana/Jaeger).

## Layout

| Path | What |
|---|---|
| `common/` | Settings, schemas, Embedder, ClusterAssigner, ConsistentHashRing, telemetry |
| `gateway/` | QueryPipeline, cache coordinator (quorums, health, hinted handoff), router, LLM clients |
| `cache_node/` | SemanticStore (HNSW + answers), eviction policies (LRU, TTL, cost-aware) |
| `workloads/` | Offline scripts: Quora prep, clusters, streams, recorded answers, router training |
| `loadtest/` | Locust replay, failure injection, local stack runner |
| `experiments/` | `run_experiment.py`, `configs/e1…e6.yaml`, `plots.py` |
| `observability/` | Prometheus scrape config, provisioned Grafana dashboard |

Stretch features are off by default: classifier router (`ROUTER__TYPE=classifier` after
`workloads/label_router_data.py` + `train_router.py`), per-shard τ
(`fit_clusters --tune-thresholds`, then `CACHE__SHARD_THRESHOLDS_PATH=data/shard_thresholds.json`),
second-cluster probe (`CACHE__PROBE_SECOND_CLUSTER=true`), hot-cluster replication (E4).
