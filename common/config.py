"""Settings: config/settings.yaml plus env overrides (env wins).

Nested values use "__" in env names: CACHE__THRESHOLD=0.9, LLM__MODE=recorded.
Deployment values are flat: CACHE_NODES, OLLAMA_URL, NODE_ID, PORT.
SETTINGS_PATH points at a different YAML file.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

DEFAULT_SETTINGS_PATH = "config/settings.yaml"

DEFAULT_HARD_WORDS = [
    "explain", "why", "compare", "difference", "analyze", "design",
    "code", "write", "step by step", "pros and cons", "prove",
]  # fmt: skip

EvictionName = Literal["lru", "ttl", "cost_aware"]
ModelKey = Literal["small", "large"]


class EmbeddingSettings(BaseModel):
    model: str = "sentence-transformers/all-MiniLM-L6-v2"
    dim: int = 384
    # Gateway only. One PyTorch thread per embed and a few workers serves short
    # questions faster than many threads on one embed, and leaves CPU for the event loop.
    torch_threads: int = 1
    workers: int = 4


class ClusterSettings(BaseModel):
    k: int = 64
    centroids_path: str = "data/centroids.npy"


class CacheSettings(BaseModel):
    mode: Literal["semantic", "exact"] = "semantic"
    threshold: float = 0.85
    replication_n: int = 2
    write_quorum_w: int = 1
    read_quorum_r: int = 1
    virtual_nodes: int = 100
    node_timeout_ms: int = 200
    health_interval_s: float = 2.0
    health_failures_to_down: int = 3
    capacity_entries: int = 50_000
    eviction: EvictionName = "lru"
    ttl_seconds: float = 86_400
    ttl_sweep_s: float = 30
    hnsw_m: int = 16
    hnsw_ef_construction: int = 200
    hnsw_ef: int = 50
    max_hints_per_node: int = 100_000
    probe_second_cluster: bool = False
    shard_thresholds_path: str = ""
    hot_replication: bool = False
    hot_share: float = 0.05


class RouterSettings(BaseModel):
    enabled: bool = True
    type: Literal["rules", "classifier"] = "rules"
    default_model: ModelKey = "small"
    max_easy_words: int = 25
    threshold: float = 0.5
    model_path: str = "data/router.joblib"
    hard_words: list[str] = Field(default_factory=lambda: list(DEFAULT_HARD_WORDS))


class ModelSettings(BaseModel):
    provider: Literal["ollama", "openai"] = "ollama"
    model: str


class LLMSettings(BaseModel):
    mode: Literal["live", "recorded"] = "live"
    small: ModelSettings = ModelSettings(model="qwen2.5:1.5b")
    large: ModelSettings = ModelSettings(model="llama3.1:8b")
    recorded_path: str = "data/answers.jsonl"
    recorded_latency_scale: float = 1.0
    timeout_s: float = 120
    max_tokens: int = 256


class StreamSettings(BaseModel):
    """Defaults for workloads/build_stream.py."""

    queries: int = 10_000
    zipf_s: float = 1.0
    shares: dict[str, float] = Field(
        default_factory=lambda: {"exact": 0.20, "paraphrase": 0.40, "near_miss": 0.15, "new": 0.25}
    )


class Price(BaseModel):
    input: float
    output: float


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    embedding: EmbeddingSettings = EmbeddingSettings()
    clusters: ClusterSettings = ClusterSettings()
    cache: CacheSettings = CacheSettings()
    router: RouterSettings = RouterSettings()
    llm: LLMSettings = LLMSettings()
    stream: StreamSettings = StreamSettings()
    prices_usd_per_1k_tokens: dict[str, Price] = Field(
        default_factory=lambda: {
            "small": Price(input=0.0001, output=0.0002),
            "large": Price(input=0.00015, output=0.0006),
        }
    )

    # Deployment (flat env vars, set by docker-compose).
    cache_nodes: str = (
        "node-1=http://localhost:8101,node-2=http://localhost:8102,node-3=http://localhost:8103"
    )
    ollama_url: str = "http://localhost:11434"
    openai_base_url: str = "https://api.openai.com/v1"
    openai_api_key: str = ""
    otel_exporter_otlp_endpoint: str = ""
    node_id: str = "node-1"
    port: int = 8101

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        yaml_path = Path(os.environ.get("SETTINGS_PATH", DEFAULT_SETTINGS_PATH))
        yaml_source = YamlConfigSettingsSource(settings_cls, yaml_file=yaml_path)
        # Earlier sources win: explicit args > env > .env > YAML > defaults.
        return init_settings, env_settings, dotenv_settings, yaml_source

    def node_urls(self) -> dict[str, str]:
        """Parse CACHE_NODES ("node-1=http://host:8101,...") into {node_id: url}."""
        nodes: dict[str, str] = {}
        for part in self.cache_nodes.split(","):
            part = part.strip()
            if not part:
                continue
            node_id, _, url = part.partition("=")
            if not url:
                raise ValueError(f"bad CACHE_NODES item {part!r}; expected id=url")
            nodes[node_id.strip()] = url.strip().rstrip("/")
        return nodes


@lru_cache
def get_settings() -> Settings:
    return Settings()
