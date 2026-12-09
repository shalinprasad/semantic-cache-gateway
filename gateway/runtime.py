"""RuntimeConfig: the knobs /admin/config may change while the gateway is running."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

from common.config import Settings
from common.schemas import AdminConfigRequest

log = logging.getLogger(__name__)


@dataclass
class RuntimeConfig:
    threshold: float = 0.85
    cache_mode: str = "semantic"
    replication_n: int = 2
    write_quorum_w: int = 1
    read_quorum_r: int = 1
    router_enabled: bool = True
    default_model: str = "small"
    eviction: str = "lru"
    capacity_entries: int = 50_000
    ttl_seconds: float = 86_400
    probe_second_cluster: bool = False
    hot_replication: bool = False
    hot_share: float = 0.05
    shard_thresholds: dict[int, float] = field(default_factory=dict)  # stretch: per-shard τ
    # What was loaded at startup; /admin/config switches it on and off (E7).
    loaded_shard_thresholds: dict[int, float] = field(default_factory=dict, repr=False)

    @classmethod
    def from_settings(cls, s: Settings) -> RuntimeConfig:
        shard_thresholds: dict[int, float] = {}
        path = s.cache.shard_thresholds_path
        if path and Path(path).exists():
            raw = json.loads(Path(path).read_text())
            shard_thresholds = {int(k): float(v) for k, v in raw.items()}
            log.info("loaded per-shard thresholds for %d clusters", len(shard_thresholds))
        return cls(
            threshold=s.cache.threshold,
            cache_mode=s.cache.mode,
            replication_n=s.cache.replication_n,
            write_quorum_w=s.cache.write_quorum_w,
            read_quorum_r=s.cache.read_quorum_r,
            router_enabled=s.router.enabled,
            default_model=s.router.default_model,
            eviction=s.cache.eviction,
            capacity_entries=s.cache.capacity_entries,
            ttl_seconds=s.cache.ttl_seconds,
            probe_second_cluster=s.cache.probe_second_cluster,
            hot_replication=s.cache.hot_replication,
            hot_share=s.cache.hot_share,
            shard_thresholds=shard_thresholds,
            loaded_shard_thresholds=dict(shard_thresholds),
        )

    def threshold_for(self, cluster_id: int) -> float:
        return self.shard_thresholds.get(cluster_id, self.threshold)

    def apply(self, req: AdminConfigRequest) -> None:
        for name, value in req.model_dump(
            exclude_none=True, exclude={"nodes", "recorded_latency_scale", "use_shard_thresholds"}
        ).items():
            setattr(self, name, value)
        if req.use_shard_thresholds is not None:
            self.shard_thresholds = (
                dict(self.loaded_shard_thresholds) if req.use_shard_thresholds else {}
            )
        elif req.threshold is not None:
            # An explicit global τ (e.g. the E1 sweep) replaces any per-shard values.
            self.shard_thresholds = {}

    def as_dict(self) -> dict:
        out = asdict(self)
        out["shard_thresholds"] = len(self.shard_thresholds)
        out["loaded_shard_thresholds"] = len(self.loaded_shard_thresholds)
        return out
