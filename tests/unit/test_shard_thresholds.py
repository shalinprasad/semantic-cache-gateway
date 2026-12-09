"""Per-shard τ can be switched on and off at runtime (E7)."""

from common.schemas import AdminConfigRequest
from gateway.runtime import RuntimeConfig


def make() -> RuntimeConfig:
    return RuntimeConfig(threshold=0.85, shard_thresholds={3: 0.95},
                         loaded_shard_thresholds={3: 0.95})  # fmt: skip


def test_global_threshold_clears_per_shard():
    rt = make()
    rt.apply(AdminConfigRequest(threshold=0.85))
    assert rt.threshold_for(3) == 0.85


def test_switch_off_then_on():
    rt = make()
    rt.apply(AdminConfigRequest(threshold=0.85, use_shard_thresholds=False))
    assert rt.threshold_for(3) == 0.85
    rt.apply(AdminConfigRequest(threshold=0.85, use_shard_thresholds=True))
    assert rt.threshold_for(3) == 0.95
    assert rt.threshold_for(7) == 0.85  # clusters without a tuned value use the global τ


def test_switch_on_without_file_is_global():
    rt = RuntimeConfig(threshold=0.9)
    rt.apply(AdminConfigRequest(use_shard_thresholds=True))
    assert rt.threshold_for(3) == 0.9
