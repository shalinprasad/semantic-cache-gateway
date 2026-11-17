from common.config import Settings


def test_yaml_values_are_loaded():
    s = Settings()
    assert s.cache.threshold == 0.85
    assert s.cache.replication_n == 2
    assert s.clusters.k == 64
    assert s.llm.small.model == "qwen2.5:1.5b"
    assert "explain" in s.router.hard_words


def test_env_override_wins(monkeypatch):
    monkeypatch.setenv("CACHE__THRESHOLD", "0.91")
    monkeypatch.setenv("LLM__MODE", "recorded")
    s = Settings()
    assert s.cache.threshold == 0.91
    assert s.llm.mode == "recorded"
    assert s.cache.replication_n == 2  # untouched values still come from YAML


def test_cache_nodes_env_is_parsed(monkeypatch):
    monkeypatch.setenv("CACHE_NODES", "a=http://a:1, b=http://b:2/")
    assert Settings().node_urls() == {"a": "http://a:1", "b": "http://b:2"}


def test_settings_path_can_point_elsewhere(monkeypatch, tmp_path):
    cfg = tmp_path / "s.yaml"
    cfg.write_text("cache:\n  threshold: 0.7\n")
    monkeypatch.setenv("SETTINGS_PATH", str(cfg))
    assert Settings().cache.threshold == 0.7
