"""Offline scripts and experiment scoring, on small synthetic data."""

import json

import numpy as np
import pandas as pd
import pytest

from experiments.run_experiment import expand_settings, failure_metrics, score_run, summarize
from gateway.llm.recorded import RecordedAnswerClient, load_recorded
from workloads.build_stream import KINDS, StreamBuilder, kind_shares
from workloads.prepare_quora import build_groups, split_by_group
from workloads.record_answers import distinct_prompts, synthetic_record
from workloads.train_router import train


def test_union_find_groups_are_transitive():
    pairs = pd.DataFrame(
        {
            "question1": ["a", "b", "d", "f"],
            "question2": ["b", "c", "e", "a"],
            "is_duplicate": [1, 1, 1, 0],
        }
    )
    questions, id_pairs = build_groups(pairs)
    group = dict(zip(questions["question"], questions["group_id"], strict=True))
    assert group["a"] == group["b"] == group["c"]  # a~b and b~c puts a with c
    assert group["d"] == group["e"]
    assert len({group["a"], group["d"], group["f"]}) == 3
    assert len(id_pairs) == 4


def synthetic_quora(n_groups=600, seed=0):
    """Groups of 1-5 questions, duplicate pairs inside groups, non-duplicates across."""
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_groups):
        size = int(rng.integers(1, 6))
        members = [f"group {g} question {m}" for m in range(size)]
        rows += [(members[i], members[i + 1], 1) for i in range(size - 1)]
        if size == 1:
            rows.append((members[0], f"group {g} lonely partner", 0))
    for _ in range(n_groups * 3):
        a, b = rng.integers(0, n_groups, 2)
        if a != b:
            rows.append((f"group {a} question 0", f"group {b} question 0", 0))
    return pd.DataFrame(rows, columns=["question1", "question2", "is_duplicate"])


def test_split_by_group_never_leaks_a_group():
    questions, pairs = build_groups(synthetic_quora())
    splits = split_by_group(questions, pairs, test_share=0.2, seed=1)
    train_q, train_p = splits["train"]
    test_q, test_p = splits["test"]
    assert not set(train_q["group_id"]) & set(test_q["group_id"])
    assert len(train_q) + len(test_q) == len(questions)
    share = test_q["group_id"].nunique() / questions["group_id"].nunique()
    assert share == pytest.approx(0.2, abs=0.01)
    test_ids = set(test_q["qid"])
    assert set(test_p["qid1"]) <= test_ids and set(test_p["qid2"]) <= test_ids
    assert len(train_p) > 0


@pytest.fixture(scope="module")
def stream_rows():
    questions, pairs = build_groups(synthetic_quora(n_groups=3000, seed=3))
    builder = StreamBuilder(questions, pairs, zipf_s=1.0, seed=7)
    shares = {"exact": 0.20, "paraphrase": 0.40, "near_miss": 0.15, "new": 0.25}
    return builder.build(2000, shares), shares, questions


def test_stream_shares_match_config_within_two_percent(stream_rows):
    rows, shares, _ = stream_rows
    assert len(rows) == 2000
    assert [r["seq"] for r in rows] == list(range(1, 2001))
    actual = kind_shares(rows)
    for kind in KINDS:
        assert actual[kind] == pytest.approx(shares[kind], abs=0.02), kind


def test_stream_kinds_mean_what_they_say(stream_rows):
    rows, _, questions = stream_rows
    group = dict(zip(questions["question"], questions["group_id"], strict=True))
    seen_prompts, seen_groups = set(), set()
    for row in rows:
        assert group[row["prompt"]] == row["group_id"]
        if row["kind"] == "exact":
            assert row["prompt"] in seen_prompts
        elif row["kind"] == "paraphrase":
            assert row["prompt"] not in seen_prompts and row["group_id"] in seen_groups
        elif row["kind"] == "new":
            assert row["group_id"] not in seen_groups
        else:  # near_miss: unseen text, partner of a seen question from another group
            assert row["prompt"] not in seen_prompts
            assert row["ref_prompt"] in seen_prompts
            assert row["ref_group_id"] != row["group_id"]
        seen_prompts.add(row["prompt"])
        seen_groups.add(row["group_id"])


def test_zipf_skew_concentrates_traffic():
    questions, pairs = build_groups(synthetic_quora(n_groups=3000, seed=3))
    shares = {"exact": 0.5, "paraphrase": 0.2, "near_miss": 0.0, "new": 0.3}

    def top_share(s):
        rows = StreamBuilder(questions, pairs, zipf_s=s, seed=7).build(2000, shares)
        counts = pd.Series([r["group_id"] for r in rows]).value_counts()
        return counts.head(10).sum() / len(rows)

    assert top_share(1.4) > top_share(0.6)


def test_synthetic_records_and_recorded_client(tmp_path):
    stream = tmp_path / "stream_x.jsonl"
    stream.write_text(
        "\n".join(json.dumps({"seq": i, "prompt": p}) for i, p in enumerate(["a", "b", "a"]))
    )
    assert distinct_prompts([str(stream)]) == ["a", "b"]
    answers = tmp_path / "answers.jsonl"
    answers.write_text(
        "\n".join(json.dumps(synthetic_record(p, t)) for p in "ab" for t in ("small", "large"))
    )
    records = load_recorded(answers)
    assert len(records) == 4
    assert synthetic_record("a", "small") == synthetic_record("a", "small")  # deterministic


async def test_recorded_client_replays_and_flags_missing(tmp_path):
    rec = synthetic_record("known prompt", "small")
    client = RecordedAnswerClient("small", {("small", "known prompt"): rec}, latency_scale=0)
    out = await client.generate("known prompt")
    assert out.text == rec["answer"] and out.output_tokens == rec["output_tokens"]
    assert not out.recorded_missing
    missing = await client.generate("never recorded")
    assert missing.recorded_missing and client.unrecorded == 1


def run_frame(rows):
    cols = ["seq", "ts", "group_id", "prompt", "ok", "source", "matched_prompt", "cluster_id"]
    df = pd.DataFrame(rows, columns=cols)
    df["latency_ms"] = np.where(df["source"] == "cache", 10.0, 1000.0)
    df["est_cost_usd"] = np.where(df["source"] == "cache", 0.0, 0.001)
    return df


def test_scoring_correct_wrong_missed_and_boundary():
    stream = [
        {"prompt": "q1", "group_id": 1},
        {"prompt": "q1b", "group_id": 1},
        {"prompt": "q1c", "group_id": 1},
        {"prompt": "q2", "group_id": 2},
    ]
    df = run_frame(
        [
            (1, 0.0, 1, "q1", 1, "small", None, 5),  # first of its group: plain miss
            (2, 1.0, 1, "q1b", 1, "cache", "q1", 5),  # correct hit
            (3, 2.0, 2, "q2", 1, "cache", "q1", 5),  # hit on another group: wrong
            (4, 3.0, 1, "q1c", 1, "large", None, 9),  # missed, other cluster: boundary
            (5, 4.0, 1, "q1c", 1, "small", None, 9),  # missed, same cluster cached now
            (6, 5.0, 2, "q2", 0, None, None, None),  # failed request
        ]
    )
    scored = score_run(df, stream)
    assert scored["outcome"].tolist() == [
        "miss",
        "correct_hit",
        "wrong_hit",
        "missed",
        "missed",
        "error",
    ]
    assert scored["boundary_miss"].tolist() == [False, False, False, True, False, False]

    s = summarize(scored, duration_s=6.0)
    assert s["requests"] == 6 and s["failed_requests"] == 1
    assert s["hit_rate"] == pytest.approx(2 / 6)
    assert s["wrong_hit_rate"] == pytest.approx(1 / 6)
    assert s["wrong_share_of_hits"] == pytest.approx(0.5)
    assert s["boundary_misses"] == 1
    # q1b, q1c and q1c again had a cached duplicate; only q1b got a correct hit.
    assert scored["opportunity"].tolist() == [False, True, False, True, True, False]
    assert s["precision"] == pytest.approx(0.5) and s["recall"] == pytest.approx(1 / 3)
    assert s["availability"] == pytest.approx(5 / 6) and s["avoided_llm_calls"] == 2
    assert (s["small_calls"], s["large_calls"]) == (2, 1)
    assert s["cost_usd"] == pytest.approx(0.003)
    assert s["p50_cache_ms"] == 10.0


def test_failure_metrics_find_the_dip_and_recovery():
    rows = []
    for t in range(200):  # 1 request/s; hits everywhere except 100-120 s
        hit = not (100 <= t < 120)
        rows.append((t, float(t), 1, "q", 1, "cache" if hit else "small", "q", 1))
    df = run_frame(rows)
    events = pd.DataFrame(
        {
            "ts": [100.0, 150.0],
            "event": ["node_stop", "node_start"],
            "node": ["node-2", "node-2"],
            "detail": [json.dumps({"stats": {"entries": 42}}), "{}"],
        }
    )
    m = failure_metrics(df, events, window_s=5.0)
    assert m["pre_failure_hit_rate"] == 1.0
    assert m["min_hit_rate_after_stop"] == 0.0
    assert m["recovery_s"] == 20.0
    assert m["stopped_node_entries"] == 42
    assert m["failed_during_outage"] == 0


def test_expand_settings_sweep():
    exp = {
        "sweep": {"param": "threshold", "prefix": "tau", "from": 0.70, "to": 0.98, "step": 0.02},
        "settings": [{"name": "exact_match", "config": {"cache_mode": "exact"}}],
    }
    settings = expand_settings(exp)
    names = [s["name"] for s in settings]
    assert names[0] == "exact_match" and names[1] == "tau_0.70" and names[-1] == "tau_0.98"
    assert len(settings) == 16
    assert settings[-1]["config"] == {"threshold": 0.98}


def test_router_training_reports_accuracy_and_split():
    rng = np.random.default_rng(0)
    easy, hard = rng.normal(-0.5, 1, (150, 16)), rng.normal(0.5, 1, (150, 16))
    clf, report = train(np.vstack([easy, hard]), np.array([0] * 150 + [1] * 150))
    assert report["holdout_size"] == 60
    assert report["holdout_accuracy"] > 0.8
    assert 0.2 < report["share_sent_to_large"] < 0.8
    assert clf.predict_proba(np.full((1, 16), 2.0))[0][1] > 0.9
