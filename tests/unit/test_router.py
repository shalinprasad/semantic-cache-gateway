import pytest

from common.config import RouterSettings
from gateway.router import build_router
from gateway.router.rules import RuleRouter

# 20 labelled sample prompts (P3-1).
LABELLED = [
    ("What is the capital of France?", "small"),
    ("Who painted the Mona Lisa?", "small"),
    ("How many days are in a leap year?", "small"),
    ("What time zone is Tokyo in?", "small"),
    ("Is a tomato a fruit?", "small"),
    ("How do I reset my password?", "small"),
    ("What is the boiling point of water?", "small"),
    ("Where can I buy a train ticket?", "small"),
    ("When was the telephone invented?", "small"),
    ("Which planet is closest to the sun?", "small"),
    ("Explain how a hash ring works", "large"),
    ("Why is the sky blue?", "large"),
    ("Compare Python and Go for web servers", "large"),
    ("What is the difference between TCP and UDP?", "large"),
    ("Analyze the causes of the 2008 financial crisis", "large"),
    ("Design a rate limiter for an API", "large"),
    ("Write a function that reverses a linked list", "large"),
    ("Give me the pros and cons of microservices", "large"),
    ("Prove that the square root of 2 is irrational", "large"),
    ("Show me step by step how to set up a Postgres replica", "large"),
]


@pytest.mark.parametrize("prompt,expected", LABELLED)
def test_rule_router_on_labelled_prompts(prompt, expected):
    assert RuleRouter().decide(prompt).model == expected


def test_split_and_reasons():
    router = RuleRouter()
    decisions = [router.decide(p) for p, _ in LABELLED]
    split = {m: sum(d.model == m for d in decisions) for m in ("small", "large")}
    print("router split on labelled prompts:", split)
    assert split == {"small": 10, "large": 10}
    assert {d.reason for d in decisions} == {"rule:easy", "rule:hard"}


def test_long_prompts_are_hard():
    long_prompt = " ".join(["cat"] * 26)
    assert RuleRouter().decide(long_prompt).model == "large"
    assert RuleRouter(max_easy_words=30).decide(long_prompt).model == "small"


def test_word_list_comes_from_settings():
    router = build_router(RouterSettings(hard_words=["banana"], max_easy_words=5))
    assert router.decide("banana?").model == "large"
    assert router.decide("explain it").model == "small"


def test_classifier_falls_back_to_rules_without_a_model(tmp_path):
    cfg = RouterSettings(type="classifier", model_path=str(tmp_path / "missing.joblib"))
    assert isinstance(build_router(cfg), RuleRouter)


def test_classifier_router(tmp_path):
    import joblib
    import numpy as np
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(0)
    easy = rng.normal(-1, 0.3, (40, 8))
    hard = rng.normal(1, 0.3, (40, 8))
    clf = LogisticRegression().fit(np.vstack([easy, hard]), [0] * 40 + [1] * 40)
    path = tmp_path / "router.joblib"
    joblib.dump(clf, path)

    router = build_router(RouterSettings(type="classifier", model_path=str(path)))
    assert router.decide("x", np.full(8, 1.0)).model == "large"
    easy_decision = router.decide("x", np.full(8, -1.0))
    assert easy_decision.model == "small" and easy_decision.score < 0.5
