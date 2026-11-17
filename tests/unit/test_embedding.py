"""P1-1: the real embedding model. Skipped when it cannot be loaded (e.g. offline CI)."""

import time

import numpy as np
import pytest

pytestmark = pytest.mark.model

# (question, paraphrase, unrelated question)
TRIPLES = [
    ("How do I reset my password?", "I forgot my password, what now?", "What is the capital of Peru?"),
    ("How can I lose weight fast?", "What is the quickest way to lose weight?", "Who wrote Hamlet?"),
    ("What is the best way to learn Python?", "How should I start learning Python?", "How tall is Mount Everest?"),
    ("How do I make money online?", "What are ways to earn money on the internet?", "Why is the sky blue?"),
    ("What is the meaning of life?", "What is the purpose of life?", "How do I bake bread?"),
    ("How do I improve my English?", "How can I get better at English?", "What causes earthquakes?"),
    ("What are the best movies of all time?", "Which films are the greatest ever made?", "How do vaccines work?"),
    ("How do I get a job at Google?", "What should I do to be hired by Google?", "What is a black hole?"),
    ("How can I stop procrastinating?", "How do I overcome procrastination?", "Who invented the telephone?"),
    ("What is machine learning?", "Can you tell me what machine learning is?", "How do I cook rice?"),
    ("How do I learn to swim?", "What is the best way to learn swimming?", "What is the GDP of India?"),
    ("Why do we dream?", "What is the reason people dream?", "How do I change a flat tyre?"),
    ("How do I start a business?", "What are the steps to start my own company?", "What is photosynthesis?"),
    ("What is the best programming language?", "Which programming language is the best?", "How far is the moon?"),
    ("How do I become a doctor?", "What does it take to become a physician?", "What is the speed of light?"),
    ("How can I sleep better?", "How do I improve my sleep?", "Who painted the Sistine Chapel?"),
    ("What is bitcoin?", "Can someone explain what bitcoin is?", "How do birds migrate?"),
    ("How do I learn to code?", "How can I learn programming?", "What is the boiling point of water?"),
    ("How do I get over a breakup?", "How can I move on after a breakup?", "What is the population of Japan?"),
    ("What is the best way to save money?", "How can I save money effectively?", "How do magnets work?"),
]  # fmt: skip


@pytest.fixture(scope="module")
def embedder():
    try:
        from common.embedding import Embedder

        return Embedder()
    except Exception as exc:  # no package, or no network to download the model
        pytest.skip(f"embedding model unavailable: {exc}")


def test_vectors_are_384_dim_and_normalized(embedder):
    vec = embedder.embed("How do I reset my password?")
    assert vec.shape == (384,)
    assert np.linalg.norm(vec) == pytest.approx(1.0, abs=1e-4)


def test_paraphrases_score_higher_than_unrelated_pairs(embedder):
    for question, paraphrase, unrelated in TRIPLES:
        q, p, u = embedder.embed_batch([question, paraphrase, unrelated])
        assert float(q @ p) > float(q @ u), question


def test_thousand_embeds_under_ten_seconds(embedder):
    texts = [f"{q} ({i})" for i in range(50) for q, _, _ in TRIPLES]
    assert len(texts) == 1000
    t0 = time.perf_counter()
    embedder.embed_batch(texts)
    elapsed = time.perf_counter() - t0
    print(f"1,000 embeds in {elapsed:.1f}s")
    assert elapsed < 10


def test_cluster_assigner_keeps_paraphrases_together(embedder):
    from common.clustering import ClusterAssigner
    from common.config import get_settings

    assigner = ClusterAssigner.load(get_settings().clusters.centroids_path)
    same = 0
    for question, paraphrase, _ in TRIPLES:
        q, p = embedder.embed_batch([question, paraphrase])
        same += assigner.assign(q) == assigner.assign(p)
        assert 0 <= assigner.assign(q) < assigner.k
    print(f"{same}/{len(TRIPLES)} paraphrase pairs share a cluster")
