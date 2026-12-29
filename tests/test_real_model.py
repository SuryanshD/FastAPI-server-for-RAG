"""One end-to-end check with the real all-MiniLM-L6-v2 model.

Skipped by default because it downloads ~90 MB of weights the first time.
Run it with:  RUN_MODEL_TESTS=1 pytest -m model
"""

import os

import pytest

from app.store import DocumentStore, SentenceTransformerEmbedder

pytestmark = [
    pytest.mark.model,
    pytest.mark.skipif(not os.getenv("RUN_MODEL_TESTS"), reason="set RUN_MODEL_TESTS=1"),
]


def test_semantic_match_with_no_shared_keywords(tmp_path):
    embedder = SentenceTransformerEmbedder("sentence-transformers/all-MiniLM-L6-v2")
    store = DocumentStore(str(tmp_path), "docs", embedder)
    store.add("orbit", "orbit.txt", ["A spacecraft needs about 7.8 km/s to stay in orbit."])
    store.add("bread", "bread.txt", ["Sourdough rises because a wild yeast starter makes gas."])

    # The query shares no content words with the right answer; only the
    # meaning connects them.
    [best, _] = store.query("How fast must a satellite travel?", top_k=2)
    assert best.filename == "orbit.txt"
    assert best.score > 0.3

    [vector] = embedder.embed(["unit length check"])
    assert abs(sum(v * v for v in vector) - 1.0) < 1e-5
