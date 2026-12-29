import hashlib
import math
import re

import pytest
from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.main import app, get_store
from app.store import DocumentStore


class BagOfWordsEmbedder:
    """Deterministic stand-in for the real model: hashed word counts, unit length.

    Texts that share words get similar vectors, which is enough to test the
    retrieval plumbing without downloading PyTorch weights.
    """

    dim = 256

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            vec = [0.0] * self.dim
            for word in re.findall(r"[a-z]+", text.lower()):
                vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim] += 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors


@pytest.fixture
def settings(tmp_path):
    return Settings(chroma_path=str(tmp_path / "chroma"), chunk_size=200, chunk_overlap=40,
                    max_upload_bytes=50_000, max_top_k=10)


@pytest.fixture
def store(settings):
    return DocumentStore(settings.chroma_path, settings.collection_name, BagOfWordsEmbedder())


@pytest.fixture
def client(store, settings):
    app.dependency_overrides[get_store] = lambda: store
    app.dependency_overrides[get_settings] = lambda: settings
    app.state.store = store  # so the lifespan doesn't load the real model
    with TestClient(app) as c:
        yield c
    app.dependency_overrides = {}
    app.state.store = None
