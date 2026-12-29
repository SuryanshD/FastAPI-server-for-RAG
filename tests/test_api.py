from app.store import DocumentStore
from tests.conftest import BagOfWordsEmbedder

CATS = b"Cats are small domesticated felines. Cats purr, nap in the sun and chase mice."
ROCKETS = b"Rockets burn propellant to make thrust. Reaching orbit needs about 7.8 km per second."
BREAD = b"Bread is baked from flour, water and yeast. Sourdough uses a wild starter."


def ingest(client, name, body, content_type="text/plain"):
    return client.post("/ingest", files={"file": (name, body, content_type)})


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_ingest_then_query_returns_best_match_first(client):
    for name, body in [("cats.txt", CATS), ("rockets.txt", ROCKETS), ("bread.txt", BREAD)]:
        assert ingest(client, name, body).status_code == 201

    resp = client.post("/query", json={"query": "rockets reaching orbit", "top_k": 2})
    assert resp.status_code == 200
    results = resp.json()["results"]
    # One entry per hit (the original code returned a single entry holding every document).
    assert len(results) == 2
    assert results[0]["filename"] == "rockets.txt"
    assert results[0]["score"] > results[1]["score"]
    assert results[0]["chunk_id"].startswith(results[0]["document_id"] + ":")


def test_top_k_larger_than_collection(client):
    ingest(client, "cats.txt", CATS)
    resp = client.post("/query", json={"query": "cats", "top_k": 10})
    assert len(resp.json()["results"]) == 1


def test_query_on_empty_store(client):
    resp = client.post("/query", json={"query": "anything", "top_k": 3})
    assert resp.status_code == 200
    assert resp.json()["results"] == []


def test_long_document_is_chunked(client, settings):
    body = (" ".join(f"sentence number {i} about gardening." for i in range(200))).encode()
    data = ingest(client, "garden.txt", body).json()
    assert data["chunks"] > 1
    docs = client.get("/documents").json()
    assert docs == [
        {"document_id": data["document_id"], "filename": "garden.txt", "chunks": data["chunks"]}
    ]


def test_reingesting_same_file_replaces_it(client):
    first = ingest(client, "cats.txt", CATS).json()
    second = ingest(client, "cats.txt", CATS).json()
    assert first["document_id"] == second["document_id"]
    assert len(client.get("/documents").json()) == 1


def test_delete_document(client):
    doc_id = ingest(client, "cats.txt", CATS).json()["document_id"]
    assert client.delete(f"/documents/{doc_id}").status_code == 204
    assert client.get("/documents").json() == []
    assert client.delete(f"/documents/{doc_id}").status_code == 404


def test_data_persists_across_store_instances(client, settings):
    # The original server used an in-memory client, so a restart lost everything.
    ingest(client, "bread.txt", BREAD)
    reopened = DocumentStore(settings.chroma_path, settings.collection_name, BagOfWordsEmbedder())
    assert [d["filename"] for d in reopened.list_documents()] == ["bread.txt"]
    assert reopened.query("sourdough starter", 1)[0].filename == "bread.txt"


# ----- validation and error handling -----

def test_unsupported_and_legacy_types_are_415(client):
    assert ingest(client, "photo.png", b"\x89PNG").status_code == 415
    resp = ingest(client, "old.doc", b"\xd0\xcf\x11\xe0" + b"\0" * 64, "application/msword")
    assert resp.status_code == 415
    assert ".docx" in resp.json()["detail"]


def test_unreadable_files_are_422_not_500(client):
    assert ingest(client, "broken.docx", b"not a zip").status_code == 422
    assert ingest(client, "latin1.txt", "café".encode("latin-1")).status_code == 422
    assert ingest(client, "empty.txt", b"   ").status_code == 422


def test_oversized_upload_is_413(client, settings):
    resp = ingest(client, "big.txt", b"a " * (settings.max_upload_bytes // 2 + 10))
    assert resp.status_code == 413


def test_query_validation(client):
    assert client.post("/query", json={"query": "", "top_k": 3}).status_code == 422
    assert client.post("/query", json={"query": "   ", "top_k": 3}).status_code == 422
    assert client.post("/query", json={"query": "x", "top_k": 0}).status_code == 422
    assert client.post("/query", json={"query": "x", "top_k": 11}).status_code == 422
