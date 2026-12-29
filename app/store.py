"""Embedding model + Chroma collection behind one small interface."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Protocol

import chromadb
from chromadb.config import Settings as ChromaSettings


class Embedder(Protocol):
    """Anything that turns a list of strings into vectors."""

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class SentenceTransformerEmbedder:
    """all-MiniLM-L6-v2 (or another sentence-transformers model) on CPU."""

    def __init__(self, model_name: str) -> None:
        # Imported here so tests that use a fake embedder don't load PyTorch.
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name, device="cpu")

    def embed(self, texts: list[str]) -> list[list[float]]:
        # Unit-length vectors, so cosine distance is well defined.
        vectors = self._model.encode(
            texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        )
        return vectors.tolist()


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    document_id: str
    filename: str
    chunk_index: int
    text: str
    distance: float

    @property
    def score(self) -> float:
        """Cosine similarity in [-1, 1]; higher is more similar."""
        return 1.0 - self.distance


def make_document_id(data: bytes) -> str:
    """Content-addressed id: uploading the same bytes again replaces the old copy."""
    return hashlib.sha256(data).hexdigest()[:16]


class DocumentStore:
    def __init__(self, path: str, collection_name: str, embedder: Embedder) -> None:
        self._client = chromadb.PersistentClient(
            path=path, settings=ChromaSettings(anonymized_telemetry=False)
        )
        # We pass our own embeddings, so no Chroma embedding function.
        # Cosine distance suits normalised sentence embeddings.
        self._collection = self._client.get_or_create_collection(
            collection_name,
            configuration={"hnsw": {"space": "cosine"}},
            embedding_function=None,
        )
        self._embedder = embedder

    def add(self, document_id: str, filename: str, chunks: list[str]) -> int:
        """Store a document's chunks, replacing any earlier copy. Returns chunk count."""
        self.delete(document_id)
        if not chunks:
            return 0
        embeddings = self._embedder.embed(chunks)
        self._collection.add(
            ids=[f"{document_id}:{i}" for i in range(len(chunks))],
            embeddings=embeddings,
            documents=chunks,
            metadatas=[
                {"document_id": document_id, "filename": filename, "chunk_index": i}
                for i in range(len(chunks))
            ],
        )
        return len(chunks)

    def query(self, text: str, top_k: int) -> list[Hit]:
        if self._collection.count() == 0:
            return []
        [embedding] = self._embedder.embed([text])
        result = self._collection.query(
            query_embeddings=[embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        # Chroma returns one list per query embedding; we sent exactly one.
        ids = result["ids"][0]
        documents = result["documents"][0]
        metadatas = result["metadatas"][0]
        distances = result["distances"][0]
        return [
            Hit(
                chunk_id=chunk_id,
                document_id=str(meta["document_id"]),
                filename=str(meta["filename"]),
                chunk_index=int(meta["chunk_index"]),
                text=doc,
                distance=float(dist),
            )
            # strict: Chroma returns parallel lists; a length mismatch is a bug.
            for chunk_id, doc, meta, dist in zip(ids, documents, metadatas, distances, strict=True)
        ]

    def list_documents(self) -> list[dict]:
        """One entry per stored document, with its chunk count."""
        metadatas = self._collection.get(include=["metadatas"])["metadatas"] or []
        documents: dict[str, dict] = {}
        for meta in metadatas:
            entry = documents.setdefault(
                str(meta["document_id"]),
                {"document_id": meta["document_id"], "filename": meta["filename"], "chunks": 0},
            )
            entry["chunks"] += 1
        return sorted(documents.values(), key=lambda d: d["filename"])

    def delete(self, document_id: str) -> int:
        """Delete every chunk of a document. Returns how many were removed."""
        existing = self._collection.get(where={"document_id": document_id}, include=[])["ids"]
        if existing:
            self._collection.delete(ids=existing)
        return len(existing)
