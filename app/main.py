"""HTTP API: ingest documents, query them, list and delete them."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request, UploadFile, status
from pydantic import BaseModel, Field, field_validator

from .chunking import chunk_text
from .config import Settings, get_settings
from .extract import ExtractionError, UnsupportedFileType, extract_text
from .store import DocumentStore, SentenceTransformerEmbedder, make_document_id

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # Load the model and open the store once, at startup. Tests replace the
    # store through dependency_overrides, so this only runs for real.
    if not getattr(app.state, "store", None):
        settings = get_settings()
        logger.info("Loading embedding model %s", settings.embedding_model)
        app.state.store = DocumentStore(
            path=settings.chroma_path,
            collection_name=settings.collection_name,
            embedder=SentenceTransformerEmbedder(settings.embedding_model),
        )
    yield


app = FastAPI(
    title="FastAPI server for RAG",
    description="Ingest PDF, DOCX and TXT files into ChromaDB and query them by meaning.",
    version="0.2.0",
    lifespan=lifespan,
)


def get_store(request: Request) -> DocumentStore:
    return request.app.state.store


StoreDep = Annotated[DocumentStore, Depends(get_store)]
SettingsDep = Annotated[Settings, Depends(get_settings)]


# ----- request / response models -----

class IngestResponse(BaseModel):
    document_id: str
    filename: str
    chunks: int


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000, examples=["How do rockets reach orbit?"])
    top_k: int = Field(default=5, ge=1)

    @field_validator("query")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("query must not be blank")
        return value


class QueryHit(BaseModel):
    chunk_id: str
    document_id: str
    filename: str
    chunk_index: int
    text: str
    score: float = Field(description="Cosine similarity; higher is more similar.")


class QueryResponse(BaseModel):
    query: str
    results: list[QueryHit]


class DocumentInfo(BaseModel):
    document_id: str
    filename: str
    chunks: int


# ----- routes -----

@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ingest", response_model=IngestResponse, status_code=status.HTTP_201_CREATED)
async def ingest(file: UploadFile, store: StoreDep, settings: SettingsDep) -> IngestResponse:
    filename = file.filename or ""
    # Read one byte past the limit, so an oversized file is detected without
    # loading all of it.
    data = await file.read(settings.max_upload_bytes + 1)
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(
            status.HTTP_413_CONTENT_TOO_LARGE,
            f"File is larger than {settings.max_upload_bytes} bytes.",
        )

    try:
        text = extract_text(filename, data)
    except UnsupportedFileType as exc:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, str(exc)) from exc
    except ExtractionError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc

    chunks = chunk_text(text, settings.chunk_size, settings.chunk_overlap)
    if not chunks:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "No text found in the file (a scanned PDF needs OCR first).",
        )

    document_id = make_document_id(data)
    stored = store.add(document_id, filename, chunks)
    logger.info("Ingested %s as %s (%d chunks)", filename, document_id, stored)
    return IngestResponse(document_id=document_id, filename=filename, chunks=stored)


@app.post("/query", response_model=QueryResponse)
def query(body: QueryRequest, store: StoreDep, settings: SettingsDep) -> QueryResponse:
    if body.top_k > settings.max_top_k:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            f"top_k must be at most {settings.max_top_k}.",
        )
    hits = store.query(body.query, body.top_k)
    return QueryResponse(
        query=body.query,
        results=[
            QueryHit(
                chunk_id=h.chunk_id,
                document_id=h.document_id,
                filename=h.filename,
                chunk_index=h.chunk_index,
                text=h.text,
                score=round(h.score, 4),
            )
            for h in hits
        ],
    )


@app.get("/documents", response_model=list[DocumentInfo])
def list_documents(store: StoreDep) -> list[dict]:
    return store.list_documents()


@app.delete("/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(document_id: str, store: StoreDep) -> None:
    if store.delete(document_id) == 0:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found.")
