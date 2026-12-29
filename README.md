# FastAPI server for RAG

[![CI](https://github.com/SuryanshD/FastAPI-server-for-RAG/actions/workflows/ci.yml/badge.svg)](https://github.com/SuryanshD/FastAPI-server-for-RAG/actions/workflows/ci.yml)

*Began in November 2024 as a take-home exercise (a single `main.py`). Reworked in December 2026:
persistent storage, chunking, correct query results, input validation, tests, CI and Docker. The
original commits are untouched.*

A small HTTP service for the retrieval half of RAG. Upload PDF, DOCX or TXT files, and it splits
them into chunks, embeds each chunk with
[`all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) on CPU, and
stores them in [ChromaDB](https://docs.trychroma.com/). Ask a question, and it returns the most
similar passages with their source file and a similarity score. It doesn't call an LLM; you pass
the passages to one yourself.

![Interactive API docs](docs/openapi-docs.jpg)

## Quick start

```bash
python3.12 -m venv .venv && source .venv/bin/activate

# Optional but recommended on Linux: CPU-only PyTorch (the default build pulls CUDA, several GB)
pip install torch --index-url https://download.pytorch.org/whl/cpu

pip install -r requirements.txt
uvicorn app.main:app --port 8000
```

The first start downloads the model (about 90 MB). Interactive docs are at
<http://127.0.0.1:8000/docs>.

Load the sample documents and run a query:

```bash
./examples/load_examples.sh
```

### With Docker

```bash
docker build -t rag-server .
docker run -p 8000:8000 -v rag_data:/data rag-server
```

The image installs CPU-only PyTorch, includes the model (so it starts without network access),
runs as a non-root user and keeps its data on the `/data` volume.

## API

| Method | Path | What it does |
|---|---|---|
| `POST` | `/ingest` | Upload one file (`multipart/form-data`, field `file`). Returns its id and chunk count. |
| `POST` | `/query` | `{"query": "...", "top_k": 5}`. Returns the best-matching chunks. |
| `GET` | `/documents` | Lists stored documents with their chunk counts. |
| `DELETE` | `/documents/{document_id}` | Removes a document and all its chunks. |
| `GET` | `/health` | Liveness check. |

```bash
curl -F "file=@examples/rockets.txt" http://127.0.0.1:8000/ingest
# {"document_id":"a3492a8d04880d9d","filename":"rockets.txt","chunks":1}

curl -H 'Content-Type: application/json' \
     -d '{"query": "how fast does a spacecraft need to go to stay in orbit?", "top_k": 2}' \
     http://127.0.0.1:8000/query
```

```json
{
  "query": "how fast does a spacecraft need to go to stay in orbit?",
  "results": [
    {
      "chunk_id": "a3492a8d04880d9d:0",
      "document_id": "a3492a8d04880d9d",
      "filename": "rockets.txt",
      "chunk_index": 0,
      "text": "A rocket moves by throwing mass backwards: ... roughly 7.8 kilometres per second ...",
      "score": 0.5074
    },
    {
      "chunk_id": "8f95c8c028a09bc2:0",
      "document_id": "8f95c8c028a09bc2",
      "filename": "cats.txt",
      "chunk_index": 0,
      "text": "Cats are small, carnivorous mammals ...",
      "score": 0.1345
    }
  ]
}
```

`score` is cosine similarity, so higher means closer. These numbers come from running the sample
documents above with the real model.

### Errors

| Status | When |
|---|---|
| `413` | The file is larger than `MAX_UPLOAD_BYTES` (10 MB by default). |
| `415` | Unsupported extension. Legacy `.doc` files get a message asking for `.docx`. |
| `422` | Unreadable or empty file (corrupt PDF/DOCX, non-UTF-8 text, a scanned PDF with no text layer), blank query, or `top_k` outside 1–`MAX_TOP_K`. |

## How it works

1. **Extract** ([`app/extract.py`](app/extract.py)) text with `pypdf` for PDFs and `python-docx`
   for DOCX. TXT must be UTF-8.
2. **Chunk** ([`app/chunking.py`](app/chunking.py)) into pieces of about 800 characters with a
   100-character overlap, breaking on word boundaries. The model truncates input after 256 word
   pieces, so embedding a whole document as one vector would ignore most of it. The overlap means a
   sentence cut at a boundary still appears whole in one chunk.
3. **Embed** each chunk with `all-MiniLM-L6-v2`, normalised to unit length.
4. **Store** ([`app/store.py`](app/store.py)) in a persistent Chroma collection using cosine
   distance. Each chunk keeps its document id, filename and position. The document id is a hash of
   the file's bytes, so uploading the same file again replaces it instead of duplicating it.
5. **Query**: embed the question and return the `top_k` nearest chunks.

## Configuration

Environment variables (or a `.env` file):

| Variable | Default | |
|---|---|---|
| `CHROMA_PATH` | `chroma_data` | Where Chroma stores its files. |
| `COLLECTION_NAME` | `documents` | |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Any sentence-transformers model. |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `800` / `100` | In characters. |
| `MAX_UPLOAD_BYTES` | `10485760` | 10 MB. |
| `MAX_TOP_K` | `20` | |

Changing `EMBEDDING_MODEL` needs a fresh `CHROMA_PATH`, because vectors from different models
can't be compared.

## Tests

```bash
pip install -r requirements-dev.txt
pytest                         # 29 tests, under a second, no model download
RUN_MODEL_TESTS=1 pytest -m model   # one end-to-end test with the real model
ruff check .
```

The fast suite injects a small deterministic bag-of-words embedder through FastAPI's
`dependency_overrides`, so it tests chunking, extraction, the API, error handling and persistence
without PyTorch weights. CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs ruff
and the fast suite, then the real-model test.

## Limitations

- **Retrieval only.** There's no answer generation, re-ranking or hybrid keyword search.
- **No OCR.** A scanned PDF has no text layer, so it's rejected with a clear message.
- **Single process.** Chroma's embedded `PersistentClient` is meant for one process. Running
  several workers against the same directory would need Chroma's client/server mode.
- **No auth or rate limiting.** Put it behind a gateway before exposing it.
- Ingestion is synchronous; large files are embedded inside the request.

## Project layout

```
app/
  main.py        FastAPI routes, request/response models, lifespan
  config.py      settings from environment variables
  extract.py     PDF / DOCX / TXT to text
  chunking.py    overlapping, word-boundary chunks
  store.py       Chroma collection + embedder
tests/           29 fast tests + 1 opt-in real-model test
examples/        sample documents and a curl script
```

## License

[MIT](LICENSE)
