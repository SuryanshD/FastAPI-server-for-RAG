FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/app/.cache/huggingface \
    CHROMA_PATH=/data/chroma

WORKDIR /app

# CPU-only PyTorch first, so sentence-transformers doesn't pull the CUDA build.
RUN pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

# Download the embedding model at build time, so the container starts offline.
RUN python -c "from sentence_transformers import SentenceTransformer as S; S('sentence-transformers/all-MiniLM-L6-v2')"

COPY app ./app

RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /data && chown -R appuser /data /app
USER appuser

VOLUME ["/data"]
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
