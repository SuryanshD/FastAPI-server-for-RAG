"""Settings, read from environment variables (or a .env file)."""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Where Chroma keeps its files. Survives restarts.
    chroma_path: str = "chroma_data"
    collection_name: str = "documents"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # all-MiniLM-L6-v2 truncates input after 256 word pieces, so documents are
    # split into chunks well under that. Sizes are in characters.
    chunk_size: int = Field(default=800, gt=0)
    chunk_overlap: int = Field(default=100, ge=0)

    max_upload_bytes: int = Field(default=10 * 1024 * 1024, gt=0)
    max_top_k: int = Field(default=20, gt=0)


@lru_cache
def get_settings() -> Settings:
    return Settings()
