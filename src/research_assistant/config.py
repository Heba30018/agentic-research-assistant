"""Runtime configuration, read from environment variables or a .env file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ChunkStrategy = Literal["fixed", "recursive", "section"]
RetrievalMode = Literal["bm25", "dense", "hybrid"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="RA_", extra="ignore")

    openai_api_key: str | None = Field(default=None, validation_alias="OPENAI_API_KEY")
    # Any OpenAI-compatible endpoint, e.g. Ollama: http://localhost:11434/v1 (no key needed)
    openai_base_url: str | None = Field(default=None, validation_alias="OPENAI_BASE_URL")

    chat_model: str = "gpt-4o-mini"
    judge_model: str = "gpt-4o"
    embedding_model: str = "text-embedding-3-small"

    data_dir: Path = Path("data")

    chunk_strategy: ChunkStrategy = "section"
    chunk_size: int = 1200  # characters
    chunk_overlap: int = 200

    retrieval_mode: RetrievalMode = "hybrid"
    rerank: bool = True
    candidate_k: int = 20
    top_k: int = 5

    max_agent_steps: int = 6

    # operations
    otlp_endpoint: str | None = None  # e.g. http://jaeger:4318 to export traces
    log_level: str = "INFO"
    json_logs: bool = True

    # USD per 1M tokens (input, output). Check current OpenAI pricing and override if needed.
    prices: dict[str, tuple[float, float]] = {
        "gpt-4o": (2.50, 10.00),
        "gpt-4o-mini": (0.15, 0.60),
    }

    @property
    def api_key(self) -> str:
        # local servers such as Ollama ignore the key, but the client requires a value
        return self.openai_api_key or "not-needed"

    @property
    def papers_dir(self) -> Path:
        return self.data_dir / "papers"

    def index_dir(self, strategy: str | None = None) -> Path:
        return self.data_dir / "index" / (strategy or self.chunk_strategy)

    @property
    def eval_dir(self) -> Path:
        return self.data_dir / "eval"


@lru_cache
def get_settings() -> Settings:
    return Settings()
