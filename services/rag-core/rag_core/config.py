"""Application settings loaded from environment variables / .env."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openai_api_key: SecretStr | None = None
    database_url: str | None = None  # postgresql+psycopg://user:pass@host:5432/db

    openai_chat_model: str = "gpt-4o-mini"
    openai_embed_model: str = "text-embedding-3-large"
    embed_dim: int = 3072

    top_k: int = Field(default=5, ge=1, le=50)
    candidate_k: int = Field(default=20, ge=1, le=200)
    hybrid_weights: str = "0.5,0.5"  # dense,bm25

    reranker: Literal["noop", "cross_encoder"] = "noop"
    rerank_model: str = "BAAI/bge-reranker-v2-m3"

    table_name: str = "legal_sections"
    corpus_path: str = "data/corpus.jsonl"

    langfuse_public_key: str | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_host: str | None = None

    @field_validator("hybrid_weights")
    @classmethod
    def _check_weights(cls, v: str) -> str:
        parts = [p.strip() for p in v.split(",")]
        if len(parts) != 2:
            raise ValueError("HYBRID_WEIGHTS must be 'dense,bm25', e.g. '0.5,0.5'")
        [float(p) for p in parts]
        return v

    @property
    def weights(self) -> tuple[float, float]:
        dense, bm25 = (float(p) for p in self.hybrid_weights.split(","))
        return dense, bm25

    @property
    def langfuse_enabled(self) -> bool:
        return bool(self.langfuse_public_key and self.langfuse_secret_key)

    @property
    def backend_configured(self) -> bool:
        return bool(self.openai_api_key and self.database_url)


@lru_cache
def get_settings() -> Settings:
    return Settings()
