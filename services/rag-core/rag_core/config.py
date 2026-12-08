"""Application settings loaded from environment variables / .env."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

EXPERIMENT_KEYS = frozenset(
    {
        "hybrid_weights",
        "candidate_k",
        "rrf_c",
        "bm25_tokenizer",
        "query_expansion",
        "reranker",
        "rerank_top_n",
        "answer_top_k",
        "top_k",
        "max_context_chars",
    }
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    env: Literal["production", "development"] = "production"

    # Secrets are SecretStr so repr()/logging never show them.
    openai_api_key: SecretStr | None = None
    internal_api_token: SecretStr | None = None  # service-to-service auth (X-Internal-Token)
    database_url: SecretStr | None = None  # postgresql+psycopg://user:pass@host:5432/db

    openai_chat_model: str = "gpt-4o-mini"
    openai_embed_model: str = "text-embedding-3-large"
    embed_dim: int = 3072
    openai_max_tokens: int = Field(default=800, ge=1, le=4096)
    condense_max_tokens: int = Field(default=200, ge=1, le=1000)
    openai_timeout_s: float = Field(default=30, gt=0, le=300)
    max_question_chars: int = Field(default=1000, ge=1, le=10000)
    max_context_chars: int = Field(default=12000, ge=500, le=100000)
    max_concurrent_llm_calls: int = Field(default=4, ge=1, le=100)

    top_k: int = Field(default=5, ge=1, le=50)
    candidate_k: int = Field(default=20, ge=1, le=200)
    hybrid_weights: str = "0.5,0.5"  # dense,bm25

    # Experiment knobs: every default below preserves the original production behaviour.
    answer_top_k: int | None = Field(default=None, ge=1, le=50)  # None -> top_k
    rrf_c: int = Field(default=60, ge=1, le=1000)  # EnsembleRetriever RRF constant
    bm25_tokenizer: Literal["newmm", "newmm_clean"] = "newmm"
    query_expansion: Literal["none", "multi", "hyde"] = "none"
    expansion_max_tokens: int = Field(default=300, ge=1, le=1000)
    rerank_top_n: int = Field(default=20, ge=1, le=100)  # candidates shown to the LLM reranker
    rerank_max_tokens: int = Field(default=200, ge=1, le=1000)

    reranker: Literal["noop", "cross_encoder", "llm"] = "noop"
    rerank_model: str = "BAAI/bge-reranker-v2-m3"

    table_name: str = "legal_sections"
    corpus_path: str = "data/corpus.jsonl"
    # On an empty vector table, download the statute corpus and embed it at startup
    # (one-time cost: 5,127 sections). Safe to leave on: it is skipped once rows exist.
    ingest_on_start: bool = True

    langfuse_public_key: str | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_host: str | None = None

    @field_validator("openai_api_key", "internal_api_token", "database_url", "langfuse_secret_key")
    @classmethod
    def _empty_secret_is_none(cls, v: SecretStr | None) -> SecretStr | None:
        # `KEY=` in .env.example yields "" -> treat as unset.
        return None if v is None or not v.get_secret_value().strip() else v

    @field_validator("database_url")
    @classmethod
    def _normalize_db_url(cls, v: SecretStr | None) -> SecretStr | None:
        # Railway/Heroku style URLs (postgres://, postgresql://) -> psycopg3 driver URL.
        if v is None:
            return v
        raw = v.get_secret_value()
        for prefix in ("postgres://", "postgresql://"):
            if raw.startswith(prefix):
                return SecretStr("postgresql+psycopg://" + raw[len(prefix) :])
        return v

    @property
    def psycopg_dsn(self) -> str | None:
        """Plain libpq DSN for direct psycopg connections."""
        if self.database_url is None:
            return None
        return self.database_url.get_secret_value().replace(
            "postgresql+psycopg://", "postgresql://", 1
        )

    @field_validator("internal_api_token")
    @classmethod
    def _check_token(cls, v: SecretStr | None) -> SecretStr | None:
        if v is not None and len(v.get_secret_value()) < 32:
            raise ValueError("INTERNAL_API_TOKEN must be at least 32 characters")
        return v

    @field_validator("hybrid_weights")
    @classmethod
    def _check_weights(cls, v: str) -> str:
        parts = [p.strip() for p in v.split(",")]
        if len(parts) != 2:
            raise ValueError("HYBRID_WEIGHTS must be 'dense,bm25', e.g. '0.5,0.5'")
        [float(p) for p in parts]
        return v

    @property
    def answer_k(self) -> int:
        """Sections passed to the answer LLM."""
        return self.answer_top_k or self.top_k

    def with_overrides(self, overrides: dict[str, Any] | None) -> Settings:
        """Validated copy with experiment overrides (keys limited to EXPERIMENT_KEYS)."""
        if not overrides:
            return self
        bad = set(overrides) - EXPERIMENT_KEYS
        if bad:
            raise ValueError(
                f"unknown experiment keys {sorted(bad)}; allowed: {sorted(EXPERIMENT_KEYS)}"
            )
        ov = dict(overrides)
        w = ov.get("hybrid_weights")
        if isinstance(w, list | tuple):
            ov["hybrid_weights"] = ",".join(str(float(x)) for x in w)
        return type(self).model_validate({**self.model_dump(), **ov})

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

    @property
    def service_ready(self) -> bool:
        """Backend plus the internal token: required before the API serves requests."""
        return self.backend_configured and self.internal_api_token is not None

    def secret_values(self) -> list[str]:
        """Raw secret strings, only for the log scrubber."""
        secrets = (
            self.openai_api_key,
            self.internal_api_token,
            self.database_url,
            self.langfuse_secret_key,
        )
        return [s.get_secret_value() for s in secrets if s is not None]


@lru_cache
def get_settings() -> Settings:
    return Settings()
