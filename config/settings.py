"""
config/settings.py
==================
PURPOSE:
    Central configuration hub for the entire application.
    
    This file reads your .env file and exposes every setting as a
    typed Python object. Every other module imports from here —
    nothing reads os.environ directly except this file.

WHY THIS MATTERS:
    Without centralised config, settings would be scattered across files.
    If you change a setting name in .env, you'd have to hunt down every
    place it was used. Here, you change it once and it propagates everywhere.

USAGE (in any other module):
    from config.settings import settings
    
    db_url = settings.postgres_url
    provider = settings.embedding_provider
"""

from functools import lru_cache
from typing import Literal
from pydantic import Field, computed_field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    All application settings, loaded from .env automatically.
    Pydantic validates types at startup — if a required variable is
    missing or the wrong type, the app fails fast with a clear error
    rather than silently misbehaving at runtime.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,   # APP_ENV and app_env are treated the same
        extra="ignore",         # Ignore unknown env vars (don't raise errors)
    )

    # ── Application ─────────────────────────────────────────
    app_env: Literal["development", "staging", "production"] = "development"
    app_name: str = "BankingKnowledgeRAG"
    app_version: str = "1.0.0"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # ── PostgreSQL ───────────────────────────────────────────
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "banking_rag"
    postgres_user: str = "rag_user"
    postgres_password: str = Field(..., description="Must be set in .env")
    postgres_pool_size: int = 10
    postgres_max_overflow: int = 20

    # ── Vector Database ──────────────────────────────────────
    # Dev default: chroma (no server, no install issues on Python 3.12)
    # Prod options: weaviate (recommended) | milvus (requires server + pymilvus>=2.5.0)
    # NOTE: pymilvus<2.5.0 does NOT support Python 3.12 (milvus-lite has no 3.12 wheel)
    #       Use pymilvus>=2.5.0 against a standalone Milvus server, OR use weaviate.
    vector_db_type: Literal["chroma", "milvus", "weaviate"] = "chroma"
    chroma_persist_dir: str = "./data/chroma_db"
    chroma_host: str = ""           # empty = local file-backed; set for remote server
    chroma_port: int = 8000         # remote Chroma HTTP server port
    milvus_host: str = "localhost"
    milvus_port: int = 19530
    weaviate_url: str = "http://localhost:8080"

    # ── Embedding Model ──────────────────────────────────────
    embedding_provider: Literal["openai", "local"] = "openai"
    embedding_model_openai: str = "text-embedding-3-small"
    embedding_model_local: str = "BAAI/bge-large-en-v1.5"
    embedding_dimension: int = 1536

    # ── LLM ──────────────────────────────────────────────────
    llm_provider: Literal["openai", "groq", "mistral", "stellar"] = "openai"
    llm_model: str = "gpt-4o"
    llm_temperature: float = 0.0
    llm_max_tokens: int = 2048
    stellar_api_url: str = ""
    stellar_api_key: str = ""

    # ── API Keys ─────────────────────────────────────────────
    openai_api_key: str = ""
    groq_api_key: str = ""
    mistral_api_key: str = ""

    # ── Security ─────────────────────────────────────────────
    secret_key: str = Field(..., description="Must be set in .env")
    jwt_algorithm: str = "HS256"
    jwt_expiry_minutes: int = 480
    encryption_key: str = Field(..., description="32-byte AES-256 key, must be set in .env")

    # ── Auth Provider ────────────────────────────────────────
    auth_provider: Literal["local", "azure_ad", "ldap"] = "local"
    azure_ad_tenant_id: str = ""
    azure_ad_client_id: str = ""
    azure_ad_client_secret: str = ""
    ldap_server: str = ""
    ldap_base_dn: str = ""

    # ── Object Storage ───────────────────────────────────────
    captioning_mode: Literal["context_aware", "ollama", "openai"] = "context_aware"  # rule_based=free, ollama=local VLM, openai=paid API
    object_store_type: Literal["local", "s3", "azure_blob"] = "local"
    object_store_path: str = "./data/assets"
    s3_bucket: str = ""
    s3_region: str = ""
    s3_access_key: str = ""
    s3_secret_key: str = ""

    # ── Message Queue ────────────────────────────────────────
    queue_type: Literal["redis", "rabbitmq"] = "redis"
    redis_url: str = "redis://localhost:6379/0"
    rabbitmq_url: str = "amqp://guest:guest@localhost:5672/"

    # ── Audit ────────────────────────────────────────────────
    audit_log_retention_years: int = 7
    audit_alert_on_sensitive_query: bool = True

    # ── Computed Properties ──────────────────────────────────
    @computed_field
    @property
    def postgres_url(self) -> str:
        """
        Builds the full SQLAlchemy connection string from individual parts.
        Used by database/connection.py.
        Example output: postgresql://rag_user:password@localhost:5432/banking_rag
        """
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @computed_field
    @property
    def postgres_async_url(self) -> str:
        """
        Async variant of the connection URL (uses asyncpg driver).
        Used when FastAPI needs non-blocking DB access.
        """
        return (
            f"postgresql+asyncpg://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @computed_field
    @property
    def is_production(self) -> bool:
        """True when running in production. Guards against dev tools in prod."""
        return self.app_env == "production"

    @computed_field
    @property
    def active_embedding_model(self) -> str:
        """Returns the correct embedding model name based on provider setting."""
        if self.embedding_provider == "openai":
            return self.embedding_model_openai
        return self.embedding_model_local


@lru_cache()
def get_settings() -> Settings:
    """
    Returns a cached Settings instance.
    
    lru_cache ensures the .env file is only read ONCE per process,
    not on every function call. This is important for performance.
    
    Usage:
        from config.settings import get_settings
        settings = get_settings()
    """
    return Settings()


# Module-level singleton — most modules import this directly:
#   from config.settings import settings
settings = get_settings()