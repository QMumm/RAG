"""Environment-based configuration; values are intentionally explicit for learners."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

DEFAULT_LOCAL_EMBEDDING_MODEL = "BAAI/bge-small-zh-v1.5"
OPENAI_GENERATION_PROVIDERS = frozenset({"openai", "openai_responses"})
GENERATION_PROVIDERS = OPENAI_GENERATION_PROVIDERS | {"ollama", "anthropic", "gemini"}


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc


@dataclass(frozen=True)
class Settings:
    data_dir: Path = Path("data")
    max_upload_bytes: int = 20 * 1024 * 1024
    chunk_size: int = 800
    chunk_overlap: int = 120
    retrieval_candidates: int = 20
    default_top_k: int = 5
    rrf_k: int = 60
    generation_provider: str = "ollama"
    generation_model: str = "qwen2.5:3b"
    embedding_provider: str = "ollama"
    embedding_model: str = "bge-m3"
    rerank_provider: str = "none"
    rerank_model: str = "BAAI/bge-reranker-base"
    ollama_base_url: str = "http://localhost:11434"
    openai_base_url: str = "https://api.openai.com/v1"
    openai_api_key: str = field(default="", repr=False)
    openai_generation_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"
    cohere_base_url: str = "https://api.cohere.com/v2"
    cohere_api_key: str = field(default="", repr=False)
    generation_base_url: str = ""
    embedding_base_url: str = ""
    generation_api_key: str | None = field(default=None, repr=False)
    embedding_api_key: str | None = field(default=None, repr=False)

    @classmethod
    def from_env(cls, *, providers_only: bool = False) -> Settings:
        """Read model settings independently when local service settings are unused."""
        try:
            from dotenv import load_dotenv

            load_dotenv(override=False)
        except ImportError:
            pass
        local_settings = {} if providers_only else {
            "data_dir": Path(os.getenv("DATA_DIR", "./data")).expanduser(),
            "max_upload_bytes": _int_env("MAX_UPLOAD_BYTES", 20 * 1024 * 1024),
            "chunk_size": _int_env("CHUNK_SIZE", 800),
            "chunk_overlap": _int_env("CHUNK_OVERLAP", 120),
            "retrieval_candidates": _int_env("RETRIEVAL_CANDIDATES", 20),
            "default_top_k": _int_env("DEFAULT_TOP_K", 5),
            "rrf_k": _int_env("RRF_K", 60),
        }
        generation_provider = os.getenv("GENERATION_PROVIDER", "ollama").lower()
        generation_default_model = {
            "anthropic": "claude-sonnet-4-5", "gemini": "gemini-2.5-flash",
        }.get(generation_provider, "qwen2.5:3b")
        embedding_provider = os.getenv("EMBEDDING_PROVIDER", "ollama").lower()
        return cls(
            **local_settings,
            generation_provider=generation_provider,
            generation_model=os.getenv("GENERATION_MODEL", generation_default_model),
            embedding_provider=embedding_provider,
            embedding_model=os.getenv(
                "EMBEDDING_MODEL",
                DEFAULT_LOCAL_EMBEDDING_MODEL if embedding_provider == "fastembed" else "bge-m3",
            ),
            rerank_provider=os.getenv("RERANK_PROVIDER", "none").lower(),
            rerank_model=os.getenv("RERANK_MODEL", "BAAI/bge-reranker-base"),
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/"),
            openai_base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
            openai_api_key=os.getenv("OPENAI_API_KEY", ""),
            openai_generation_model=os.getenv("OPENAI_GENERATION_MODEL", "gpt-4o-mini"),
            openai_embedding_model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
            cohere_base_url=os.getenv("COHERE_BASE_URL", "https://api.cohere.com/v2").rstrip("/"),
            cohere_api_key=os.getenv("COHERE_API_KEY", ""),
            generation_base_url=os.getenv("GENERATION_BASE_URL", "").strip().rstrip("/"),
            embedding_base_url=os.getenv("EMBEDDING_BASE_URL", "").strip().rstrip("/"),
            generation_api_key=os.getenv("GENERATION_API_KEY"),
            embedding_api_key=os.getenv("EMBEDDING_API_KEY"),
        )

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def sqlite_path(self) -> Path:
        return self.data_dir / "rag.sqlite3"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def embedding_fingerprint(self) -> str:
        return (
            f"{self.embedding_provider}:{self.embedding_endpoint}:{self.effective_embedding_model}"
        )

    @property
    def generation_endpoint(self) -> str:
        fallback = {
            "ollama": self.ollama_base_url,
            "openai": self.openai_base_url,
            "openai_responses": self.openai_base_url,
            "anthropic": "https://api.anthropic.com/v1",
            "gemini": "https://generativelanguage.googleapis.com/v1beta",
        }.get(self.generation_provider, self.ollama_base_url)
        return (self.generation_base_url or fallback).strip().rstrip("/")

    @property
    def embedding_endpoint(self) -> str:
        if self.embedding_provider == "fastembed":
            return ""
        fallback = (
            self.openai_base_url if self.embedding_provider == "openai" else self.ollama_base_url
        )
        return (self.embedding_base_url or fallback).strip().rstrip("/")

    @property
    def generation_key(self) -> str:
        if self.generation_api_key is not None:
            return self.generation_api_key
        return (
            self.openai_api_key if self.generation_provider in OPENAI_GENERATION_PROVIDERS else ""
        )

    @property
    def embedding_key(self) -> str:
        if self.embedding_provider == "fastembed":
            return ""
        if self.embedding_api_key is not None:
            return self.embedding_api_key
        return self.openai_api_key if self.embedding_provider == "openai" else ""

    @property
    def effective_generation_model(self) -> str:
        return (
            self.openai_generation_model if self.generation_provider in OPENAI_GENERATION_PROVIDERS
            else self.generation_model
        )

    @property
    def effective_embedding_model(self) -> str:
        return (
            self.openai_embedding_model if self.embedding_provider == "openai"
            else self.embedding_model
        )

    def validate(self) -> None:
        if self.max_upload_bytes <= 0:
            raise ValueError("MAX_UPLOAD_BYTES must be positive")
        if self.chunk_size < 100:
            raise ValueError("CHUNK_SIZE must be at least 100 characters")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be at least 0 and smaller than CHUNK_SIZE")
        if self.retrieval_candidates < 1 or self.default_top_k < 1:
            raise ValueError("RETRIEVAL_CANDIDATES and DEFAULT_TOP_K must be positive")
        if self.rrf_k < 0:
            raise ValueError("RRF_K must be nonnegative")
        self.validate_providers()

    def validate_providers(self) -> None:
        """Validate provider choices and credentials without local indexing settings."""
        if self.generation_provider not in GENERATION_PROVIDERS:
            raise ValueError(
                "GENERATION_PROVIDER must be 'ollama', 'openai', 'openai_responses', "
                "'anthropic' or 'gemini'"
            )
        if self.embedding_provider not in {"ollama", "openai", "fastembed"}:
            raise ValueError("EMBEDDING_PROVIDER must be 'ollama', 'openai' or 'fastembed'")
        if self.rerank_provider not in {"none", "cross_encoder", "cohere"}:
            raise ValueError("RERANK_PROVIDER must be 'none', 'cross_encoder', or 'cohere'")
        for role, endpoint, model in (
            ("GENERATION", self.generation_endpoint, self.effective_generation_model),
            ("EMBEDDING", self.embedding_endpoint, self.effective_embedding_model),
        ):
            if not (role == "EMBEDDING" and self.embedding_provider == "fastembed"):
                _validate_endpoint(endpoint, role)
            if not model.strip():
                raise ValueError(f"{role}_MODEL must not be empty")
        if self.rerank_provider != "none" and not self.rerank_model.strip():
            raise ValueError("RERANK_MODEL must not be empty")
        if self.rerank_provider == "cohere" and not self.cohere_api_key:
            raise ValueError("COHERE_API_KEY is required when RERANK_PROVIDER=cohere")
        if self.rerank_provider == "cohere":
            _validate_endpoint(self.cohere_base_url, "COHERE")


def _validate_endpoint(value: str, role: str) -> None:
    """Reject credentials and ambiguous URLs without echoing private input."""
    try:
        parsed = urlsplit(value)
        valid = (
            parsed.scheme in {"http", "https"} and bool(parsed.hostname)
            and parsed.username is None and parsed.password is None
            and not parsed.query and not parsed.fragment
            and not any(character.isspace() for character in value)
        )
        parsed.port  # Validate the port range and numeric syntax as well.
    except ValueError:
        valid = False
    if not valid:
        raise ValueError(
            f"{role}_BASE_URL must be an HTTP(S) URL without credentials, query or fragment"
        )
