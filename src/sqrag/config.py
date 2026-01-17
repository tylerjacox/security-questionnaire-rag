"""Configuration management for the Security Questionnaire RAG System."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv


@dataclass
class Config:
    """Application configuration loaded from environment variables."""

    anthropic_api_key: str = ""
    chroma_persist_dir: Path = field(default_factory=lambda: Path("./data/vectorstore"))
    embedding_model: str = "all-MiniLM-L6-v2"
    chunk_size: int = 500
    chunk_overlap: int = 50
    retrieval_top_k: int = 5
    claude_model: str = "claude-sonnet-4-20250514"

    @classmethod
    def from_env(cls, env_file: str | None = None) -> "Config":
        """Load configuration from environment variables.

        Args:
            env_file: Optional path to .env file.

        Returns:
            Config instance populated from environment.

        Raises:
            ValueError: If required configuration is missing.
        """
        if env_file:
            load_dotenv(env_file)
        else:
            load_dotenv()

        api_key = os.getenv("ANTHROPIC_API_KEY", "")
        if not api_key:
            raise ValueError(
                "ANTHROPIC_API_KEY environment variable is required. "
                "Set it in your environment or in a .env file."
            )

        chroma_dir = os.getenv("CHROMA_PERSIST_DIR", "./data/vectorstore")
        embedding_model = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
        chunk_size = int(os.getenv("CHUNK_SIZE", "500"))
        chunk_overlap = int(os.getenv("CHUNK_OVERLAP", "50"))
        retrieval_top_k = int(os.getenv("RETRIEVAL_TOP_K", "5"))
        claude_model = os.getenv("CLAUDE_MODEL", "claude-sonnet-4-20250514")

        return cls(
            anthropic_api_key=api_key,
            chroma_persist_dir=Path(chroma_dir),
            embedding_model=embedding_model,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            retrieval_top_k=retrieval_top_k,
            claude_model=claude_model,
        )


# Global config instance, initialized lazily
_config: Config | None = None


def get_config() -> Config:
    """Get the global configuration instance.

    Returns:
        The global Config instance.
    """
    global _config
    if _config is None:
        _config = Config.from_env()
    return _config


def init_config(env_file: str | None = None) -> Config:
    """Initialize the global configuration.

    Args:
        env_file: Optional path to .env file.

    Returns:
        The initialized Config instance.
    """
    global _config
    _config = Config.from_env(env_file)
    return _config
