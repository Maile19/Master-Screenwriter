"""Configuration for Polya AI Screenwriter Trainer."""

from functools import lru_cache
from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

_ROOT_DIR = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(str(_ROOT_DIR / ".env"), ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    ROOT_DIR: Path = Field(default=_ROOT_DIR)
    HOST: str = Field(default="127.0.0.1")
    PORT: int = Field(default=8766)
    DB_PATH: Path = Field(default=_ROOT_DIR / "data" / "polia_screenwriter_kb.db")
    TAXONOMY_PATH: Path = Field(default=_ROOT_DIR / "config" / "screenwriter_taxonomy.json")
    SEEDS_PATH: Path = Field(default=_ROOT_DIR / "config" / "curator_seeds.json")
    QUEUE_PATH: Path = Field(default=_ROOT_DIR / "config" / "sources_queue.txt")
    INBOX_DIR: Path = Field(default=_ROOT_DIR / "inbox")
    COOLDOWN_PATH: Path = Field(default=_ROOT_DIR / "data" / "cooldown_state.json")

    LLM_BASE_URL: str = Field(default="http://127.0.0.1:8080/v1")
    LLM_API_KEY: str = Field(default="")
    LLM_MODEL: str = Field(default="geminis")
    DAILY_LIMIT: int = Field(default=25)
    COOLDOWN_SECONDS: int = Field(default=900)
    MAX_SCENES_PER_SCRIPT: int = Field(default=8)
    LLM_TIMEOUT_SECONDS: int = Field(default=60)
    YTDLP_BIN: str = Field(default="/home/ubuntu/polia-director-trainer/.venv/bin/yt-dlp")

    LOG_LEVEL: str = Field(default="INFO")
    EMBEDDING_DIM: int = Field(default=512)
    APP_VERSION: str = Field(default="0.1.0")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
