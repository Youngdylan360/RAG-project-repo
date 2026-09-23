from __future__ import annotations

from pydantic_settings import BaseSettings
from functools import lru_cache
from dotenv import load_dotenv
from pathlib import Path
import os

load_dotenv(Path(__file__).resolve().parents[1] / "home_routes" / ".env")
google_api_key = os.getenv("GOOGLE_API_KEY")
hugging_face_api_key = os.getenv("HUGGINGFACEHUB_API_TOKEN")
tracing = os.getenv("LANGSMITH_TRACING")


class Settings(BaseSettings):
    google_api_key: str = google_api_key
    llm_model: str = "gemini-3.5-flash-lite"
    embedding_model: str = "gemini-embedding-001"
    llm_fallback_model: str = "gemini-3.6-flash"
    max_retries: int = 3

    langchain_api_key: str = ""
    langchain_project: str = "production-api"
    langchain_tracing: bool = True

    model_config = {"env_file": ".env", "extra": "ignore"}

    # @property
    # def is_production(self) -> bool:
    #     return self.

    @staticmethod
    @lru_cache
    def get_settings() -> Settings:
        return Settings()


status = Settings.get_settings()
