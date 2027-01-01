from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    base_url: str = "https://canine.org"
    robots_url: str = "https://canine.org/robots.txt"
    sitemap_url: str = "https://canine.org/sitemap_index.xml"
    crawler_user_agent: str = (
        "CanineRAGStudentProject/0.1 (+https://github.com/collegeboundcaleb/canine-rag)"
    )
    crawler_rate_limit_rps: float = Field(default=1.5, gt=0, le=2.0)
    request_timeout_seconds: float = 15.0
    max_retries: int = 3
    excluded_sitemaps: list[str] = Field(
        default_factory=lambda: ["cc-event-sitemap.xml", "testimonials-sitemap.xml"]
    )
    supabase_url: str = ""
    supabase_service_key: str = ""
    gemini_api_key: str = ""
    embedding_model: str = "gemini-embedding-2"
    embedding_dimensions: int = 768

    generation_model: str = "gemini-3.5-flash-lite"
    rag_top_k: int = 5
    rag_min_similarity: float = 0.35

@lru_cache
def get_settings() -> Settings:
    return Settings()