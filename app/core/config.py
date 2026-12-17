from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Centralized application configuration.
    Values are loaded from the .env file.
    """

    # Application settings
    app_name: str = "Brand_QA_Agent"
    app_env: str = "development"

    # Google Gemini configuration
    google_api_key: str 
    gemini_model: str 
    gemini_embedding_model: str 

    # ChromaDB configuration
    chroma_persist_directory: str = "./chroma_db"
    chroma_collection_name: str = "brand_documents"

    # RAG configuration
    chunk_size: int = Field(default=400, gt=0)
    chunk_overlap: int = Field(default=50, ge=0)
    retrieval_top_k: int = Field(default=5, gt=0)
    max_retries: int = Field(default=1, ge=0)

    # Load environment variables
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore"
    )


@lru_cache
def get_settings() -> Settings:
    """
    Return cached application settings.
    Avoids loading configuration repeatedly.
    """
    settings = Settings()

    # Validate chunk configuration
    if settings.chunk_overlap >= settings.chunk_size:
        raise ValueError(
            "CHUNK_OVERLAP must be smaller than CHUNK_SIZE"
        )

    return settings


# Application-wide settings instance
settings = get_settings()
