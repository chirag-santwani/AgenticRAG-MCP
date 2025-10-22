from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # OpenAI Configuration
    openai_api_key: str
    embedding_model: str = "text-embedding-3-large"
    embedding_dimensions: int = 3072
    llm_model: str = "gpt-4o-mini"

    # Redis Configuration
    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_password: Optional[str] = None
    redis_db: int = 0

    # MCP Server Configuration
    mcp_server_url: str = "http://localhost:8080"

    # Text Processing
    chunk_size: int = 1000
    chunk_overlap: int = 200

    # SEC EDGAR
    sec_user_agent: str

    # FastAPI Settings
    backend_host: str = "0.0.0.0"
    backend_port: int = 8000

    # Streamlit Settings
    streamlit_port: int = 8501

    class Config:
        env_file = ".env"
        case_sensitive = False


# Global settings instance
settings = Settings()
