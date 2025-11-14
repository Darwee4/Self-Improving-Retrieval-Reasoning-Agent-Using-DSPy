"""
Configuration management for the self-improving RAG system.
Uses Pydantic for environment variable validation and settings management.
"""

import os
from typing import Optional, List
from pydantic import BaseSettings, Field


class Settings(BaseSettings):
    """Application settings with environment variable validation."""
    
    # LLM Configuration
    llm_model: str = Field(default="gpt-4-turbo-preview", env="LLM_MODEL")
    llm_api_key: str = Field(..., env="LLM_API_KEY")
    llm_temperature: float = Field(default=0.0, env="LLM_TEMPERATURE")
    llm_max_tokens: int = Field(default=1000, env="LLM_MAX_TOKENS")
    
    # Vector Store Configuration
    vector_db: str = Field(default="chromadb", env="VECTOR_DB")
    vector_db_host: str = Field(default="localhost", env="VECTOR_DB_HOST")
    vector_db_port: int = Field(default=8000, env="VECTOR_DB_PORT")
    embedding_model: str = Field(default="text-embedding-3-small", env="EMBEDDING_MODEL")
    embedding_api_key: Optional[str] = Field(None, env="EMBEDDING_API_KEY")
    
    # DSPy Configuration
    dspy_cache_dir: str = Field(default="./cache", env="DSPY_CACHE_DIR")
    dspy_log_level: str = Field(default="INFO", env="DSPY_LOG_LEVEL")
    
    # Optimization Configuration
    optimization_metric: str = Field(default="answer_accuracy", env="OPTIMIZATION_METRIC")
    optimization_scheduler: str = Field(default="0 2 * * *", env="OPTIMIZATION_SCHEDULER")
    min_improvement_threshold: float = Field(default=0.05, env="MIN_IMPROVEMENT_THRESHOLD")
    
    # API Configuration
    api_host: str = Field(default="0.0.0.0", env="API_HOST")
    api_port: int = Field(default=8000, env="API_PORT")
    api_workers: int = Field(default=4, env="API_WORKERS")
    rate_limit: str = Field(default="100/minute", env="RATE_LIMIT")
    api_secret_key: str = Field(..., env="API_SECRET_KEY")
    jwt_secret_key: str = Field(..., env="JWT_SECRET_KEY")
    
    # Database Configuration
    database_url: str = Field(default="postgresql://user:password@localhost:5432/rag_db", env="DATABASE_URL")
    redis_url: str = Field(default="redis://localhost:6379/0", env="REDIS_URL")
    
    # Monitoring Configuration
    prometheus_port: int = Field(default=9090, env="PROMETHEUS_PORT")
    log_level: str = Field(default="INFO", env="LOG_LEVEL")
    enable_tracing: bool = Field(default=True, env="ENABLE_TRACING")
    
    # Cost Tracking
    cost_tracking_enabled: bool = Field(default=True, env="COST_TRACKING_ENABLED")
    openai_price_per_1k_input: float = Field(default=0.01, env="OPENAI_PRICE_PER_1K_INPUT")
    openai_price_per_1k_output: float = Field(default=0.03, env="OPENAI_PRICE_PER_1K_OUTPUT")
    
    # Security
    enable_rate_limiting: bool = Field(default=True, env="ENABLE_RATE_LIMITING")
    enable_authentication: bool = Field(default=True, env="ENABLE_AUTHENTICATION")
    allowed_origins: List[str] = Field(default=["http://localhost:3000", "http://localhost:8000"], env="ALLOWED_ORIGINS")
    
    # Development
    debug: bool = Field(default=True, env="DEBUG")
    environment: str = Field(default="development", env="ENVIRONMENT")
    
    # Elasticsearch (optional)
    elasticsearch_host: str = Field(default="localhost", env="ELASTICSEARCH_HOST")
    elasticsearch_port: int = Field(default=9200, env="ELASTICSEARCH_PORT")
    elasticsearch_username: Optional[str] = Field(None, env="ELASTICSEARCH_USERNAME")
    elasticsearch_password: Optional[str] = Field(None, env="ELASTICSEARCH_PASSWORD")
    
    # ColBERT (optional)
    colbert_endpoint: Optional[str] = Field(None, env="COLBERT_ENDPOINT")
    
    class Config:
        """Pydantic configuration."""
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


# Global settings instance
settings = Settings()


def get_settings() -> Settings:
    """Get the global settings instance.
    
    Returns:
        Settings: The application settings
    """
    return settings


def validate_settings() -> None:
    """Validate that all required settings are properly configured.
    
    Raises:
        ValueError: If required settings are missing or invalid
    """
    if not settings.llm_api_key:
        raise ValueError("LLM_API_KEY is required")
    
    if not settings.api_secret_key or settings.api_secret_key == "your_secret_key_here_change_this_in_production":
        raise ValueError("API_SECRET_KEY must be set to a secure value in production")
    
    if not settings.jwt_secret_key or settings.jwt_secret_key == "your_jwt_secret_here_change_this_in_production":
        raise ValueError("JWT_SECRET_KEY must be set to a secure value in production")
    
    # Validate vector database configuration
    if settings.vector_db not in ["chromadb", "elasticsearch", "colbert"]:
        raise ValueError(f"Unsupported vector database: {settings.vector_db}")
    
    # Validate embedding model configuration
    if settings.embedding_model.startswith("text-embedding") and not settings.embedding_api_key:
        raise ValueError("EMBEDDING_API_KEY is required for OpenAI embedding models")
    
    # Validate optimization metric
    valid_metrics = ["answer_accuracy", "retrieval_precision", "faithfulness", "completeness"]
    if settings.optimization_metric not in valid_metrics:
        raise ValueError(f"Unsupported optimization metric: {settings.optimization_metric}")


# Validate settings on import
try:
    validate_settings()
except ValueError as e:
    if os.getenv("ENVIRONMENT") == "development":
        print(f"Warning: {e}")
    else:
        raise
