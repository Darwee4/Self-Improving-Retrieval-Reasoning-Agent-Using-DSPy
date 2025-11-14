"""
FastAPI routes and models for the self-improving RAG system.
Contains API endpoints for querying, optimization, and metrics.
"""

from .models import (
    QueryRequest,
    QueryResponse,
    OptimizationRequest,
    OptimizationResponse,
    FeedbackRequest,
    MetricsResponse,
    HealthResponse
)
from .routes import router
from .dependencies import get_rag_service, get_optimization_service

__all__ = [
    "QueryRequest",
    "QueryResponse", 
    "OptimizationRequest",
    "OptimizationResponse",
    "FeedbackRequest",
    "MetricsResponse",
    "HealthResponse",
    "router",
    "get_rag_service",
    "get_optimization_service",
]
