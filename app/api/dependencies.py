"""
FastAPI dependencies for the self-improving RAG system.
Provides dependency injection for services and components.
"""

from fastapi import Depends, HTTPException, status
from typing import Optional

from app.services.rag_service import RAGService, create_rag_service
from app.services.optimization_service import OptimizationService, create_optimization_service
from app.services.metrics_service import MetricsService, create_metrics_service
from app.core.logging import get_logger

logger = get_logger(__name__)


# Service instances (singleton pattern)
_rag_service: Optional[RAGService] = None
_optimization_service: Optional[OptimizationService] = None
_metrics_service: Optional[MetricsService] = None


def get_rag_service() -> RAGService:
    """Get or create RAG service instance.
    
    Returns:
        RAGService instance
    """
    global _rag_service
    if _rag_service is None:
        try:
            _rag_service = create_rag_service()
            logger.info("RAG service initialized")
        except Exception as e:
            logger.error(f"Failed to initialize RAG service: {e}")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="RAG service is not available"
            )
    return _rag_service


def get_optimization_service() -> OptimizationService:
    """Get or create optimization service instance.
    
    Returns:
        OptimizationService instance
    """
    global _optimization_service
    if _optimization_service is None:
        try:
            _optimization_service = create_optimization_service()
            logger.info("Optimization service initialized")
        except Exception as e:
            logger.error(f"Failed to initialize optimization service: {e}")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Optimization service is not available"
            )
    return _optimization_service


def get_metrics_service() -> MetricsService:
    """Get or create metrics service instance.
    
    Returns:
        MetricsService instance
    """
    global _metrics_service
    if _metrics_service is None:
        try:
            _metrics_service = create_metrics_service()
            logger.info("Metrics service initialized")
        except Exception as e:
            logger.error(f"Failed to initialize metrics service: {e}")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Metrics service is not available"
            )
    return _metrics_service


# Authentication and authorization dependencies (placeholder implementations)
async def verify_api_key(api_key: Optional[str] = None) -> str:
    """Verify API key (placeholder implementation).
    
    Args:
        api_key: API key from request header
        
    Returns:
        User ID or identifier
        
    Raises:
        HTTPException: If API key is invalid
    """
    # In a real implementation, this would validate against a database
    # For now, we'll use a simple placeholder
    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="API key is required"
        )
    
    # Simple validation - in production, use proper authentication
    if api_key == "test-key" or api_key.startswith("sk-"):
        return "user"
    else:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key"
        )


async def get_current_user(api_key: str = Depends(verify_api_key)) -> str:
    """Get current user from API key.
    
    Args:
        api_key: Verified API key
        
    Returns:
        User identifier
    """
    return api_key


# Rate limiting dependency (placeholder implementation)
async def rate_limit_check(user: str = Depends(get_current_user)) -> bool:
    """Check rate limit for user.
    
    Args:
        user: User identifier
        
    Returns:
        True if within rate limit
        
    Raises:
        HTTPException: If rate limit exceeded
    """
    # In a real implementation, this would check against Redis or similar
    # For now, we'll use a simple placeholder that always allows requests
    return True


# Health check dependency
async def health_check_dependency(
    rag_service: RAGService = Depends(get_rag_service),
    optimization_service: OptimizationService = Depends(get_optimization_service),
    metrics_service: MetricsService = Depends(get_metrics_service)
) -> dict:
    """Health check dependency that verifies all services are healthy.
    
    Args:
        rag_service: RAG service instance
        optimization_service: Optimization service instance
        metrics_service: Metrics service instance
        
    Returns:
        Health status
        
    Raises:
        HTTPException: If any service is unhealthy
    """
    try:
        rag_health = await rag_service.health_check()
        opt_health = await optimization_service.health_check()
        metrics_health = await metrics_service.health_check()
        
        all_healthy = (
            rag_health.get("status") == "healthy" and
            opt_health.get("status") == "healthy" and
            metrics_health.get("status") == "healthy"
        )
        
        if not all_healthy:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="One or more services are unhealthy"
            )
        
        return {
            "rag_service": rag_health,
            "optimization_service": opt_health,
            "metrics_service": metrics_health
        }
        
    except Exception as e:
        logger.error(f"Health check dependency failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Service health check failed"
        )


# Configuration dependency
async def get_config_dependency() -> dict:
    """Get configuration dependency.
    
    Returns:
        Configuration information
    """
    from app.core.config import settings
    
    return {
        "llm_model": settings.llm_model,
        "vector_db": settings.vector_db,
        "embedding_model": settings.embedding_model,
        "environment": settings.environment,
        "log_level": settings.log_level
    }


# Cleanup function for shutting down services
async def shutdown_services():
    """Cleanup function to shutdown services gracefully."""
    global _rag_service, _optimization_service, _metrics_service
    
    logger.info("Shutting down services...")
    
    if _rag_service:
        # Perform any necessary cleanup for RAG service
        logger.info("RAG service shut down")
    
    if _optimization_service:
        # Perform any necessary cleanup for optimization service
        logger.info("Optimization service shut down")
    
    if _metrics_service:
        # Perform any necessary cleanup for metrics service
        logger.info("Metrics service shut down")
    
    logger.info("All services shut down successfully")
