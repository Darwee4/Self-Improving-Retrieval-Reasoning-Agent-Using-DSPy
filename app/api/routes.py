"""
FastAPI routes for the self-improving RAG system.
Implements all API endpoints with proper error handling and validation.
"""

import time
import uuid
from typing import List, Optional
from fastapi import APIRouter, HTTPException, Depends, status, BackgroundTasks
from fastapi.responses import JSONResponse

from app.api.models import (
    QueryRequest,
    QueryResponse,
    OptimizationRequest,
    OptimizationResponse,
    OptimizationResult,
    FeedbackRequest,
    FeedbackResponse,
    ModelsResponse,
    PerformanceMetricsResponse,
    CostMetricsResponse,
    HealthResponse,
    ErrorResponse,
    BatchQueryRequest,
    BatchQueryResponse,
    MetricsTimeRange
)
from app.api.dependencies import get_rag_service, get_optimization_service, get_metrics_service
from app.services.rag_service import RAGService
from app.services.optimization_service import OptimizationService
from app.services.metrics_service import MetricsService
from app.core.logging import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/api/v1", tags=["rag"])


@router.post(
    "/query",
    response_model=QueryResponse,
    summary="Query the RAG system",
    description="Ask a question and get an answer with citations and confidence scores",
    responses={
        200: {"description": "Successful response"},
        400: {"description": "Invalid request"},
        500: {"description": "Internal server error"}
    }
)
async def query_rag(
    request: QueryRequest,
    background_tasks: BackgroundTasks,
    rag_service: RAGService = Depends(get_rag_service)
) -> QueryResponse:
    """Query the RAG system with a question."""
    try:
        start_time = time.time()
        
        # Generate query ID for tracking
        query_id = str(uuid.uuid4())
        
        logger.info(f"Processing query {query_id}: {request.question[:100]}...")
        
        # Process the query
        result = await rag_service.process_query(
            question=request.question,
            top_k=request.top_k,
            filters=request.filters,
            output_format=request.output_format,
            calibrate_confidence=request.calibrate_confidence,
            query_id=query_id
        )
        
        # Add query ID to result
        result["query_id"] = query_id
        
        # Calculate processing time
        processing_time = time.time() - start_time
        
        # Log successful query
        logger.info(f"Query {query_id} completed in {processing_time:.3f}s")
        
        return QueryResponse(**result)
        
    except Exception as e:
        logger.error(f"Query processing error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=ErrorResponse(
                error="QueryProcessingError",
                message=str(e),
                query_id=query_id if 'query_id' in locals() else None,
                timestamp=time.time()
            ).dict()
        )


@router.post(
    "/batch-query",
    response_model=BatchQueryResponse,
    summary="Batch query processing",
    description="Process multiple queries in batch mode",
    responses={
        200: {"description": "Successful batch processing"},
        400: {"description": "Invalid request"},
        500: {"description": "Internal server error"}
    }
)
async def batch_query(
    request: BatchQueryRequest,
    background_tasks: BackgroundTasks,
    rag_service: RAGService = Depends(get_rag_service)
) -> BatchQueryResponse:
    """Process multiple queries in batch mode."""
    try:
        start_time = time.time()
        
        logger.info(f"Processing batch of {len(request.queries)} queries")
        
        results = []
        successful_queries = 0
        failed_queries = 0
        
        # Process queries sequentially or in parallel
        for query_request in request.queries:
            try:
                query_id = str(uuid.uuid4())
                
                result = await rag_service.process_query(
                    question=query_request.question,
                    top_k=query_request.top_k,
                    filters=query_request.filters,
                    output_format=query_request.output_format,
                    calibrate_confidence=query_request.calibrate_confidence,
                    query_id=query_id
                )
                
                result["query_id"] = query_id
                results.append(QueryResponse(**result))
                successful_queries += 1
                
            except Exception as e:
                logger.error(f"Failed to process query in batch: {e}")
                failed_queries += 1
                # Continue processing other queries
        
        total_time = time.time() - start_time
        
        logger.info(f"Batch processing completed: {successful_queries} successful, {failed_queries} failed")
        
        return BatchQueryResponse(
            results=results,
            total_queries=len(request.queries),
            successful_queries=successful_queries,
            failed_queries=failed_queries,
            total_time=total_time,
            avg_time_per_query=total_time / len(request.queries) if request.queries else 0
        )
        
    except Exception as e:
        logger.error(f"Batch query processing error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=ErrorResponse(
                error="BatchProcessingError",
                message=str(e),
                timestamp=time.time()
            ).dict()
        )


@router.post(
    "/optimize",
    response_model=OptimizationResponse,
    summary="Start optimization job",
    description="Start a new optimization job to improve the RAG system",
    responses={
        202: {"description": "Optimization job started"},
        400: {"description": "Invalid optimization request"},
        500: {"description": "Internal server error"}
    }
)
async def start_optimization(
    request: OptimizationRequest,
    background_tasks: BackgroundTasks,
    optimization_service: OptimizationService = Depends(get_optimization_service)
) -> OptimizationResponse:
    """Start a new optimization job."""
    try:
        logger.info(f"Starting optimization job with optimizer: {request.optimizer}")
        
        # Start optimization job
        job_info = await optimization_service.start_optimization_job(
            training_data=request.training_data,
            optimizer_type=request.optimizer,
            config=request.config or {},
            max_training_examples=request.max_training_examples,
            validation_split=request.validation_split
        )
        
        # Schedule background task for optimization
        background_tasks.add_task(
            optimization_service.run_optimization_job,
            job_info["job_id"]
        )
        
        return OptimizationResponse(**job_info)
        
    except Exception as e:
        logger.error(f"Optimization start error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=ErrorResponse(
                error="OptimizationStartError",
                message=str(e),
                timestamp=time.time()
            ).dict()
        )


@router.get(
    "/optimize/{job_id}",
    response_model=OptimizationResult,
    summary="Get optimization job status",
    description="Get the status and results of an optimization job",
    responses={
        200: {"description": "Job status retrieved"},
        404: {"description": "Job not found"},
        500: {"description": "Internal server error"}
    }
)
async def get_optimization_status(
    job_id: str,
    optimization_service: OptimizationService = Depends(get_optimization_service)
) -> OptimizationResult:
    """Get optimization job status and results."""
    try:
        job_status = await optimization_service.get_optimization_status(job_id)
        
        if not job_status:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=ErrorResponse(
                    error="JobNotFound",
                    message=f"Optimization job {job_id} not found",
                    timestamp=time.time()
                ).dict()
            )
        
        return OptimizationResult(**job_status)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Optimization status error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=ErrorResponse(
                error="OptimizationStatusError",
                message=str(e),
                timestamp=time.time()
            ).dict()
        )


@router.post(
    "/feedback",
    response_model=FeedbackResponse,
    summary="Provide feedback",
    description="Provide feedback on a previous query to help improve the system",
    responses={
        200: {"description": "Feedback recorded"},
        400: {"description": "Invalid feedback"},
        500: {"description": "Internal server error"}
    }
)
async def submit_feedback(
    request: FeedbackRequest,
    rag_service: RAGService = Depends(get_rag_service)
) -> FeedbackResponse:
    """Submit feedback for a query."""
    try:
        logger.info(f"Recording feedback for query {request.query_id}")
        
        # Record feedback
        feedback_id = await rag_service.record_feedback(
            query_id=request.query_id,
            rating=request.rating,
            comment=request.comment,
            correct_answer=request.correct_answer
        )
        
        return FeedbackResponse(
            status="success",
            message="Feedback recorded successfully",
            query_id=request.query_id,
            feedback_id=feedback_id
        )
        
    except Exception as e:
        logger.error(f"Feedback submission error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=ErrorResponse(
                error="FeedbackError",
                message=str(e),
                timestamp=time.time()
            ).dict()
        )


@router.get(
    "/metrics/performance",
    response_model=PerformanceMetricsResponse,
    summary="Get performance metrics",
    description="Get overall performance metrics for the RAG system",
    responses={
        200: {"description": "Performance metrics retrieved"},
        500: {"description": "Internal server error"}
    }
)
async def get_performance_metrics(
    time_range: Optional[MetricsTimeRange] = None,
    metrics_service: MetricsService = Depends(get_metrics_service)
) -> PerformanceMetricsResponse:
    """Get performance metrics for the RAG system."""
    try:
        metrics = await metrics_service.get_performance_metrics(time_range)
        return PerformanceMetricsResponse(**metrics)
        
    except Exception as e:
        logger.error(f"Performance metrics error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=ErrorResponse(
                error="MetricsError",
                message=str(e),
                timestamp=time.time()
            ).dict()
        )


@router.get(
    "/metrics/cost",
    response_model=CostMetricsResponse,
    summary="Get cost metrics",
    description="Get cost metrics and breakdown for the RAG system",
    responses={
        200: {"description": "Cost metrics retrieved"},
        500: {"description": "Internal server error"}
    }
)
async def get_cost_metrics(
    time_range: Optional[MetricsTimeRange] = None,
    metrics_service: MetricsService = Depends(get_metrics_service)
) -> CostMetricsResponse:
    """Get cost metrics for the RAG system."""
    try:
        metrics = await metrics_service.get_cost_metrics(time_range)
        return CostMetricsResponse(**metrics)
        
    except Exception as e:
        logger.error(f"Cost metrics error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=ErrorResponse(
                error="CostMetricsError",
                message=str(e),
                timestamp=time.time()
            ).dict()
        )


@router.get(
    "/models",
    response_model=ModelsResponse,
    summary="Get model versions",
    description="Get information about available model versions",
    responses={
        200: {"description": "Model information retrieved"},
        500: {"description": "Internal server error"}
    }
)
async def get_models(
    optimization_service: OptimizationService = Depends(get_optimization_service)
) -> ModelsResponse:
    """Get information about available model versions."""
    try:
        models_info = await optimization_service.get_model_versions()
        return ModelsResponse(**models_info)
        
    except Exception as e:
        logger.error(f"Models info error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=ErrorResponse(
                error="ModelsError",
                message=str(e),
                timestamp=time.time()
            ).dict()
        )


@router.post(
    "/models/{version}/activate",
    summary="Activate model version",
    description="Activate a specific model version for production use",
    responses={
        200: {"description": "Model activated successfully"},
        404: {"description": "Model version not found"},
        500: {"description": "Internal server error"}
    }
)
async def activate_model(
    version: str,
    optimization_service: OptimizationService = Depends(get_optimization_service)
) -> JSONResponse:
    """Activate a specific model version."""
    try:
        success = await optimization_service.activate_model_version(version)
        
        if not success:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=ErrorResponse(
                    error="ModelNotFound",
                    message=f"Model version {version} not found",
                    timestamp=time.time()
                ).dict()
            )
        
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            content={
                "status": "success",
                "message": f"Model version {version} activated successfully",
                "active_model": version
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Model activation error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=ErrorResponse(
                error="ModelActivationError",
                message=str(e),
                timestamp=time.time()
            ).dict()
        )


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    description="Check the health status of the RAG system",
    responses={
        200: {"description": "System is healthy"},
        503: {"description": "System is unhealthy"}
    }
)
async def health_check(
    rag_service: RAGService = Depends(get_rag_service),
    optimization_service: OptimizationService = Depends(get_optimization_service),
    metrics_service: MetricsService = Depends(get_metrics_service)
) -> HealthResponse:
    """Health check endpoint."""
    try:
        # Check component health
        components = {}
        
        # Check RAG service
        try:
            rag_health = await rag_service.health_check()
            components["rag_service"] = "healthy"
        except Exception as e:
            components["rag_service"] = f"unhealthy: {str(e)}"
        
        # Check optimization service
        try:
            opt_health = await optimization_service.health_check()
            components["optimization_service"] = "healthy"
        except Exception as e:
            components["optimization_service"] = f"unhealthy: {str(e)}"
        
        # Check metrics service
        try:
            metrics_health = await metrics_service.health_check()
            components["metrics_service"] = "healthy"
        except Exception as e:
            components["metrics_service"] = f"unhealthy: {str(e)}"
        
        # Determine overall status
        unhealthy_components = [comp for comp, status in components.items() if "unhealthy" in status]
        overall_status = "healthy" if not unhealthy_components else "unhealthy"
        
        # Get system information
        import psutil
        import os
        
        system_info = {
            "memory_usage": f"{psutil.virtual_memory().percent}%",
            "cpu_usage": f"{psutil.cpu_percent()}%",
            "disk_usage": f"{psutil.disk_usage('/').percent}%",
            "process_memory": f"{psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024:.1f} MB"
        }
        
        return HealthResponse(
            status=overall_status,
            model_version="1.0.0",  # This should come from the service
            uptime=time.time() - psutil.boot_time(),
            timestamp=time.time(),
            components=components
        )
        
    except Exception as e:
        logger.error(f"Health check error: {e}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=ErrorResponse(
                error="HealthCheckError",
                message=str(e),
                timestamp=time.time()
            ).dict()
        )


# Additional utility endpoints
@router.get(
    "/version",
    summary="Get API version",
    description="Get the current API version information",
    responses={200: {"description": "Version information retrieved"}}
)
async def get_version() -> JSONResponse:
    """Get API version information."""
    return JSONResponse(
        content={
            "version": "1.0.0",
            "api_version": "v1",
            "dspy_version": "2.0.0",
            "supported_optimizers": ["bootstrap_few_shot", "mipro"],
            "supported_vector_dbs": ["chromadb", "elasticsearch", "colbert"]
        }
    )


@router.get(
    "/config",
    summary="Get configuration",
    description="Get the current system configuration (without sensitive information)",
    responses={200: {"description": "Configuration retrieved"}}
)
async def get_config() -> JSONResponse:
    """Get system configuration (non-sensitive)."""
    from app.core.config import settings
    
    config = {
        "llm_model": settings.llm_model,
        "vector_db": settings.vector_db,
        "embedding_model": settings.embedding_model,
        "optimization_metric": settings.optimization_metric,
        "environment": settings.environment,
        "log_level": settings.log_level,
        "rate_limit": settings.rate_limit,
        "cost_tracking_enabled": settings.cost_tracking_enabled
    }
    
    return JSONResponse(content=config)
