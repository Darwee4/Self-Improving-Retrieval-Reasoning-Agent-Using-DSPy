"""
Pydantic models for FastAPI request/response schemas.
"""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
from datetime import datetime
from enum import Enum


class QueryRequest(BaseModel):
    """Request model for query endpoint."""
    
    question: str = Field(..., description="The question to answer")
    top_k: int = Field(default=5, description="Number of documents to retrieve")
    filters: Optional[Dict[str, Any]] = Field(default=None, description="Metadata filters for retrieval")
    output_format: str = Field(default="paragraph", description="Output format: paragraph, bullet_points, numbered_list, summary")
    calibrate_confidence: bool = Field(default=True, description="Whether to calibrate confidence scores")


class Citation(BaseModel):
    """Citation model for source references."""
    
    document_id: int = Field(..., description="Document identifier")
    reference: str = Field(..., description="Citation reference (e.g., [1])")
    content_snippet: str = Field(..., description="Snippet of cited content")
    confidence: float = Field(..., description="Citation confidence (0-1)")
    source_score: Optional[float] = Field(None, description="Retrieval score of source")
    source_metadata: Optional[Dict[str, Any]] = Field(None, description="Source metadata")
    retriever: Optional[str] = Field(None, description="Retriever that found this document")


class QualityMetrics(BaseModel):
    """Quality metrics for answer evaluation."""
    
    overall_quality: float = Field(..., description="Overall quality score (0-1)")
    faithfulness: float = Field(..., description="Faithfulness to context (0-1)")
    completeness: float = Field(..., description="Completeness of answer (0-1)")


class PerformanceMetrics(BaseModel):
    """Performance metrics for the query."""
    
    retrieval_time: float = Field(..., description="Retrieval time in seconds")
    reasoning_time: float = Field(..., description="Reasoning time in seconds")
    generation_time: float = Field(..., description="Answer generation time in seconds")
    total_time: float = Field(..., description="Total end-to-end time in seconds")
    token_count: int = Field(..., description="Total tokens used")
    cost: float = Field(..., description="Estimated cost in USD")


class QueryResponse(BaseModel):
    """Response model for query endpoint."""
    
    answer: str = Field(..., description="Generated answer")
    formatted_answer: str = Field(..., description="Answer formatted according to request")
    confidence: float = Field(..., description="Confidence score (0-1)")
    calibrated_confidence: float = Field(..., description="Calibrated confidence score (0-1)")
    citations: List[Citation] = Field(..., description="Source citations")
    quality_metrics: QualityMetrics = Field(..., description="Answer quality metrics")
    performance_metrics: PerformanceMetrics = Field(..., description="Performance metrics")
    reasoning_chain: Optional[List[Dict[str, Any]]] = Field(None, description="Reasoning steps for complex questions")
    question_complexity: str = Field(..., description="Question complexity: simple, medium, complex")
    context_used_count: int = Field(..., description="Number of context documents used")
    query_id: str = Field(..., description="Unique identifier for the query")


class OptimizerType(str, Enum):
    """Available optimizer types."""
    
    BOOTSTRAP_FEW_SHOT = "bootstrap_few_shot"
    MIPRO = "mipro"
    BAYESIAN_SIGNATURE = "bayesian_signature"


class OptimizationRequest(BaseModel):
    """Request model for optimization endpoint."""
    
    training_data: str = Field(..., description="Path to training data or dataset identifier")
    optimizer: OptimizerType = Field(..., description="Optimizer to use")
    config: Optional[Dict[str, Any]] = Field(default=None, description="Optimizer configuration")
    max_training_examples: int = Field(default=100, description="Maximum training examples to use")
    validation_split: float = Field(default=0.2, description="Validation split ratio")


class OptimizationStatus(str, Enum):
    """Optimization job status."""
    
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class OptimizationResponse(BaseModel):
    """Response model for optimization endpoint."""
    
    job_id: str = Field(..., description="Optimization job ID")
    status: OptimizationStatus = Field(..., description="Job status")
    message: str = Field(..., description="Status message")
    created_at: datetime = Field(..., description="Job creation timestamp")
    estimated_completion: Optional[datetime] = Field(None, description="Estimated completion time")


class OptimizationResult(BaseModel):
    """Result model for optimization job."""
    
    job_id: str = Field(..., description="Optimization job ID")
    status: OptimizationStatus = Field(..., description="Job status")
    progress: float = Field(..., description="Progress percentage (0-100)")
    metrics: Optional[Dict[str, Any]] = Field(None, description="Optimization metrics")
    baseline_metrics: Optional[Dict[str, Any]] = Field(None, description="Baseline metrics before optimization")
    optimized_metrics: Optional[Dict[str, Any]] = Field(None, description="Optimized metrics after optimization")
    improvement: Optional[Dict[str, float]] = Field(None, description="Improvement percentages")
    error_message: Optional[str] = Field(None, description="Error message if job failed")


class FeedbackRequest(BaseModel):
    """Request model for feedback endpoint."""
    
    query_id: str = Field(..., description="Query ID to provide feedback for")
    rating: int = Field(..., ge=1, le=5, description="Rating from 1 (poor) to 5 (excellent)")
    comment: Optional[str] = Field(None, description="Optional comment or correction")
    correct_answer: Optional[str] = Field(None, description="Correct answer if the generated answer was wrong")


class FeedbackResponse(BaseModel):
    """Response model for feedback endpoint."""
    
    status: str = Field(..., description="Feedback status")
    message: str = Field(..., description="Feedback message")
    query_id: str = Field(..., description="Query ID")
    feedback_id: str = Field(..., description="Feedback ID")


class ModelVersion(BaseModel):
    """Model version information."""
    
    version: str = Field(..., description="Model version identifier")
    metrics: Dict[str, float] = Field(..., description="Performance metrics")
    active: bool = Field(..., description="Whether this version is active")
    created_at: datetime = Field(..., description="Creation timestamp")
    training_examples: int = Field(..., description="Number of training examples used")


class ModelsResponse(BaseModel):
    """Response model for models endpoint."""
    
    models: List[ModelVersion] = Field(..., description="Available model versions")
    active_model: str = Field(..., description="Currently active model version")


class MetricsTimeRange(BaseModel):
    """Time range for metrics query."""
    
    start_date: datetime = Field(..., description="Start date for metrics")
    end_date: datetime = Field(..., description="End date for metrics")


class PerformanceMetricsResponse(BaseModel):
    """Response model for performance metrics endpoint."""
    
    accuracy: float = Field(..., description="Average answer accuracy")
    avg_latency: float = Field(..., description="Average latency in seconds")
    cost_per_query: float = Field(..., description="Average cost per query in USD")
    query_count: int = Field(..., description="Total query count")
    error_rate: float = Field(..., description="Error rate percentage")
    retrieval_precision: float = Field(..., description="Average retrieval precision")
    retrieval_recall: float = Field(..., description="Average retrieval recall")
    timestamp: datetime = Field(..., description="Metrics timestamp")


class CostMetricsResponse(BaseModel):
    """Response model for cost metrics endpoint."""
    
    total_cost: float = Field(..., description="Total cost in USD")
    query_count: int = Field(..., description="Total query count")
    avg_cost_per_query: float = Field(..., description="Average cost per query")
    token_usage: Dict[str, int] = Field(..., description="Token usage breakdown")
    cost_breakdown: Dict[str, float] = Field(..., description="Cost breakdown by component")
    period_start: datetime = Field(..., description="Period start timestamp")
    period_end: datetime = Field(..., description="Period end timestamp")


class HealthResponse(BaseModel):
    """Response model for health check endpoint."""
    
    status: str = Field(..., description="Service status")
    model_version: str = Field(..., description="Current model version")
    uptime: float = Field(..., description="Service uptime in seconds")
    timestamp: datetime = Field(..., description="Health check timestamp")
    components: Dict[str, str] = Field(..., description="Component status")


class ErrorResponse(BaseModel):
    """Error response model."""
    
    error: str = Field(..., description="Error type")
    message: str = Field(..., description="Error message")
    detail: Optional[Dict[str, Any]] = Field(None, description="Error details")
    query_id: Optional[str] = Field(None, description="Query ID if applicable")
    timestamp: datetime = Field(..., description="Error timestamp")


class BatchQueryRequest(BaseModel):
    """Request model for batch query processing."""
    
    queries: List[QueryRequest] = Field(..., description="List of queries to process")
    parallel: bool = Field(default=False, description="Whether to process queries in parallel")


class BatchQueryResponse(BaseModel):
    """Response model for batch query processing."""
    
    results: List[QueryResponse] = Field(..., description="Query results")
    total_queries: int = Field(..., description="Total queries processed")
    successful_queries: int = Field(..., description="Number of successful queries")
    failed_queries: int = Field(..., description="Number of failed queries")
    total_time: float = Field(..., description="Total processing time in seconds")
    avg_time_per_query: float = Field(..., description="Average time per query in seconds")
