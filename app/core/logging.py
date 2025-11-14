"""
Logging configuration for the self-improving RAG system.
Provides structured logging with correlation IDs and integration with OpenTelemetry.
"""

import logging
import sys
import json
from typing import Any, Dict, Optional
from datetime import datetime
import uuid

from .config import settings


class StructuredFormatter(logging.Formatter):
    """JSON formatter for structured logging."""
    
    def format(self, record: logging.LogRecord) -> str:
        """Format log record as JSON.
        
        Args:
            record: Log record to format
            
        Returns:
            str: JSON-formatted log entry
        """
        log_entry: Dict[str, Any] = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }
        
        # Add correlation ID if available
        if hasattr(record, 'correlation_id'):
            log_entry["correlation_id"] = record.correlation_id
        
        # Add extra fields
        if record.exc_info:
            log_entry["exception"] = self.formatException(record.exc_info)
        if hasattr(record, 'extra_fields'):
            log_entry.update(record.extra_fields)
        
        return json.dumps(log_entry)


class CorrelationFilter(logging.Filter):
    """Filter to add correlation ID to log records."""
    
    def filter(self, record: logging.LogRecord) -> bool:
        """Add correlation ID to log record if not present.
        
        Args:
            record: Log record to filter
            
        Returns:
            bool: Always True (record is not filtered out)
        """
        if not hasattr(record, 'correlation_id'):
            record.correlation_id = str(uuid.uuid4())
        return True


def setup_logging() -> None:
    """Setup logging configuration for the application.
    
    Configures:
    - JSON formatting for structured logging
    - Correlation IDs for request tracing
    - Appropriate log levels based on environment
    - Console and file handlers
    """
    # Create root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, settings.log_level.upper()))
    
    # Clear existing handlers
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)
    
    # Create formatter
    formatter = StructuredFormatter()
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    console_handler.addFilter(CorrelationFilter())
    root_logger.addHandler(console_handler)
    
    # File handler (only in production)
    if settings.environment == "production":
        file_handler = logging.FileHandler("app.log")
        file_handler.setFormatter(formatter)
        file_handler.addFilter(CorrelationFilter())
        root_logger.addHandler(file_handler)
    
    # Set specific log levels for noisy libraries
    logging.getLogger("chromadb").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("elasticsearch").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)
    
    # Log startup message
    logger = logging.getLogger(__name__)
    logger.info(
        "Logging configured",
        extra={
            "extra_fields": {
                "environment": settings.environment,
                "log_level": settings.log_level,
                "version": "1.0.0"
            }
        }
    )


def get_logger(name: str) -> logging.Logger:
    """Get a logger instance with the given name.
    
    Args:
        name: Logger name (usually __name__)
        
    Returns:
        logging.Logger: Configured logger instance
    """
    return logging.getLogger(name)


class LogContext:
    """Context manager for logging with correlation ID and additional fields."""
    
    def __init__(self, correlation_id: Optional[str] = None, **extra_fields: Any):
        """Initialize log context.
        
        Args:
            correlation_id: Optional correlation ID for request tracing
            **extra_fields: Additional fields to include in all logs
        """
        self.correlation_id = correlation_id or str(uuid.uuid4())
        self.extra_fields = extra_fields
        self.old_factory = None
    
    def __enter__(self) -> "LogContext":
        """Enter the context and set up logging factory.
        
        Returns:
            LogContext: The context instance
        """
        self.old_factory = logging.getLogRecordFactory()
        
        def record_factory(*args: Any, **kwargs: Any) -> logging.LogRecord:
            """Custom log record factory to add correlation ID and extra fields."""
            record = self.old_factory(*args, **kwargs)
            record.correlation_id = self.correlation_id
            record.extra_fields = self.extra_fields
            return record
        
        logging.setLogRecordFactory(record_factory)
        return self
    
    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Exit the context and restore the original log record factory.
        
        Args:
            exc_type: Exception type if an exception occurred
            exc_val: Exception value if an exception occurred
            exc_tb: Exception traceback if an exception occurred
        """
        logging.setLogRecordFactory(self.old_factory)


# Metrics logging for performance monitoring
class MetricsLogger:
    """Logger for performance metrics and business metrics."""
    
    def __init__(self):
        """Initialize metrics logger."""
        self.logger = logging.getLogger("metrics")
    
    def log_query_metrics(
        self,
        query_id: str,
        question: str,
        answer: str,
        confidence: float,
        retrieval_time: float,
        reasoning_time: float,
        generation_time: float,
        total_time: float,
        token_count: int,
        cost: float,
        citations_count: int,
        retrieval_precision: Optional[float] = None,
        retrieval_recall: Optional[float] = None
    ) -> None:
        """Log metrics for a query.
        
        Args:
            query_id: Unique identifier for the query
            question: The user's question
            answer: Generated answer
            confidence: Confidence score (0-1)
            retrieval_time: Time taken for retrieval (seconds)
            reasoning_time: Time taken for reasoning (seconds)
            generation_time: Time taken for answer generation (seconds)
            total_time: Total end-to-end time (seconds)
            token_count: Total tokens used
            cost: Estimated cost in USD
            citations_count: Number of citations provided
            retrieval_precision: Precision of retrieval (optional)
            retrieval_recall: Recall of retrieval (optional)
        """
        metrics = {
            "query_id": query_id,
            "question_length": len(question),
            "answer_length": len(answer),
            "confidence": confidence,
            "retrieval_time": retrieval_time,
            "reasoning_time": reasoning_time,
            "generation_time": generation_time,
            "total_time": total_time,
            "token_count": token_count,
            "cost": cost,
            "citations_count": citations_count,
            "retrieval_precision": retrieval_precision,
            "retrieval_recall": retrieval_recall,
        }
        
        self.logger.info(
            "Query metrics",
            extra={"extra_fields": metrics}
        )
    
    def log_optimization_metrics(
        self,
        job_id: str,
        optimizer: str,
        baseline_metrics: Dict[str, float],
        optimized_metrics: Dict[str, float],
        improvement: Dict[str, float],
        training_time: float,
        training_examples: int
    ) -> None:
        """Log metrics for an optimization run.
        
        Args:
            job_id: Optimization job ID
            optimizer: Optimizer used (BootstrapFewShot, MIPRO, etc.)
            baseline_metrics: Metrics before optimization
            optimized_metrics: Metrics after optimization
            improvement: Improvement percentages
            training_time: Time taken for optimization (seconds)
            training_examples: Number of training examples used
        """
        metrics = {
            "job_id": job_id,
            "optimizer": optimizer,
            "baseline_metrics": baseline_metrics,
            "optimized_metrics": optimized_metrics,
            "improvement": improvement,
            "training_time": training_time,
            "training_examples": training_examples,
        }
        
        self.logger.info(
            "Optimization metrics",
            extra={"extra_fields": metrics}
        )
    
    def log_error_metrics(
        self,
        error_type: str,
        error_message: str,
        component: str,
        query_id: Optional[str] = None,
        stack_trace: Optional[str] = None
    ) -> None:
        """Log error metrics.
        
        Args:
            error_type: Type of error (e.g., "retrieval_error", "llm_error")
            error_message: Error message
            component: Component where error occurred
            query_id: Query ID if applicable
            stack_trace: Stack trace if available
        """
        error_metrics = {
            "error_type": error_type,
            "error_message": error_message,
            "component": component,
            "query_id": query_id,
            "stack_trace": stack_trace,
        }
        
        self.logger.error(
            "Error occurred",
            extra={"extra_fields": error_metrics}
        )


# Global metrics logger instance
metrics_logger = MetricsLogger()
