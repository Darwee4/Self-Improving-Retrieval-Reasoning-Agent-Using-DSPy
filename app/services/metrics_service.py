"""
Metrics service for the self-improving RAG system.
Handles performance monitoring, cost tracking, and analytics.
"""

import time
import uuid
from typing import Dict, Any, List, Optional
from datetime import datetime, timedelta
from collections import defaultdict

from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)


class MetricsService:
    """Service for managing metrics, analytics, and performance monitoring."""
    
    def __init__(self):
        """Initialize the metrics service."""
        self.logger = get_logger(__name__)
        self.query_metrics = []
        self.optimization_metrics = []
        self.feedback_data = []
        self.cost_data = []
        self.error_logs = []
        
        # Initialize with some sample data for demonstration
        self._initialize_sample_data()
    
    def _initialize_sample_data(self) -> None:
        """Initialize with sample data for demonstration."""
        # Sample query metrics
        sample_queries = [
            {
                "query_id": str(uuid.uuid4()),
                "question": "What is machine learning?",
                "answer": "Machine learning is a subset of artificial intelligence...",
                "confidence": 0.85,
                "retrieval_time": 0.12,
                "reasoning_time": 0.45,
                "generation_time": 0.23,
                "total_time": 0.80,
                "token_count": 450,
                "cost": 0.009,
                "citations_count": 3,
                "retrieval_precision": 0.8,
                "retrieval_recall": 0.7,
                "timestamp": datetime.now() - timedelta(hours=2)
            },
            {
                "query_id": str(uuid.uuid4()),
                "question": "How does neural network work?",
                "answer": "Neural networks are computing systems inspired by biological neural networks...",
                "confidence": 0.78,
                "retrieval_time": 0.15,
                "reasoning_time": 0.52,
                "generation_time": 0.28,
                "total_time": 0.95,
                "token_count": 520,
                "cost": 0.0104,
                "citations_count": 2,
                "retrieval_precision": 0.7,
                "retrieval_recall": 0.6,
                "timestamp": datetime.now() - timedelta(hours=1)
            }
        ]
        
        self.query_metrics.extend(sample_queries)
        
        # Sample cost data
        sample_costs = [
            {
                "period_start": datetime.now() - timedelta(days=1),
                "period_end": datetime.now(),
                "total_cost": 0.85,
                "query_count": 85,
                "avg_cost_per_query": 0.01,
                "token_usage": {"input": 35000, "output": 15000},
                "cost_breakdown": {"retrieval": 0.1, "reasoning": 0.4, "generation": 0.5}
            }
        ]
        
        self.cost_data.extend(sample_costs)
        
        self.logger.info("Metrics service initialized with sample data")
    
    async def record_query_metrics(self, metrics: Dict[str, Any]) -> str:
        """Record metrics for a query.
        
        Args:
            metrics: Query metrics dictionary
            
        Returns:
            Metrics record ID
        """
        record_id = str(uuid.uuid4())
        metrics["record_id"] = record_id
        metrics["timestamp"] = datetime.now()
        
        self.query_metrics.append(metrics)
        
        self.logger.info(f"Recorded query metrics for {metrics.get('query_id', 'unknown')}")
        return record_id
    
    async def record_optimization_metrics(self, metrics: Dict[str, Any]) -> str:
        """Record metrics for an optimization job.
        
        Args:
            metrics: Optimization metrics dictionary
            
        Returns:
            Metrics record ID
        """
        record_id = str(uuid.uuid4())
        metrics["record_id"] = record_id
        metrics["timestamp"] = datetime.now()
        
        self.optimization_metrics.append(metrics)
        
        self.logger.info(f"Recorded optimization metrics for job {metrics.get('job_id', 'unknown')}")
        return record_id
    
    async def record_cost_data(self, cost_data: Dict[str, Any]) -> str:
        """Record cost data.
        
        Args:
            cost_data: Cost data dictionary
            
        Returns:
            Cost record ID
        """
        record_id = str(uuid.uuid4())
        cost_data["record_id"] = record_id
        cost_data["timestamp"] = datetime.now()
        
        self.cost_data.append(cost_data)
        
        self.logger.info(f"Recorded cost data: ${cost_data.get('total_cost', 0):.4f}")
        return record_id
    
    async def record_error(self, error_data: Dict[str, Any]) -> str:
        """Record error data.
        
        Args:
            error_data: Error data dictionary
            
        Returns:
            Error record ID
        """
        record_id = str(uuid.uuid4())
        error_data["record_id"] = record_id
        error_data["timestamp"] = datetime.now()
        
        self.error_logs.append(error_data)
        
        self.logger.warning(f"Recorded error: {error_data.get('error_type', 'unknown')}")
        return record_id
    
    async def get_performance_metrics(
        self, 
        time_range: Optional[Dict[str, datetime]] = None
    ) -> Dict[str, Any]:
        """Get performance metrics for the RAG system.
        
        Args:
            time_range: Optional time range for filtering
            
        Returns:
            Performance metrics
        """
        try:
            # Filter query metrics by time range if provided
            filtered_metrics = self._filter_by_time_range(self.query_metrics, time_range)
            
            if not filtered_metrics:
                return self._create_empty_performance_metrics()
            
            # Calculate performance metrics
            total_queries = len(filtered_metrics)
            total_time = sum(metric.get("total_time", 0) for metric in filtered_metrics)
            total_cost = sum(metric.get("cost", 0) for metric in filtered_metrics)
            total_tokens = sum(metric.get("token_count", 0) for metric in filtered_metrics)
            
            # Calculate averages
            avg_accuracy = self._calculate_average_confidence(filtered_metrics)
            avg_latency = total_time / total_queries if total_queries > 0 else 0
            cost_per_query = total_cost / total_queries if total_queries > 0 else 0
            
            # Calculate retrieval metrics
            avg_retrieval_precision = sum(
                metric.get("retrieval_precision", 0) for metric in filtered_metrics
            ) / total_queries if total_queries > 0 else 0
            
            avg_retrieval_recall = sum(
                metric.get("retrieval_recall", 0) for metric in filtered_metrics
            ) / total_queries if total_queries > 0 else 0
            
            # Calculate error rate (simplified)
            error_count = len([m for m in filtered_metrics if m.get("confidence", 0) < 0.3])
            error_rate = error_count / total_queries if total_queries > 0 else 0
            
            return {
                "accuracy": round(avg_accuracy, 3),
                "avg_latency": round(avg_latency, 3),
                "cost_per_query": round(cost_per_query, 4),
                "query_count": total_queries,
                "error_rate": round(error_rate, 3),
                "retrieval_precision": round(avg_retrieval_precision, 3),
                "retrieval_recall": round(avg_retrieval_recall, 3),
                "total_tokens": total_tokens,
                "total_cost": round(total_cost, 4),
                "timestamp": datetime.now()
            }
            
        except Exception as e:
            self.logger.error(f"Error calculating performance metrics: {e}")
            return self._create_empty_performance_metrics()
    
    async def get_cost_metrics(
        self, 
        time_range: Optional[Dict[str, datetime]] = None
    ) -> Dict[str, Any]:
        """Get cost metrics for the RAG system.
        
        Args:
            time_range: Optional time range for filtering
            
        Returns:
            Cost metrics
        """
        try:
            # Filter cost data by time range if provided
            filtered_costs = self._filter_by_time_range(self.cost_data, time_range)
            
            if not filtered_costs:
                # Calculate from query metrics if no cost data available
                return await self._calculate_cost_from_queries(time_range)
            
            # Aggregate cost data
            total_cost = sum(cost.get("total_cost", 0) for cost in filtered_costs)
            total_queries = sum(cost.get("query_count", 0) for cost in filtered_costs)
            
            # Aggregate token usage
            token_usage = defaultdict(int)
            for cost in filtered_costs:
                for token_type, count in cost.get("token_usage", {}).items():
                    token_usage[token_type] += count
            
            # Aggregate cost breakdown
            cost_breakdown = defaultdict(float)
            for cost in filtered_costs:
                for component, amount in cost.get("cost_breakdown", {}).items():
                    cost_breakdown[component] += amount
            
            # Calculate time range
            if time_range:
                period_start = time_range.get("start_date", datetime.now() - timedelta(days=1))
                period_end = time_range.get("end_date", datetime.now())
            else:
                # Use the range of available data
                timestamps = [cost.get("timestamp") for cost in filtered_costs if cost.get("timestamp")]
                period_start = min(timestamps) if timestamps else datetime.now() - timedelta(days=1)
                period_end = max(timestamps) if timestamps else datetime.now()
            
            return {
                "total_cost": round(total_cost, 4),
                "query_count": total_queries,
                "avg_cost_per_query": round(total_cost / total_queries, 4) if total_queries > 0 else 0,
                "token_usage": dict(token_usage),
                "cost_breakdown": dict(cost_breakdown),
                "period_start": period_start,
                "period_end": period_end
            }
            
        except Exception as e:
            self.logger.error(f"Error calculating cost metrics: {e}")
            return self._create_empty_cost_metrics()
    
    async def _calculate_cost_from_queries(
        self, 
        time_range: Optional[Dict[str, datetime]] = None
    ) -> Dict[str, Any]:
        """Calculate cost metrics from query metrics.
        
        Args:
            time_range: Optional time range for filtering
            
        Returns:
            Cost metrics calculated from queries
        """
        filtered_queries = self._filter_by_time_range(self.query_metrics, time_range)
        
        if not filtered_queries:
            return self._create_empty_cost_metrics()
        
        total_cost = sum(query.get("cost", 0) for query in filtered_queries)
        total_queries = len(filtered_queries)
        total_tokens = sum(query.get("token_count", 0) for query in filtered_queries)
        
        # Estimate cost breakdown (simplified)
        cost_breakdown = {
            "retrieval": total_cost * 0.1,  # 10% for retrieval
            "reasoning": total_cost * 0.4,  # 40% for reasoning
            "generation": total_cost * 0.5   # 50% for generation
        }
        
        # Calculate time range
        timestamps = [query.get("timestamp") for query in filtered_queries if query.get("timestamp")]
        period_start = min(timestamps) if timestamps else datetime.now() - timedelta(days=1)
        period_end = max(timestamps) if timestamps else datetime.now()
        
        return {
            "total_cost": round(total_cost, 4),
            "query_count": total_queries,
            "avg_cost_per_query": round(total_cost / total_queries, 4) if total_queries > 0 else 0,
            "token_usage": {"total": total_tokens},
            "cost_breakdown": cost_breakdown,
            "period_start": period_start,
            "period_end": period_end
        }
    
    async def get_trend_analysis(self, metric: str, days: int = 7) -> Dict[str, Any]:
        """Get trend analysis for a specific metric.
        
        Args:
            metric: Metric to analyze (accuracy, latency, cost, etc.)
            days: Number of days to analyze
            
        Returns:
            Trend analysis data
        """
        try:
            end_date = datetime.now()
            start_date = end_date - timedelta(days=days)
            
            # Group metrics by day
            daily_metrics = defaultdict(list)
            
            for query in self.query_metrics:
                timestamp = query.get("timestamp")
                if timestamp and start_date <= timestamp <= end_date:
                    day_key = timestamp.date().isoformat()
                    daily_metrics[day_key].append(query)
            
            # Calculate daily averages
            trend_data = {}
            for day, queries in daily_metrics.items():
                if metric == "accuracy":
                    trend_data[day] = self._calculate_average_confidence(queries)
                elif metric == "latency":
                    trend_data[day] = sum(q.get("total_time", 0) for q in queries) / len(queries)
                elif metric == "cost":
                    trend_data[day] = sum(q.get("cost", 0) for q in queries)
                elif metric == "query_count":
                    trend_data[day] = len(queries)
            
            # Calculate overall trend
            days_sorted = sorted(trend_data.keys())
            if len(days_sorted) >= 2:
                first_value = trend_data[days_sorted[0]]
                last_value = trend_data[days_sorted[-1]]
                trend_direction = "improving" if last_value > first_value else "declining" if last_value < first_value else "stable"
                trend_percentage = ((last_value - first_value) / first_value * 100) if first_value > 0 else 0
            else:
                trend_direction = "insufficient_data"
                trend_percentage = 0
            
            return {
                "metric": metric,
                "period_days": days,
                "trend_data": trend_data,
                "trend_direction": trend_direction,
                "trend_percentage": round(trend_percentage, 2),
                "current_value": trend_data.get(days_sorted[-1] if days_sorted else "", 0),
                "analysis_timestamp": datetime.now()
            }
            
        except Exception as e:
            self.logger.error(f"Error calculating trend analysis: {e}")
            return {
                "metric": metric,
                "error": str(e),
                "trend_data": {},
                "trend_direction": "error",
                "analysis_timestamp": datetime.now()
            }
    
    async def get_system_health(self) -> Dict[str, Any]:
        """Get system health overview.
        
        Returns:
            System health information
        """
        try:
            # Calculate recent performance (last 24 hours)
            recent_queries = self._filter_by_time_range(
                self.query_metrics, 
                {"start_date": datetime.now() - timedelta(hours=24)}
            )
            
            # Calculate error rate
            total_recent_queries = len(recent_queries)
            error_queries = len([q for q in recent_queries if q.get("confidence", 0) < 0.3])
            error_rate = error_queries / total_recent_queries if total_recent_queries > 0 else 0
            
            # Calculate average latency
            avg_latency = sum(q.get("total_time", 0) for q in recent_queries) / total_recent_queries if total_recent_queries > 0 else 0
            
            # Check for recent errors
            recent_errors = self._filter_by_time_range(
                self.error_logs,
                {"start_date": datetime.now() - timedelta(hours=1)}
            )
            
            health_status = "healthy"
            if error_rate > 0.1:  # More than 10% error rate
                health_status = "degraded"
            elif recent_errors:
                health_status = "warning"
            
            return {
                "status": health_status,
                "error_rate": round(error_rate, 3),
                "avg_latency": round(avg_latency, 3),
                "recent_queries": total_recent_queries,
                "recent_errors": len(recent_errors),
                "timestamp": datetime.now(),
                "components": {
                    "query_processing": "healthy" if error_rate < 0.05 else "degraded",
                    "retrieval": "healthy",
                    "reasoning": "healthy",
                    "generation": "healthy"
                }
            }
            
        except Exception as e:
            self.logger.error(f"Error calculating system health: {e}")
            return {
                "status": "unhealthy",
                "error": str(e),
                "timestamp": datetime.now()
            }
    
    def _filter_by_time_range(
        self, 
        data: List[Dict[str, Any]], 
        time_range: Optional[Dict[str, datetime]] = None
    ) -> List[Dict[str, Any]]:
        """Filter data by time range.
        
        Args:
            data: List of data records
            time_range: Time range for filtering
            
        Returns:
            Filtered data
        """
        if not time_range:
            return data
        
        start_date = time_range.get("start_date")
        end_date = time_range.get("end_date")
        
        if not start_date and not end_date:
            return data
        
        filtered_data = []
        for record in data:
            timestamp = record.get("timestamp")
            if not timestamp:
                continue
            
            if start_date and timestamp < start_date:
                continue
            if end_date and timestamp > end_date:
                continue
            
            filtered_data.append(record)
        
        return filtered_data
    
    def _calculate_average_confidence(self, metrics: List[Dict[str, Any]]) -> float:
        """Calculate average confidence from metrics.
        
        Args:
            metrics: List of query metrics
            
        Returns:
            Average confidence
        """
        if not metrics:
            return 0.0
        
        total_confidence = sum(metric.get("confidence", 0) for metric in metrics)
        return total_confidence / len(metrics)
    
    def _create_empty_performance_metrics(self) -> Dict[str, Any]:
        """Create empty performance metrics.
        
        Returns:
            Empty performance metrics
        """
        return {
            "accuracy": 0.0,
            "avg_latency": 0.0,
            "cost_per_query": 0.0,
            "query_count": 0,
            "error_rate": 0.0,
            "retrieval_precision": 0.0,
            "retrieval_recall": 0.0,
            "total_tokens": 0,
            "total_cost": 0.0,
            "timestamp": datetime.now()
        }
    
    def _create_empty_cost_metrics(self) -> Dict[str, Any]:
        """Create empty cost metrics.
        
        Returns:
            Empty cost metrics
        """
        return {
            "total_cost": 0.0,
            "query_count": 0,
            "avg_cost_per_query": 0.0,
            "token_usage": {},
            "cost_breakdown": {},
            "period_start": datetime.now() - timedelta(days=1),
            "period_end": datetime.now()
        }
    
    async def health_check(self) -> Dict[str, Any]:
        """Perform health check of the metrics service.
        
        Returns:
            Health status information
        """
        try:
            # Check if we can access and process metrics
            performance_metrics = await self.get_performance_metrics()
            cost_metrics = await self.get_cost_metrics()
            system_health = await self.get_system_health()
            
            metrics_healthy = (
                performance_metrics.get("query_count", 0) >= 0 and
                cost_metrics.get("total_cost", 0) >= 0 and
                system_health.get("status") != "unhealthy"
            )
            
            status = "healthy" if metrics_healthy else "unhealthy"
            
            return {
                "status": status,
                "query_metrics_count": len(self.query_metrics),
                "optimization_metrics_count": len(self.optimization_metrics),
                "cost_records_count": len(self.cost_data),
                "error_logs_count": len(self.error_logs),
                "components": {
                    "performance_tracking": "healthy",
                    "cost_tracking": "healthy",
                    "analytics": "healthy"
                }
            }
            
        except Exception as e:
            self.logger.error(f"Metrics service health check failed: {e}")
            return {
                "status": "unhealthy",
                "error": str(e),
                "components": {
                    "performance_tracking": "unhealthy",
                    "cost_tracking": "unhealthy",
                    "analytics": "unhealthy"
                }
            }


# Factory function
def create_metrics_service() -> MetricsService:
    """Create a metrics service instance.
    
    Returns:
        MetricsService instance
    """
    return MetricsService()
