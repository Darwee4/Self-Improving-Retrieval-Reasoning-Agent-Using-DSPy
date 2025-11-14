"""
Optimization modules for the self-improving RAG system.
Contains DSPy optimizers and metrics for self-improvement.
"""

from .bootstrap import BootstrapOptimizer
from .mipro import MIPROOptimizer
from .metrics import (
    PerformanceMetrics,
    answer_accuracy_metric,
    retrieval_precision_metric,
    faithfulness_metric,
    completeness_metric,
    citation_accuracy_metric
)

__all__ = [
    "BootstrapOptimizer",
    "MIPROOptimizer",
    "PerformanceMetrics",
    "answer_accuracy_metric",
    "retrieval_precision_metric",
    "faithfulness_metric",
    "completeness_metric",
    "citation_accuracy_metric",
]
