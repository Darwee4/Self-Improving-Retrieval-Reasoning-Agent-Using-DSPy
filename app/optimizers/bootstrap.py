"""
BootstrapFewShot optimizer implementation for the self-improving RAG system.
"""

import time
from typing import List, Dict, Any, Optional
from dspy.teleprompt import BootstrapFewShot
import dspy

from app.core.config import settings
from app.core.logging import get_logger
from app.optimizers.metrics import (
    answer_accuracy_metric,
    retrieval_precision_metric,
    faithfulness_metric,
    completeness_metric,
    citation_accuracy_metric
)

logger = get_logger(__name__)


class BootstrapOptimizer:
    """BootstrapFewShot optimizer for DSPy modules."""
    
    def __init__(
        self,
        metric=None,
        max_bootstrapped_demos: int = 8,
        max_labeled_demos: int = 4,
        teacher_settings: Optional[Dict[str, Any]] = None
    ):
        """Initialize the BootstrapFewShot optimizer.
        
        Args:
            metric: Evaluation metric function
            max_bootstrapped_demos: Maximum bootstrapped demonstrations
            max_labeled_demos: Maximum labeled demonstrations
            teacher_settings: Settings for the teacher model
        """
        self.logger = get_logger(__name__)
        
        # Use provided metric or default to answer accuracy
        self.metric = metric or answer_accuracy_metric
        
        # Initialize the DSPy BootstrapFewShot optimizer
        self.optimizer = BootstrapFewShot(
            metric=self.metric,
            max_bootstrapped_demos=max_bootstrapped_demos,
            max_labeled_demos=max_labeled_demos,
            teacher_settings=teacher_settings or {}
        )
        
        self.logger.info("BootstrapFewShot optimizer initialized")
    
    def optimize(
        self,
        module: dspy.Module,
        trainset: List[Dict[str, Any]],
        valset: Optional[List[Dict[str, Any]]] = None,
        **kwargs
    ) -> dspy.Module:
        """Optimize a DSPy module using BootstrapFewShot.
        
        Args:
            module: The DSPy module to optimize
            trainset: Training dataset
            valset: Validation dataset (optional)
            **kwargs: Additional arguments for the optimizer
            
        Returns:
            Optimized DSPy module
        """
        try:
            self.logger.info(f"Starting BootstrapFewShot optimization with {len(trainset)} training examples")
            
            start_time = time.time()
            
            # Convert datasets to DSPy format if needed
            dspy_trainset = self._prepare_dataset(trainset)
            dspy_valset = self._prepare_dataset(valset) if valset else None
            
            # Run optimization
            optimized_module = self.optimizer.compile(
                module,
                trainset=dspy_trainset,
                valset=dspy_valset,
                **kwargs
            )
            
            optimization_time = time.time() - start_time
            self.logger.info(f"BootstrapFewShot optimization completed in {optimization_time:.2f}s")
            
            return optimized_module
            
        except Exception as e:
            self.logger.error(f"BootstrapFewShot optimization failed: {e}")
            raise
    
    def _prepare_dataset(self, dataset: List[Dict[str, Any]]) -> List[dspy.Example]:
        """Prepare dataset for DSPy optimization.
        
        Args:
            dataset: List of training examples
            
        Returns:
            List of DSPy Example objects
        """
        if not dataset:
            return []
        
        dspy_examples = []
        for example in dataset:
            try:
                # Create DSPy Example from dictionary
                dspy_example = dspy.Example(**example)
                dspy_examples.append(dspy_example)
            except Exception as e:
                self.logger.warning(f"Failed to convert example to DSPy format: {e}")
                continue
        
        self.logger.info(f"Prepared {len(dspy_examples)} examples for DSPy optimization")
        return dspy_examples
    
    def evaluate(
        self,
        module: dspy.Module,
        dataset: List[Dict[str, Any]],
        metrics: Optional[List[str]] = None
    ) -> Dict[str, float]:
        """Evaluate a DSPy module on a dataset.
        
        Args:
            module: DSPy module to evaluate
            dataset: Evaluation dataset
            metrics: List of metrics to compute
            
        Returns:
            Dictionary of metric scores
        """
        try:
            self.logger.info(f"Evaluating module on {len(dataset)} examples")
            
            if not metrics:
                metrics = ["accuracy", "precision", "faithfulness", "completeness"]
            
            dspy_dataset = self._prepare_dataset(dataset)
            
            results = {}
            total_score = 0.0
            metric_count = 0
            
            for metric_name in metrics:
                if metric_name == "accuracy":
                    score = self._compute_metric_score(answer_accuracy_metric, module, dspy_dataset)
                elif metric_name == "precision":
                    score = self._compute_metric_score(retrieval_precision_metric, module, dspy_dataset)
                elif metric_name == "faithfulness":
                    score = self._compute_metric_score(faithfulness_metric, module, dspy_dataset)
                elif metric_name == "completeness":
                    score = self._compute_metric_score(completeness_metric, module, dspy_dataset)
                elif metric_name == "citation_accuracy":
                    score = self._compute_metric_score(citation_accuracy_metric, module, dspy_dataset)
                else:
                    self.logger.warning(f"Unknown metric: {metric_name}")
                    continue
                
                results[metric_name] = score
                total_score += score
                metric_count += 1
            
            # Calculate overall score
            if metric_count > 0:
                results["overall_score"] = total_score / metric_count
            
            self.logger.info(f"Evaluation completed: {results}")
            return results
            
        except Exception as e:
            self.logger.error(f"Evaluation failed: {e}")
            return {"error": str(e)}
    
    def _compute_metric_score(
        self,
        metric_func,
        module: dspy.Module,
        dataset: List[dspy.Example]
    ) -> float:
        """Compute a single metric score.
        
        Args:
            metric_func: Metric function
            module: DSPy module
            dataset: Evaluation dataset
            
        Returns:
            Metric score
        """
        try:
            total_score = 0.0
            count = 0
            
            for example in dataset:
                try:
                    # Run the module on the example
                    prediction = module(example)
                    
                    # Compute metric score
                    score = metric_func(example, prediction)
                    total_score += score
                    count += 1
                    
                except Exception as e:
                    self.logger.warning(f"Failed to compute metric for example: {e}")
                    continue
            
            return total_score / count if count > 0 else 0.0
            
        except Exception as e:
            self.logger.error(f"Metric computation failed: {e}")
            return 0.0
    
    def create_training_dataset(
        self,
        query_history: List[Dict[str, Any]],
        feedback_data: List[Dict[str, Any]],
        min_rating: int = 3
    ) -> List[Dict[str, Any]]:
        """Create training dataset from query history and feedback.
        
        Args:
            query_history: List of query history entries
            feedback_data: List of feedback entries
            min_rating: Minimum rating to include in training data
            
        Returns:
            Training dataset
        """
        try:
            training_examples = []
            
            # Create mapping from query_id to feedback
            feedback_map = {}
            for feedback in feedback_data:
                query_id = feedback.get("query_id")
                if query_id and feedback.get("rating", 0) >= min_rating:
                    feedback_map[query_id] = feedback
            
            # Create training examples from query history with positive feedback
            for query in query_history:
                query_id = query.get("query_id")
                if query_id in feedback_map:
                    feedback = feedback_map[query_id]
                    
                    # Create training example
                    example = {
                        "question": query.get("question", ""),
                        "context": query.get("result", {}).get("context", []),
                        "answer": feedback.get("correct_answer") or query.get("result", {}).get("answer", ""),
                        "rating": feedback.get("rating", 0),
                        "relevant_docs": [doc.get("content", "") for doc in query.get("result", {}).get("citations", [])],
                        "citations": [f"[{i+1}]" for i in range(len(query.get("result", {}).get("citations", [])))]
                    }
                    
                    training_examples.append(example)
            
            self.logger.info(f"Created {len(training_examples)} training examples from feedback data")
            return training_examples
            
        except Exception as e:
            self.logger.error(f"Failed to create training dataset: {e}")
            return []
    
    def get_optimization_config(self) -> Dict[str, Any]:
        """Get optimization configuration.
        
        Returns:
            Configuration dictionary
        """
        return {
            "optimizer_type": "bootstrap_few_shot",
            "max_bootstrapped_demos": self.optimizer.max_bootstrapped_demos,
            "max_labeled_demos": self.optimizer.max_labeled_demos,
            "metric": self.metric.__name__ if hasattr(self.metric, '__name__') else str(self.metric),
            "teacher_settings": getattr(self.optimizer, 'teacher_settings', {})
        }


# Factory function
def create_bootstrap_optimizer(
    metric=None,
    max_bootstrapped_demos: int = 8,
    max_labeled_demos: int = 4
) -> BootstrapOptimizer:
    """Create a BootstrapFewShot optimizer instance.
    
    Args:
        metric: Evaluation metric function
        max_bootstrapped_demos: Maximum bootstrapped demonstrations
        max_labeled_demos: Maximum labeled demonstrations
        
    Returns:
        BootstrapOptimizer instance
    """
    return BootstrapOptimizer(
        metric=metric,
        max_bootstrapped_demos=max_bootstrapped_demos,
        max_labeled_demos=max_labeled_demos
    )
