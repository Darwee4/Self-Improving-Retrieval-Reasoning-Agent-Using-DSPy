"""
Performance metrics for the self-improving RAG system.
Implements comprehensive evaluation metrics for RAG performance.
"""

import time
from typing import Dict, Any, List, Optional, Tuple
import evaluate
from sklearn.metrics import precision_score, recall_score, f1_score
import numpy as np
from rouge_score import rouge_scorer

from app.core.config import settings
from app.core.logging import get_logger, metrics_logger

logger = get_logger(__name__)


class PerformanceMetrics:
    """Performance metrics tracker for the RAG system."""
    
    def __init__(self):
        """Initialize performance metrics."""
        self.metrics = {}
        self.history = []
        self.rouge_scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        
        # Initialize evaluation metrics
        self.bleu = evaluate.load('bleu')
        self.bertscore = evaluate.load('bertscore')
    
    def compute_answer_accuracy(self, ground_truth: str, prediction: str) -> float:
        """Compute answer accuracy using multiple methods.
        
        Args:
            ground_truth: Ground truth answer
            prediction: Predicted answer
            
        Returns:
            Accuracy score (0-1)
        """
        try:
            # Exact match
            exact_match = 1.0 if ground_truth.strip().lower() == prediction.strip().lower() else 0.0
            
            # ROUGE scores
            rouge_scores = self.rouge_scorer.score(ground_truth, prediction)
            rouge1 = rouge_scores['rouge1'].fmeasure
            rouge2 = rouge_scores['rouge2'].fmeasure
            rougeL = rouge_scores['rougeL'].fmeasure
            
            # BLEU score
            bleu_score = self.bleu.compute(
                predictions=[prediction],
                references=[[ground_truth]]
            )['bleu']
            
            # BERTScore
            bertscore_result = self.bertscore.compute(
                predictions=[prediction],
                references=[ground_truth],
                lang="en"
            )
            bertscore_f1 = bertscore_result['f1'][0]
            
            # Combined score (weighted average)
            combined_score = (
                0.1 * exact_match +
                0.3 * rouge1 +
                0.2 * rouge2 +
                0.2 * rougeL +
                0.1 * bleu_score +
                0.1 * bertscore_f1
            )
            
            return min(max(combined_score, 0.0), 1.0)
            
        except Exception as e:
            logger.error(f"Error computing answer accuracy: {e}")
            return 0.0
    
    def compute_retrieval_precision(self, retrieved_docs: List[Dict], relevant_docs: List[str]) -> float:
        """Compute retrieval precision.
        
        Args:
            retrieved_docs: Retrieved documents with metadata
            relevant_docs: List of relevant document IDs or contents
            
        Returns:
            Precision score (0-1)
        """
        try:
            if not retrieved_docs:
                return 0.0
            
            # Extract retrieved document contents or IDs
            retrieved_contents = []
            for doc in retrieved_docs:
                if isinstance(doc, dict):
                    retrieved_contents.append(doc.get('content', ''))
                else:
                    retrieved_contents.append(str(doc))
            
            # Simple content-based matching for precision
            relevant_set = set([doc.lower().strip() for doc in relevant_docs])
            retrieved_set = set([doc.lower().strip() for doc in retrieved_contents])
            
            # Calculate precision
            true_positives = len(relevant_set.intersection(retrieved_set))
            total_retrieved = len(retrieved_set)
            
            precision = true_positives / total_retrieved if total_retrieved > 0 else 0.0
            return min(max(precision, 0.0), 1.0)
            
        except Exception as e:
            logger.error(f"Error computing retrieval precision: {e}")
            return 0.0
    
    def compute_retrieval_recall(self, retrieved_docs: List[Dict], relevant_docs: List[str]) -> float:
        """Compute retrieval recall.
        
        Args:
            retrieved_docs: Retrieved documents with metadata
            relevant_docs: List of relevant document IDs or contents
            
        Returns:
            Recall score (0-1)
        """
        try:
            if not relevant_docs:
                return 0.0
            
            # Extract retrieved document contents or IDs
            retrieved_contents = []
            for doc in retrieved_docs:
                if isinstance(doc, dict):
                    retrieved_contents.append(doc.get('content', ''))
                else:
                    retrieved_contents.append(str(doc))
            
            # Simple content-based matching for recall
            relevant_set = set([doc.lower().strip() for doc in relevant_docs])
            retrieved_set = set([doc.lower().strip() for doc in retrieved_contents])
            
            # Calculate recall
            true_positives = len(relevant_set.intersection(retrieved_set))
            total_relevant = len(relevant_set)
            
            recall = true_positives / total_relevant if total_relevant > 0 else 0.0
            return min(max(recall, 0.0), 1.0)
            
        except Exception as e:
            logger.error(f"Error computing retrieval recall: {e}")
            return 0.0
    
    def compute_faithfulness(self, answer: str, context: List[str]) -> float:
        """Compute faithfulness (how well answer is supported by context).
        
        Args:
            answer: Generated answer
            context: Retrieved context documents
            
        Returns:
            Faithfulness score (0-1)
        """
        try:
            # Simple implementation: check if answer sentences are supported by context
            answer_sentences = [s.strip() for s in answer.split('.') if s.strip()]
            context_text = ' '.join(context).lower()
            
            supported_sentences = 0
            for sentence in answer_sentences:
                sentence_lower = sentence.lower()
                # Check if key phrases from sentence appear in context
                key_phrases = self._extract_key_phrases(sentence_lower)
                if any(phrase in context_text for phrase in key_phrases):
                    supported_sentences += 1
            
            faithfulness = supported_sentences / len(answer_sentences) if answer_sentences else 1.0
            return min(max(faithfulness, 0.0), 1.0)
            
        except Exception as e:
            logger.error(f"Error computing faithfulness: {e}")
            return 0.0
    
    def compute_completeness(self, question: str, answer: str) -> float:
        """Compute completeness (how well answer addresses all aspects of question).
        
        Args:
            question: Original question
            answer: Generated answer
            
        Returns:
            Completeness score (0-1)
        """
        try:
            # Extract question aspects (key phrases)
            question_aspects = self._extract_key_phrases(question.lower())
            
            if not question_aspects:
                return 1.0  # No specific aspects to check
            
            answer_lower = answer.lower()
            covered_aspects = 0
            
            for aspect in question_aspects:
                if aspect in answer_lower:
                    covered_aspects += 1
            
            completeness = covered_aspects / len(question_aspects)
            return min(max(completeness, 0.0), 1.0)
            
        except Exception as e:
            logger.error(f"Error computing completeness: {e}")
            return 0.0
    
    def compute_citation_accuracy(self, citations: List[Dict], ground_truth_citations: List[str]) -> float:
        """Compute citation accuracy.
        
        Args:
            citations: Generated citations
            ground_truth_citations: Ground truth citation references
            
        Returns:
            Citation accuracy score (0-1)
        """
        try:
            if not citations and not ground_truth_citations:
                return 1.0  # No citations expected or provided
            
            if not citations:
                return 0.0  # Citations expected but none provided
            
            # Extract citation references
            citation_refs = set()
            for citation in citations:
                if isinstance(citation, dict):
                    ref = citation.get('reference', '')
                    if ref:
                        citation_refs.add(ref)
                else:
                    citation_refs.add(str(citation))
            
            ground_truth_refs = set(ground_truth_citations)
            
            # Calculate precision and recall
            true_positives = len(citation_refs.intersection(ground_truth_refs))
            precision = true_positives / len(citation_refs) if citation_refs else 0.0
            recall = true_positives / len(ground_truth_refs) if ground_truth_refs else 0.0
            
            # F1 score for citation accuracy
            if precision + recall > 0:
                f1 = 2 * (precision * recall) / (precision + recall)
            else:
                f1 = 0.0
            
            return min(max(f1, 0.0), 1.0)
            
        except Exception as e:
            logger.error(f"Error computing citation accuracy: {e}")
            return 0.0
    
    def compute_latency_metrics(self, start_time: float, end_time: float) -> Dict[str, float]:
        """Compute latency metrics.
        
        Args:
            start_time: Start timestamp
            end_time: End timestamp
            
        Returns:
            Dictionary with latency metrics
        """
        total_time = end_time - start_time
        return {
            "total_latency": total_time,
            "latency_p50": total_time,  # For single measurement
            "latency_p95": total_time,
            "latency_p99": total_time
        }
    
    def compute_cost_metrics(self, token_count: int, cost_per_token: float = 0.00002) -> Dict[str, float]:
        """Compute cost metrics.
        
        Args:
            token_count: Total tokens used
            cost_per_token: Cost per token in USD
            
        Returns:
            Dictionary with cost metrics
        """
        total_cost = token_count * cost_per_token
        return {
            "total_cost": total_cost,
            "cost_per_query": total_cost,
            "token_count": token_count,
            "cost_per_token": cost_per_token
        }
    
    def _extract_key_phrases(self, text: str) -> List[str]:
        """Extract key phrases from text.
        
        Args:
            text: Input text
            
        Returns:
            List of key phrases
        """
        # Simple implementation: extract meaningful phrases
        words = text.split()
        key_phrases = []
        
        # Skip common stop words
        stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'}
        
        # Extract 2-3 word phrases
        for i in range(len(words) - 1):
            phrase = ' '.join(words[i:i+2])
            if len(phrase) > 3 and not all(word in stop_words for word in phrase.split()):
                key_phrases.append(phrase)
        
        # Also include individual meaningful words
        for word in words:
            if len(word) > 3 and word not in stop_words:
                key_phrases.append(word)
        
        return list(set(key_phrases))  # Remove duplicates
    
    def evaluate_complete_pipeline(
        self,
        question: str,
        ground_truth: str,
        answer: str,
        context: List[str],
        citations: List[Dict],
        retrieved_docs: List[Dict],
        relevant_docs: List[str],
        start_time: float,
        end_time: float,
        token_count: int
    ) -> Dict[str, Any]:
        """Evaluate complete RAG pipeline performance.
        
        Args:
            question: Original question
            ground_truth: Ground truth answer
            answer: Generated answer
            context: Retrieved context
            citations: Generated citations
            retrieved_docs: Retrieved documents with metadata
            relevant_docs: Relevant document IDs or contents
            start_time: Pipeline start time
            end_time: Pipeline end time
            token_count: Total tokens used
            
        Returns:
            Comprehensive evaluation metrics
        """
        try:
            metrics = {}
            
            # Answer quality metrics
            metrics["answer_accuracy"] = self.compute_answer_accuracy(ground_truth, answer)
            metrics["faithfulness"] = self.compute_faithfulness(answer, context)
            metrics["completeness"] = self.compute_completeness(question, answer)
            
            # Retrieval metrics
            metrics["retrieval_precision"] = self.compute_retrieval_precision(retrieved_docs, relevant_docs)
            metrics["retrieval_recall"] = self.compute_retrieval_recall(retrieved_docs, relevant_docs)
            
            # Citation metrics
            ground_truth_citations = [f"[{i+1}]" for i in range(len(relevant_docs))]  # Simple ground truth
            metrics["citation_accuracy"] = self.compute_citation_accuracy(citations, ground_truth_citations)
            
            # Performance metrics
            latency_metrics = self.compute_latency_metrics(start_time, end_time)
            metrics.update(latency_metrics)
            
            # Cost metrics
            cost_metrics = self.compute_cost_metrics(token_count)
            metrics.update(cost_metrics)
            
            # Overall score (weighted average)
            weights = {
                "answer_accuracy": 0.3,
                "faithfulness": 0.2,
                "completeness": 0.15,
                "retrieval_precision": 0.15,
                "retrieval_recall": 0.1,
                "citation_accuracy": 0.1
            }
            
            overall_score = sum(metrics[metric] * weight for metric, weight in weights.items())
            metrics["overall_score"] = overall_score
            
            # Store in history
            self.history.append({
                "timestamp": time.time(),
                "metrics": metrics.copy(),
                "question": question
            })
            
            # Update current metrics
            self.metrics = metrics
            
            # Log metrics
            metrics_logger.log_query_metrics(
                query_id=str(hash(question)),  # Simple hash for query ID
                question=question,
                answer=answer,
                confidence=metrics.get("answer_accuracy", 0.0),
                retrieval_time=latency_metrics["total_latency"] * 0.3,  # Estimate
                reasoning_time=latency_metrics["total_latency"] * 0.4,  # Estimate
                generation_time=latency_metrics["total_latency"] * 0.3,  # Estimate
                total_time=latency_metrics["total_latency"],
                token_count=token_count,
                cost=cost_metrics["total_cost"],
                citations_count=len(citations),
                retrieval_precision=metrics["retrieval_precision"],
                retrieval_recall=metrics["retrieval_recall"]
            )
            
            return metrics
            
        except Exception as e:
            logger.error(f"Error in complete pipeline evaluation: {e}")
            return {
                "answer_accuracy": 0.0,
                "faithfulness": 0.0,
                "completeness": 0.0,
                "retrieval_precision": 0.0,
                "retrieval_recall": 0.0,
                "citation_accuracy": 0.0,
                "overall_score": 0.0,
                "error": str(e)
            }
    
    def get_performance_summary(self) -> Dict[str, Any]:
        """Get performance summary across all evaluations.
        
        Returns:
            Performance summary
        """
        if not self.history:
            return {"message": "No evaluation data available"}
        
        recent_metrics = [entry["metrics"] for entry in self.history[-100:]]  # Last 100 evaluations
        
        summary = {}
        for metric in recent_metrics[0].keys():
            if metric not in ["error", "timestamp"]:
                values = [m[metric] for m in recent_metrics if metric in m and not isinstance(m[metric], str)]
                if values:
                    summary[f"{metric}_mean"] = np.mean(values)
                    summary[f"{metric}_std"] = np.std(values)
                    summary[f"{metric}_p50"] = np.percentile(values, 50)
                    summary[f"{metric}_p95"] = np.percentile(values, 95)
        
        summary["total_evaluations"] = len(self.history)
        summary["evaluation_period"] = self.history[-1]["timestamp"] - self.history[0]["timestamp"] if len(self.history) > 1 else 0
        
        return summary


# Global metrics instance
performance_metrics = PerformanceMetrics()


# DSPy-compatible metric functions
def answer_accuracy_metric(example, pred, trace=None) -> float:
    """DSPy-compatible answer accuracy metric.
    
    Args:
        example: Example with ground truth
        pred: Prediction from model
        trace: Optional trace
        
    Returns:
        Accuracy score (0-1)
    """
    ground_truth = getattr(example, 'answer', '')
    prediction = getattr(pred, 'answer', '')
    
    return performance_metrics.compute_answer_accuracy(ground_truth, prediction)


def retrieval_precision_metric(example, pred, trace=None) -> float:
    """DSPy-compatible retrieval precision metric.
    
    Args:
        example: Example with relevant documents
        pred: Prediction with retrieved documents
        trace: Optional trace
        
    Returns:
        Precision score (0-1)
    """
    relevant_docs = getattr(example, 'relevant_docs', [])
    retrieved_docs = getattr(pred, 'retrieved_docs', [])
    
    return performance_metrics.compute_retrieval_precision(retrieved_docs, relevant_docs)


def faithfulness_metric(example, pred, trace=None) -> float:
    """DSPy-compatible faithfulness metric.
    
    Args:
        example: Example with context
        pred: Prediction with answer
        trace: Optional trace
        
    Returns:
        Faithfulness score (0-1)
    """
    context = getattr(example, 'context', [])
    answer = getattr(pred, 'answer', '')
    
    return performance_metrics.compute_faithfulness(answer, context)


def completeness_metric(example, pred, trace=None) -> float:
    """DSPy-compatible completeness metric.
    
    Args:
        example: Example with question
        pred: Prediction with answer
        trace: Optional trace
        
    Returns:
        Completeness score (0-1)
    """
    question = getattr(example, 'question', '')
    answer = getattr(pred, 'answer', '')
    
    return performance_metrics.compute_completeness(question, answer)


def citation_accuracy_metric(example, pred, trace=None) -> float:
    """DSPy-compatible citation accuracy metric.
    
    Args:
        example: Example with ground truth citations
        pred: Prediction with citations
        trace: Optional trace
        
    Returns:
        Citation accuracy score (0-1)
    """
    ground_truth_citations = getattr(example, 'citations', [])
    citations = getattr(pred, 'citations', [])
    
    return performance_metrics.compute_citation_accuracy(citations, ground_truth_citations)
