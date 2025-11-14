"""
RAG service for the self-improving RAG system.
Orchestrates the complete RAG pipeline including retrieval, reasoning, and generation.
"""

import time
import uuid
from typing import Dict, Any, List, Optional
import dspy
from dspy.teleprompt import BootstrapFewShot

from app.dspy_modules.retriever import create_retriever, RetrievalConfig
from app.dspy_modules.reasoning import create_reasoning_orchestrator
from app.dspy_modules.generator import create_answer_generation_pipeline
from app.core.config import settings
from app.core.logging import get_logger, metrics_logger

logger = get_logger(__name__)


class RAGService:
    """RAG service that orchestrates the complete retrieval-augmented generation pipeline."""
    
    def __init__(self):
        """Initialize the RAG service with all components."""
        self.logger = get_logger(__name__)
        self._initialize_dspy()
        self._initialize_components()
        self.query_history = {}
        self.feedback_store = {}
    
    def _initialize_dspy(self) -> None:
        """Initialize DSPy with the configured language model."""
        try:
            # Configure DSPy with the language model
            if settings.llm_model.startswith("gpt"):
                import openai
                lm = dspy.OpenAI(
                    model=settings.llm_model,
                    api_key=settings.llm_api_key,
                    max_tokens=settings.llm_max_tokens,
                    temperature=settings.llm_temperature
                )
            else:
                # Fallback to generic LM configuration
                lm = dspy.LM(
                    model=settings.llm_model,
                    api_key=settings.llm_api_key,
                    max_tokens=settings.llm_max_tokens,
                    temperature=settings.llm_temperature
                )
            
            dspy.configure(lm=lm)
            self.logger.info(f"DSPy initialized with model: {settings.llm_model}")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize DSPy: {e}")
            raise
    
    def _initialize_components(self) -> None:
        """Initialize all RAG pipeline components."""
        try:
            # Initialize retriever
            retrieval_config = RetrievalConfig(
                top_k=5,
                score_threshold=0.7
            )
            self.retriever = create_retriever(retrieval_config)
            
            # Initialize reasoning orchestrator
            self.reasoning_orchestrator = create_reasoning_orchestrator()
            
            # Initialize answer generation pipeline
            self.answer_pipeline = create_answer_generation_pipeline()
            
            self.logger.info("RAG pipeline components initialized successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize RAG components: {e}")
            raise
    
    async def process_query(
        self,
        question: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        output_format: str = "paragraph",
        calibrate_confidence: bool = True,
        query_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Process a query through the complete RAG pipeline.
        
        Args:
            question: The question to answer
            top_k: Number of documents to retrieve
            filters: Metadata filters for retrieval
            output_format: Output format for the answer
            calibrate_confidence: Whether to calibrate confidence scores
            query_id: Optional query ID for tracking
            
        Returns:
            Complete query result with answer, citations, and metrics
        """
        query_id = query_id or str(uuid.uuid4())
        start_time = time.time()
        
        try:
            self.logger.info(f"Processing query {query_id}: {question}")
            
            # Update retriever configuration
            retrieval_config = RetrievalConfig(
                top_k=top_k,
                score_threshold=0.7,
                metadata_filters=filters
            )
            
            # Step 1: Retrieve relevant documents
            retrieval_start = time.time()
            retrieved_docs = self.retriever.retrieve_with_metadata(question)
            retrieval_time = time.time() - retrieval_start
            
            if not retrieved_docs:
                self.logger.warning(f"No documents retrieved for query {query_id}")
                return self._create_empty_response(question, query_id)
            
            self.logger.info(f"Retrieved {len(retrieved_docs)} documents for query {query_id}")
            
            # Extract document contents for processing
            context_docs = [doc["content"] for doc in retrieved_docs]
            
            # Step 2: Perform reasoning based on question complexity
            reasoning_start = time.time()
            reasoning_result = self.reasoning_orchestrator.orchestrate_reasoning(
                question=question,
                context=context_docs,
                evidence_sources=retrieved_docs
            )
            reasoning_time = time.time() - reasoning_start
            
            # Step 3: Generate final answer with citations
            generation_start = time.time()
            answer_result = self.answer_pipeline.generate_complete_answer(
                question=question,
                context=context_docs,
                evidence_sources=retrieved_docs,
                output_format=output_format,
                calibrate_confidence=calibrate_confidence
            )
            generation_time = time.time() - generation_start
            
            # Combine results
            final_result = self._combine_results(
                question=question,
                reasoning_result=reasoning_result,
                answer_result=answer_result,
                retrieved_docs=retrieved_docs,
                query_id=query_id,
                retrieval_time=retrieval_time,
                reasoning_time=reasoning_time,
                generation_time=generation_time
            )
            
            # Store query in history
            self._store_query_history(query_id, question, final_result)
            
            total_time = time.time() - start_time
            self.logger.info(f"Query {query_id} completed in {total_time:.3f}s")
            
            return final_result
            
        except Exception as e:
            self.logger.error(f"Error processing query {query_id}: {e}")
            return self._create_error_response(question, query_id, str(e))
    
    def _combine_results(
        self,
        question: str,
        reasoning_result: Dict[str, Any],
        answer_result: Dict[str, Any],
        retrieved_docs: List[Dict[str, Any]],
        query_id: str,
        retrieval_time: float,
        reasoning_time: float,
        generation_time: float
    ) -> Dict[str, Any]:
        """Combine results from different pipeline stages.
        
        Args:
            question: Original question
            reasoning_result: Results from reasoning stage
            answer_result: Results from answer generation stage
            retrieved_docs: Retrieved documents with metadata
            query_id: Query ID
            retrieval_time: Time taken for retrieval
            reasoning_time: Time taken for reasoning
            generation_time: Time taken for answer generation
            
        Returns:
            Combined result dictionary
        """
        total_time = retrieval_time + reasoning_time + generation_time
        
        # Estimate token count (this would be more accurate with actual LLM usage tracking)
        estimated_tokens = len(question) // 4 + sum(len(doc["content"]) // 4 for doc in retrieved_docs)
        
        # Calculate cost (simplified estimation)
        cost = estimated_tokens * 0.00002  # $0.02 per 1K tokens
        
        return {
            "answer": answer_result.get("answer", ""),
            "formatted_answer": answer_result.get("formatted_answer", ""),
            "confidence": answer_result.get("confidence", 0.0),
            "calibrated_confidence": answer_result.get("calibrated_confidence", 0.0),
            "citations": answer_result.get("citations", []),
            "quality_metrics": answer_result.get("quality_metrics", {}),
            "performance_metrics": {
                "retrieval_time": retrieval_time,
                "reasoning_time": reasoning_time,
                "generation_time": generation_time,
                "total_time": total_time,
                "token_count": estimated_tokens,
                "cost": cost
            },
            "reasoning_chain": reasoning_result.get("reasoning_chain", []),
            "question_complexity": reasoning_result.get("question_complexity", "unknown"),
            "context_used_count": len(retrieved_docs),
            "query_id": query_id,
            "original_question": question
        }
    
    def _create_empty_response(self, question: str, query_id: str) -> Dict[str, Any]:
        """Create an empty response when no documents are retrieved.
        
        Args:
            question: Original question
            query_id: Query ID
            
        Returns:
            Empty response dictionary
        """
        return {
            "answer": "I couldn't find any relevant information to answer your question based on the available documents.",
            "formatted_answer": "I couldn't find any relevant information to answer your question based on the available documents.",
            "confidence": 0.0,
            "calibrated_confidence": 0.0,
            "citations": [],
            "quality_metrics": {
                "overall_quality": 0.0,
                "faithfulness": 1.0,  # No context, so no unfaithfulness
                "completeness": 0.0
            },
            "performance_metrics": {
                "retrieval_time": 0.0,
                "reasoning_time": 0.0,
                "generation_time": 0.0,
                "total_time": 0.0,
                "token_count": 0,
                "cost": 0.0
            },
            "reasoning_chain": [],
            "question_complexity": "unknown",
            "context_used_count": 0,
            "query_id": query_id,
            "original_question": question
        }
    
    def _create_error_response(self, question: str, query_id: str, error: str) -> Dict[str, Any]:
        """Create an error response when processing fails.
        
        Args:
            question: Original question
            query_id: Query ID
            error: Error message
            
        Returns:
            Error response dictionary
        """
        return {
            "answer": f"I encountered an error while processing your question: {error}",
            "formatted_answer": f"I encountered an error while processing your question: {error}",
            "confidence": 0.0,
            "calibrated_confidence": 0.0,
            "citations": [],
            "quality_metrics": {
                "overall_quality": 0.0,
                "faithfulness": 0.0,
                "completeness": 0.0
            },
            "performance_metrics": {
                "retrieval_time": 0.0,
                "reasoning_time": 0.0,
                "generation_time": 0.0,
                "total_time": 0.0,
                "token_count": 0,
                "cost": 0.0
            },
            "reasoning_chain": [],
            "question_complexity": "unknown",
            "context_used_count": 0,
            "query_id": query_id,
            "original_question": question,
            "error": error
        }
    
    def _store_query_history(self, query_id: str, question: str, result: Dict[str, Any]) -> None:
        """Store query in history for feedback and analysis.
        
        Args:
            query_id: Query ID
            question: Original question
            result: Query result
        """
        self.query_history[query_id] = {
            "question": question,
            "result": result,
            "timestamp": time.time(),
            "feedback": None
        }
    
    async def record_feedback(
        self,
        query_id: str,
        rating: int,
        comment: Optional[str] = None,
        correct_answer: Optional[str] = None
    ) -> str:
        """Record feedback for a previous query.
        
        Args:
            query_id: Query ID to provide feedback for
            rating: Rating from 1 (poor) to 5 (excellent)
            comment: Optional comment or correction
            correct_answer: Correct answer if the generated answer was wrong
            
        Returns:
            Feedback ID
        """
        feedback_id = str(uuid.uuid4())
        
        if query_id not in self.query_history:
            self.logger.warning(f"Attempted to provide feedback for unknown query: {query_id}")
            # Still record the feedback for analysis
            self.feedback_store[feedback_id] = {
                "query_id": query_id,
                "rating": rating,
                "comment": comment,
                "correct_answer": correct_answer,
                "timestamp": time.time(),
                "query_not_found": True
            }
        else:
            # Store feedback with the query
            self.query_history[query_id]["feedback"] = {
                "feedback_id": feedback_id,
                "rating": rating,
                "comment": comment,
                "correct_answer": correct_answer,
                "timestamp": time.time()
            }
            
            # Also store in separate feedback store for easy access
            self.feedback_store[feedback_id] = {
                "query_id": query_id,
                "rating": rating,
                "comment": comment,
                "correct_answer": correct_answer,
                "timestamp": time.time(),
                "original_question": self.query_history[query_id]["question"],
                "generated_answer": self.query_history[query_id]["result"]["answer"]
            }
        
        self.logger.info(f"Recorded feedback {feedback_id} for query {query_id} with rating {rating}")
        
        # Log metrics for feedback
        metrics_logger.log_query_metrics(
            query_id=query_id,
            question=self.query_history.get(query_id, {}).get("question", "unknown"),
            answer=self.query_history.get(query_id, {}).get("result", {}).get("answer", "unknown"),
            confidence=self.query_history.get(query_id, {}).get("result", {}).get("confidence", 0.0),
            retrieval_time=0.0,  # These would be actual values from the query
            reasoning_time=0.0,
            generation_time=0.0,
            total_time=0.0,
            token_count=0,
            cost=0.0,
            citations_count=len(self.query_history.get(query_id, {}).get("result", {}).get("citations", [])),
            retrieval_precision=None,
            retrieval_recall=None
        )
        
        return feedback_id
    
    async def get_query_history(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Get recent query history.
        
        Args:
            limit: Maximum number of queries to return
            
        Returns:
            List of recent queries
        """
        recent_queries = sorted(
            self.query_history.items(),
            key=lambda x: x[1]["timestamp"],
            reverse=True
        )[:limit]
        
        return [
            {
                "query_id": query_id,
                "question": data["question"],
                "timestamp": data["timestamp"],
                "confidence": data["result"].get("confidence", 0.0),
                "has_feedback": data["feedback"] is not None
            }
            for query_id, data in recent_queries
        ]
    
    async def get_feedback_data(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Get recent feedback data for optimization.
        
        Args:
            limit: Maximum number of feedback entries to return
            
        Returns:
            List of recent feedback entries
        """
        recent_feedback = sorted(
            self.feedback_store.items(),
            key=lambda x: x[1]["timestamp"],
            reverse=True
        )[:limit]
        
        return [
            {
                "feedback_id": feedback_id,
                "query_id": data["query_id"],
                "rating": data["rating"],
                "comment": data.get("comment"),
                "correct_answer": data.get("correct_answer"),
                "timestamp": data["timestamp"],
                "query_not_found": data.get("query_not_found", False)
            }
            for feedback_id, data in recent_feedback
        ]
    
    async def health_check(self) -> Dict[str, Any]:
        """Perform health check of the RAG service.
        
        Returns:
            Health status information
        """
        try:
            # Test retriever
            test_retrieval = self.retriever.retrieve_with_metadata("test")
            retrieval_healthy = isinstance(test_retrieval, list)
            
            # Test components
            components_healthy = all([
                hasattr(self, 'retriever'),
                hasattr(self, 'reasoning_orchestrator'),
                hasattr(self, 'answer_pipeline')
            ])
            
            status = "healthy" if retrieval_healthy and components_healthy else "unhealthy"
            
            return {
                "status": status,
                "components": {
                    "retriever": "healthy" if retrieval_healthy else "unhealthy",
                    "reasoning_orchestrator": "healthy" if hasattr(self, 'reasoning_orchestrator') else "unhealthy",
                    "answer_pipeline": "healthy" if hasattr(self, 'answer_pipeline') else "unhealthy"
                },
                "query_history_count": len(self.query_history),
                "feedback_count": len(self.feedback_store)
            }
            
        except Exception as e:
            self.logger.error(f"Health check failed: {e}")
            return {
                "status": "unhealthy",
                "error": str(e),
                "components": {
                    "retriever": "unhealthy",
                    "reasoning_orchestrator": "unhealthy",
                    "answer_pipeline": "unhealthy"
                }
            }


# Factory function
def create_rag_service() -> RAGService:
    """Create a RAG service instance.
    
    Returns:
        RAGService instance
    """
    return RAGService()
