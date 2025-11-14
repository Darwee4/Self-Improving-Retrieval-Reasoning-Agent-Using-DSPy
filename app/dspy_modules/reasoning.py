"""
Reasoning chain module for the self-improving RAG system.
Implements multi-hop reasoning and complex question decomposition.
"""

from typing import List, Dict, Any, Optional
import dspy
from dspy import ChainOfThought, ReAct, Module, Signature, InputField, OutputField

from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)


class QuestionDecompositionSignature(Signature):
    """Signature for breaking down complex questions into sub-questions."""
    
    question = InputField(desc="The original complex question")
    sub_questions = OutputField(desc="List of sub-questions to answer the main question", format=list)


class ReasoningStepSignature(Signature):
    """Signature for individual reasoning steps."""
    
    context = InputField(desc="Current context and information")
    question = InputField(desc="The question to reason about")
    reasoning = OutputField(desc="Step-by-step reasoning process")
    answer = OutputField(desc="Answer based on reasoning")
    confidence = OutputField(desc="Confidence in the answer (0-1)")


class MultiHopReasoningSignature(Signature):
    """Signature for multi-hop reasoning."""
    
    question = InputField(desc="The complex multi-hop question")
    context = InputField(desc="Retrieved relevant documents")
    reasoning_chain = OutputField(desc="Chain of reasoning steps with intermediate answers")
    final_answer = OutputField(desc="Final synthesized answer")
    confidence = OutputField(desc="Overall confidence in the final answer (0-1)")


class QuestionDecomposer(Module):
    """Decomposes complex questions into simpler sub-questions."""
    
    def __init__(self):
        """Initialize the question decomposer."""
        super().__init__()
        self.decompose = ChainOfThought(QuestionDecompositionSignature)
    
    def forward(self, question: str) -> List[str]:
        """Decompose a complex question into sub-questions.
        
        Args:
            question: The complex question to decompose
            
        Returns:
            List of sub-questions
        """
        try:
            result = self.decompose(question=question)
            sub_questions = result.sub_questions
            
            # Ensure we return a list of strings
            if isinstance(sub_questions, str):
                # Parse string representation of list
                if sub_questions.startswith('[') and sub_questions.endswith(']'):
                    import ast
                    sub_questions = ast.literal_eval(sub_questions)
                else:
                    sub_questions = [sub_questions]
            
            logger.info(f"Decomposed question into {len(sub_questions)} sub-questions")
            return sub_questions
            
        except Exception as e:
            logger.error(f"Question decomposition error: {e}")
            # Fallback: return the original question as a single sub-question
            return [question]


class ReasoningChain(Module):
    """Chain of reasoning for complex question answering."""
    
    def __init__(self, max_steps: int = 5):
        """Initialize the reasoning chain.
        
        Args:
            max_steps: Maximum number of reasoning steps
        """
        super().__init__()
        self.max_steps = max_steps
        self.reasoning_step = ChainOfThought(ReasoningStepSignature)
        self.decomposer = QuestionDecomposer()
    
    def forward(self, question: str, context: List[str]) -> Dict[str, Any]:
        """Perform multi-step reasoning to answer a complex question.
        
        Args:
            question: The question to answer
            context: Retrieved relevant documents
            
        Returns:
            Dictionary with reasoning chain and final answer
        """
        try:
            # Decompose complex questions
            sub_questions = self.decomposer(question)
            
            reasoning_steps = []
            intermediate_answers = []
            overall_confidence = 1.0
            
            # Process each sub-question
            for i, sub_question in enumerate(sub_questions):
                if i >= self.max_steps:
                    logger.warning(f"Reached maximum reasoning steps ({self.max_steps})")
                    break
                
                # Combine context and previous answers
                current_context = "\n".join(context + intermediate_answers)
                
                # Perform reasoning step
                step_result = self.reasoning_step(
                    context=current_context,
                    question=sub_question
                )
                
                reasoning_steps.append({
                    "step": i + 1,
                    "question": sub_question,
                    "reasoning": step_result.reasoning,
                    "answer": step_result.answer,
                    "confidence": float(step_result.confidence) if step_result.confidence else 0.7
                })
                
                intermediate_answers.append(f"Step {i+1}: {step_result.answer}")
                overall_confidence *= float(step_result.confidence) if step_result.confidence else 0.7
            
            # Synthesize final answer
            final_answer = self._synthesize_answer(question, reasoning_steps, context)
            
            result = {
                "reasoning_chain": reasoning_steps,
                "final_answer": final_answer,
                "confidence": overall_confidence / len(reasoning_steps) if reasoning_steps else 0.0,
                "sub_questions_count": len(sub_questions)
            }
            
            logger.info(f"Completed reasoning chain with {len(reasoning_steps)} steps")
            return result
            
        except Exception as e:
            logger.error(f"Reasoning chain error: {e}")
            # Fallback: return simple answer
            return {
                "reasoning_chain": [],
                "final_answer": "I encountered an error while reasoning about this question.",
                "confidence": 0.0,
                "sub_questions_count": 0
            }
    
    def _synthesize_answer(self, original_question: str, reasoning_steps: List[Dict], context: List[str]) -> str:
        """Synthesize final answer from reasoning steps.
        
        Args:
            original_question: The original question
            reasoning_steps: List of reasoning steps
            context: Retrieved documents
            
        Returns:
            Synthesized final answer
        """
        if not reasoning_steps:
            return "I couldn't break down this question into manageable steps."
        
        # For single-step reasoning, just return the answer
        if len(reasoning_steps) == 1:
            return reasoning_steps[0]["answer"]
        
        # For multi-step reasoning, synthesize a coherent answer
        synthesis_context = f"""
        Original Question: {original_question}
        
        Reasoning Steps:
        {'; '.join([f"Step {step['step']}: {step['answer']}" for step in reasoning_steps])}
        
        Retrieved Context:
        {'; '.join(context[:3])}  # Use top 3 context documents
        """
        
        # Use a simple synthesis approach
        answers = [step["answer"] for step in reasoning_steps]
        synthesized_answer = " ".join(answers)
        
        # If the synthesized answer is too long, summarize it
        if len(synthesized_answer) > 500:
            synthesized_answer = synthesized_answer[:497] + "..."
        
        return synthesized_answer


class MultiHopReasoning(Module):
    """Multi-hop reasoning module using ReAct pattern."""
    
    def __init__(self, max_hops: int = 3):
        """Initialize multi-hop reasoning.
        
        Args:
            max_hops: Maximum number of reasoning hops
        """
        super().__init__()
        self.max_hops = max_hops
        self.react = ReAct(MultiHopReasoningSignature, max_iters=max_hops)
    
    def forward(self, question: str, context: List[str]) -> Dict[str, Any]:
        """Perform multi-hop reasoning using ReAct pattern.
        
        Args:
            question: The question to answer
            context: Retrieved relevant documents
            
        Returns:
            Dictionary with reasoning process and final answer
        """
        try:
            # Prepare context string
            context_str = "\n".join([f"Document {i+1}: {doc}" for i, doc in enumerate(context)])
            
            # Execute ReAct reasoning
            result = self.react(question=question, context=context_str)
            
            return {
                "reasoning_chain": result.reasoning_chain if hasattr(result, 'reasoning_chain') else [],
                "final_answer": result.final_answer,
                "confidence": float(result.confidence) if hasattr(result, 'confidence') else 0.7,
                "method": "react"
            }
            
        except Exception as e:
            logger.error(f"Multi-hop reasoning error: {e}")
            # Fallback to simpler reasoning chain
            reasoning_chain = ReasoningChain(max_steps=3)
            return reasoning_chain(question, context)


class EvidenceAggregator(Module):
    """Aggregates evidence from multiple sources for complex questions."""
    
    def __init__(self):
        """Initialize evidence aggregator."""
        super().__init__()
        self.aggregate_signature = ChainOfThought(
            Signature(
                "evidence_sources, question -> aggregated_evidence, confidence",
                "Aggregate evidence from multiple sources to answer the question"
            )
        )
    
    def forward(self, question: str, evidence_sources: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Aggregate evidence from multiple sources.
        
        Args:
            question: The question to answer
            evidence_sources: List of evidence sources with content and metadata
            
        Returns:
            Dictionary with aggregated evidence and confidence
        """
        try:
            # Format evidence sources for the LLM
            evidence_str = ""
            for i, source in enumerate(evidence_sources):
                evidence_str += f"Source {i+1} (score: {source.get('score', 0.0):.2f}): {source.get('content', '')}\n"
            
            result = self.aggregate_signature(
                evidence_sources=evidence_str,
                question=question
            )
            
            return {
                "aggregated_evidence": result.aggregated_evidence,
                "confidence": float(result.confidence) if hasattr(result, 'confidence') else 0.7,
                "sources_used": len(evidence_sources)
            }
            
        except Exception as e:
            logger.error(f"Evidence aggregation error: {e}")
            return {
                "aggregated_evidence": "Failed to aggregate evidence from multiple sources.",
                "confidence": 0.0,
                "sources_used": 0
            }


class ReasoningOrchestrator:
    """Orchestrates different reasoning strategies based on question complexity."""
    
    def __init__(self):
        """Initialize reasoning orchestrator."""
        self.decomposer = QuestionDecomposer()
        self.reasoning_chain = ReasoningChain()
        self.multi_hop = MultiHopReasoning()
        self.evidence_aggregator = EvidenceAggregator()
        
        # Complexity thresholds
        self.complexity_thresholds = {
            "simple": 3,  # words
            "medium": 8,  # words
            "complex": 15  # words
        }
    
    def analyze_question_complexity(self, question: str) -> str:
        """Analyze question complexity.
        
        Args:
            question: The question to analyze
            
        Returns:
            Complexity level: 'simple', 'medium', or 'complex'
        """
        word_count = len(question.split())
        
        if word_count <= self.complexity_thresholds["simple"]:
            return "simple"
        elif word_count <= self.complexity_thresholds["medium"]:
            return "medium"
        else:
            return "complex"
    
    def orchestrate_reasoning(self, question: str, context: List[str], evidence_sources: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """Orchestrate reasoning based on question complexity.
        
        Args:
            question: The question to answer
            context: Retrieved relevant documents
            evidence_sources: Optional evidence sources with metadata
            
        Returns:
            Dictionary with reasoning results
        """
        complexity = self.analyze_question_complexity(question)
        logger.info(f"Question complexity: {complexity}")
        
        if complexity == "simple":
            # Use simple reasoning chain with minimal steps
            result = self.reasoning_chain(question, context)
            result["complexity"] = complexity
            result["reasoning_strategy"] = "simple_chain"
            
        elif complexity == "medium":
            # Use multi-hop reasoning
            result = self.multi_hop(question, context)
            result["complexity"] = complexity
            result["reasoning_strategy"] = "multi_hop"
            
        else:  # complex
            # Use evidence aggregation if available, otherwise multi-hop
            if evidence_sources and len(evidence_sources) > 1:
                aggregation_result = self.evidence_aggregator(question, evidence_sources)
                result = {
                    "final_answer": aggregation_result["aggregated_evidence"],
                    "confidence": aggregation_result["confidence"],
                    "reasoning_chain": [{"step": 1, "method": "evidence_aggregation"}],
                    "complexity": complexity,
                    "reasoning_strategy": "evidence_aggregation",
                    "sources_used": aggregation_result["sources_used"]
                }
            else:
                result = self.multi_hop(question, context)
                result["complexity"] = complexity
                result["reasoning_strategy"] = "multi_hop_complex"
        
        # Add question analysis
        result["question_complexity"] = complexity
        result["original_question"] = question
        
        return result


# Factory functions
def create_reasoning_chain(max_steps: int = 5) -> ReasoningChain:
    """Create a reasoning chain instance.
    
    Args:
        max_steps: Maximum number of reasoning steps
        
    Returns:
        ReasoningChain instance
    """
    return ReasoningChain(max_steps=max_steps)


def create_multi_hop_reasoning(max_hops: int = 3) -> MultiHopReasoning:
    """Create a multi-hop reasoning instance.
    
    Args:
        max_hops: Maximum number of reasoning hops
        
    Returns:
        MultiHopReasoning instance
    """
    return MultiHopReasoning(max_hops=max_hops)


def create_reasoning_orchestrator() -> ReasoningOrchestrator:
    """Create a reasoning orchestrator instance.
    
    Returns:
        ReasoningOrchestrator instance
    """
    return ReasoningOrchestrator()
