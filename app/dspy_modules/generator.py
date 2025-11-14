"""
Answer generation module for the self-improving RAG system.
Implements the RAG signature and answer generation with citations and confidence scoring.
"""

from typing import List, Dict, Any, Optional
import dspy
from dspy import Signature, InputField, OutputField, Module, ChainOfThought

from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)


class RAGSignature(Signature):
    """RAG signature for answering questions using retrieved context."""
    
    question = InputField(desc="User's question")
    context = InputField(desc="Retrieved relevant documents")
    answer = OutputField(desc="Comprehensive answer based on context")
    confidence = OutputField(desc="Confidence score 0-1")
    citations = OutputField(desc="Source document references")


class AnswerQualitySignature(Signature):
    """Signature for evaluating answer quality."""
    
    question = InputField(desc="Original question")
    context = InputField(desc="Retrieved context")
    answer = InputField(desc="Generated answer")
    quality_score = OutputField(desc="Overall quality score 0-1")
    faithfulness_score = OutputField(desc="Faithfulness to context 0-1")
    completeness_score = OutputField(desc="Completeness of answer 0-1")


class CitationExtractionSignature(Signature):
    """Signature for extracting citations from answer."""
    
    answer = InputField(desc="Generated answer")
    context_documents = InputField(desc="Retrieved context documents")
    citations = OutputField(desc="Extracted citations with source references")


class AnswerGenerator(Module):
    """Answer generator module that synthesizes answers from context with citations."""
    
    def __init__(self):
        """Initialize the answer generator."""
        super().__init__()
        self.generate_answer = ChainOfThought(RAGSignature)
        self.evaluate_quality = ChainOfThought(AnswerQualitySignature)
        self.extract_citations = ChainOfThought(CitationExtractionSignature)
    
    def forward(
        self, 
        question: str, 
        context: List[str],
        evidence_sources: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """Generate answer with citations and confidence scoring.
        
        Args:
            question: The question to answer
            context: Retrieved relevant documents
            evidence_sources: Optional evidence sources with metadata
            
        Returns:
            Dictionary with answer, confidence, citations, and metadata
        """
        try:
            # Prepare context string
            context_str = self._prepare_context(context, evidence_sources)
            
            # Generate answer using RAG signature
            generation_result = self.generate_answer(
                question=question,
                context=context_str
            )
            
            # Extract answer components
            answer = generation_result.answer
            confidence = float(generation_result.confidence) if generation_result.confidence else 0.7
            
            # Extract citations
            citations = self._extract_citations(answer, context, evidence_sources)
            
            # Evaluate answer quality
            quality_result = self.evaluate_quality(
                question=question,
                context=context_str,
                answer=answer
            )
            
            # Prepare final result
            result = {
                "answer": answer,
                "confidence": confidence,
                "citations": citations,
                "quality_metrics": {
                    "overall_quality": float(quality_result.quality_score) if quality_result.quality_score else 0.7,
                    "faithfulness": float(quality_result.faithfulness_score) if quality_result.faithfulness_score else 0.7,
                    "completeness": float(quality_result.completeness_score) if quality_result.completeness_score else 0.7,
                },
                "context_used_count": len(context),
                "evidence_sources_used": len(evidence_sources) if evidence_sources else 0
            }
            
            logger.info(f"Generated answer with confidence {confidence:.2f} and {len(citations)} citations")
            return result
            
        except Exception as e:
            logger.error(f"Answer generation error: {e}")
            return self._generate_fallback_answer(question, context)
    
    def _prepare_context(
        self, 
        context: List[str], 
        evidence_sources: Optional[List[Dict[str, Any]]] = None
    ) -> str:
        """Prepare context string for the LLM.
        
        Args:
            context: Retrieved document contents
            evidence_sources: Evidence sources with metadata
            
        Returns:
            Formatted context string
        """
        context_parts = []
        
        # Add main context documents
        for i, doc in enumerate(context[:10]):  # Limit to top 10 documents
            context_parts.append(f"Document {i+1}: {doc}")
        
        # Add evidence sources if available
        if evidence_sources:
            for i, source in enumerate(evidence_sources[:5]):  # Limit to top 5 evidence sources
                score = source.get('score', 0.0)
                content = source.get('content', '')
                context_parts.append(f"Evidence Source {i+1} (score: {score:.2f}): {content}")
        
        return "\n\n".join(context_parts)
    
    def _extract_citations(
        self, 
        answer: str, 
        context: List[str],
        evidence_sources: Optional[List[Dict[str, Any]]] = None
    ) -> List[Dict[str, Any]]:
        """Extract citations from answer and map to source documents.
        
        Args:
            answer: Generated answer
            context: Retrieved context documents
            evidence_sources: Evidence sources with metadata
            
        Returns:
            List of citations with source references
        """
        try:
            # Prepare context documents for citation extraction
            context_docs_str = ""
            for i, doc in enumerate(context):
                context_docs_str += f"[{i+1}] {doc}\n\n"
            
            # Extract citations using LLM
            citation_result = self.extract_citations(
                answer=answer,
                context_documents=context_docs_str
            )
            
            citations_text = citation_result.citations
            
            # Parse citations and map to sources
            citations = self._parse_citations(citations_text, context, evidence_sources)
            
            return citations
            
        except Exception as e:
            logger.error(f"Citation extraction error: {e}")
            return self._generate_fallback_citations(context, evidence_sources)
    
    def _parse_citations(
        self, 
        citations_text: str, 
        context: List[str],
        evidence_sources: Optional[List[Dict[str, Any]]] = None
    ) -> List[Dict[str, Any]]:
        """Parse citations text and map to source documents.
        
        Args:
            citations_text: Raw citations text from LLM
            context: Retrieved context documents
            evidence_sources: Evidence sources with metadata
            
        Returns:
            List of structured citations
        """
        citations = []
        
        # Simple parsing: look for document references like [1], [2], etc.
        import re
        doc_refs = re.findall(r'\[(\d+)\]', citations_text)
        
        for ref in doc_refs:
            try:
                doc_index = int(ref) - 1  # Convert to 0-based index
                if 0 <= doc_index < len(context):
                    citation = {
                        "document_id": doc_index,
                        "reference": f"[{ref}]",
                        "content_snippet": context[doc_index][:200] + "..." if len(context[doc_index]) > 200 else context[doc_index],
                        "confidence": 0.8
                    }
                    
                    # Add metadata from evidence sources if available
                    if evidence_sources and doc_index < len(evidence_sources):
                        source = evidence_sources[doc_index]
                        citation.update({
                            "source_score": source.get('score', 0.0),
                            "source_metadata": source.get('metadata', {}),
                            "retriever": source.get('retriever', 'unknown')
                        })
                    
                    citations.append(citation)
            except ValueError:
                continue
        
        # If no citations found, create fallback citations
        if not citations:
            citations = self._generate_fallback_citations(context, evidence_sources)
        
        return citations
    
    def _generate_fallback_citations(
        self, 
        context: List[str],
        evidence_sources: Optional[List[Dict[str, Any]]] = None
    ) -> List[Dict[str, Any]]:
        """Generate fallback citations when extraction fails.
        
        Args:
            context: Retrieved context documents
            evidence_sources: Evidence sources with metadata
            
        Returns:
            List of fallback citations
        """
        citations = []
        
        for i, doc in enumerate(context[:3]):  # Use top 3 documents as fallback
            citation = {
                "document_id": i,
                "reference": f"[{i+1}]",
                "content_snippet": doc[:200] + "..." if len(doc) > 200 else doc,
                "confidence": 0.5,
                "is_fallback": True
            }
            
            # Add metadata from evidence sources if available
            if evidence_sources and i < len(evidence_sources):
                source = evidence_sources[i]
                citation.update({
                    "source_score": source.get('score', 0.0),
                    "source_metadata": source.get('metadata', {}),
                    "retriever": source.get('retriever', 'unknown')
                })
            
            citations.append(citation)
        
        return citations
    
    def _generate_fallback_answer(self, question: str, context: List[str]) -> Dict[str, Any]:
        """Generate fallback answer when main generation fails.
        
        Args:
            question: The question to answer
            context: Retrieved context documents
            
        Returns:
            Fallback answer dictionary
        """
        # Simple fallback: use the first context document
        if context:
            answer = f"Based on the available information: {context[0][:500]}..."
        else:
            answer = "I don't have enough information to answer this question based on the available documents."
        
        return {
            "answer": answer,
            "confidence": 0.3,
            "citations": self._generate_fallback_citations(context),
            "quality_metrics": {
                "overall_quality": 0.3,
                "faithfulness": 0.5,
                "completeness": 0.3,
            },
            "context_used_count": len(context),
            "is_fallback": True
        }


class AnswerFormatter:
    """Formats answers for different output types (paragraphs, bullet points, etc.)."""
    
    def __init__(self):
        """Initialize answer formatter."""
        self.format_signature = ChainOfThought(
            Signature(
                "answer, format_type -> formatted_answer",
                "Format the answer according to the specified format type"
            )
        )
    
    def format_answer(self, answer: str, format_type: str = "paragraph") -> str:
        """Format answer according to specified format type.
        
        Args:
            answer: The answer to format
            format_type: Format type ('paragraph', 'bullet_points', 'numbered_list', 'summary')
            
        Returns:
            Formatted answer
        """
        try:
            if format_type == "paragraph":
                return self._format_paragraph(answer)
            elif format_type == "bullet_points":
                return self._format_bullet_points(answer)
            elif format_type == "numbered_list":
                return self._format_numbered_list(answer)
            elif format_type == "summary":
                return self._format_summary(answer)
            else:
                return answer
                
        except Exception as e:
            logger.error(f"Answer formatting error: {e}")
            return answer
    
    def _format_paragraph(self, answer: str) -> str:
        """Format answer as a paragraph.
        
        Args:
            answer: The answer to format
            
        Returns:
            Paragraph-formatted answer
        """
        # Simple paragraph formatting
        sentences = answer.split('. ')
        if len(sentences) > 1:
            return '. '.join(sentences) + ('.' if not answer.endswith('.') else '')
        return answer
    
    def _format_bullet_points(self, answer: str) -> str:
        """Format answer as bullet points.
        
        Args:
            answer: The answer to format
            
        Returns:
            Bullet-point formatted answer
        """
        try:
            result = self.format_signature(
                answer=answer,
                format_type="bullet_points"
            )
            return result.formatted_answer
        except Exception:
            # Fallback: simple bullet point conversion
            sentences = answer.split('. ')
            bullet_points = [f"• {sentence.strip()}" for sentence in sentences if sentence.strip()]
            return '\n'.join(bullet_points)
    
    def _format_numbered_list(self, answer: str) -> str:
        """Format answer as a numbered list.
        
        Args:
            answer: The answer to format
            
        Returns:
            Numbered-list formatted answer
        """
        try:
            result = self.format_signature(
                answer=answer,
                format_type="numbered_list"
            )
            return result.formatted_answer
        except Exception:
            # Fallback: simple numbered list conversion
            sentences = answer.split('. ')
            numbered_points = [f"{i+1}. {sentence.strip()}" for i, sentence in enumerate(sentences) if sentence.strip()]
            return '\n'.join(numbered_points)
    
    def _format_summary(self, answer: str) -> str:
        """Format answer as a summary.
        
        Args:
            answer: The answer to format
            
        Returns:
            Summary-formatted answer
        """
        try:
            result = self.format_signature(
                answer=answer,
                format_type="summary"
            )
            return result.formatted_answer
        except Exception:
            # Fallback: truncate to first few sentences
            sentences = answer.split('. ')
            if len(sentences) > 3:
                return '. '.join(sentences[:3]) + '.'
            return answer


class ConfidenceCalibrator:
    """Calibrates confidence scores based on answer quality and context relevance."""
    
    def __init__(self):
        """Initialize confidence calibrator."""
        self.calibration_factors = {
            "context_relevance": 0.3,
            "answer_length": 0.2,
            "citation_count": 0.2,
            "quality_score": 0.3
        }
    
    def calibrate_confidence(
        self, 
        base_confidence: float,
        context_relevance: float,
        answer_length: int,
        citation_count: int,
        quality_score: float
    ) -> float:
        """Calibrate confidence score based on multiple factors.
        
        Args:
            base_confidence: Base confidence from LLM
            context_relevance: Relevance of context to question (0-1)
            answer_length: Length of answer in characters
            citation_count: Number of citations
            quality_score: Overall quality score (0-1)
            
        Returns:
            Calibrated confidence score (0-1)
        """
        # Normalize factors
        normalized_length = min(answer_length / 500, 1.0)  # Optimal length around 500 chars
        normalized_citations = min(citation_count / 5, 1.0)  # Optimal citations around 5
        
        # Calculate weighted confidence
        calibrated_confidence = (
            base_confidence * self.calibration_factors["quality_score"] +
            context_relevance * self.calibration_factors["context_relevance"] +
            normalized_length * self.calibration_factors["answer_length"] +
            normalized_citations * self.calibration_factors["citation_count"]
        )
        
        # Apply non-linear scaling (sigmoid-like)
        calibrated_confidence = self._apply_confidence_scaling(calibrated_confidence)
        
        return min(max(calibrated_confidence, 0.0), 1.0)
    
    def _apply_confidence_scaling(self, confidence: float) -> float:
        """Apply non-linear scaling to confidence score.
        
        Args:
            confidence: Raw confidence score
            
        Returns:
            Scaled confidence score
        """
        # Sigmoid-like scaling to make extreme values less extreme
        import math
        return 1.0 / (1.0 + math.exp(-10 * (confidence - 0.5)))


class AnswerGenerationPipeline:
    """Complete answer generation pipeline with formatting and confidence calibration."""
    
    def __init__(self):
        """Initialize answer generation pipeline."""
        self.generator = AnswerGenerator()
        self.formatter = AnswerFormatter()
        self.calibrator = ConfidenceCalibrator()
    
    def generate_complete_answer(
        self,
        question: str,
        context: List[str],
        evidence_sources: Optional[List[Dict[str, Any]]] = None,
        output_format: str = "paragraph",
        calibrate_confidence: bool = True
    ) -> Dict[str, Any]:
        """Generate complete answer with formatting and confidence calibration.
        
        Args:
            question: The question to answer
            context: Retrieved context documents
            evidence_sources: Evidence sources with metadata
            output_format: Output format type
            calibrate_confidence: Whether to calibrate confidence scores
            
        Returns:
            Complete answer with all metadata
        """
        # Generate base answer
        base_result = self.generator(question, context, evidence_sources)
        
        # Format answer
        formatted_answer = self.formatter.format_answer(base_result["answer"], output_format)
        base_result["formatted_answer"] = formatted_answer
        base_result["output_format"] = output_format
        
        # Calibrate confidence if requested
        if calibrate_confidence:
            calibrated_confidence = self.calibrator.calibrate_confidence(
                base_confidence=base_result["confidence"],
                context_relevance=self._calculate_context_relevance(question, context),
                answer_length=len(formatted_answer),
                citation_count=len(base_result["citations"]),
                quality_score=base_result["quality_metrics"]["overall_quality"]
            )
            base_result["calibrated_confidence"] = calibrated_confidence
            base_result["confidence_calibration_applied"] = True
        else:
            base_result["calibrated_confidence"] = base_result["confidence"]
            base_result["confidence_calibration_applied"] = False
        
        return base_result
    
    def _calculate_context_relevance(self, question: str, context: List[str]) -> float:
        """Calculate relevance of context to question.
        
        Args:
            question: The question
            context: Retrieved context documents
            
        Returns:
            Relevance score (0-1)
        """
        if not context:
            return 0.0
        
        # Simple keyword-based relevance calculation
        question_words = set(question.lower().split())
        total_relevance = 0.0
        
        for doc in context[:5]:  # Use top 5 documents
            doc_words = set(doc.lower().split())
            common_words = question_words.intersection(doc_words)
            relevance = len(common_words) / len(question_words) if question_words else 0.0
            total_relevance += relevance
        
        return min(total_relevance / len(context[:5]), 1.0)


# Factory functions
def create_answer_generator() -> AnswerGenerator:
    """Create an answer generator instance.
    
    Returns:
        AnswerGenerator instance
    """
    return AnswerGenerator()


def create_answer_formatter() -> AnswerFormatter:
    """Create an answer formatter instance.
    
    Returns:
        AnswerFormatter instance
    """
    return AnswerFormatter()


def create_confidence_calibrator() -> ConfidenceCalibrator:
    """Create a confidence calibrator instance.
    
    Returns:
        ConfidenceCalibrator instance
    """
    return ConfidenceCalibrator()


def create_answer_generation_pipeline() -> AnswerGenerationPipeline:
    """Create a complete answer generation pipeline.
    
    Returns:
        AnswerGenerationPipeline instance
    """
    return AnswerGenerationPipeline()
