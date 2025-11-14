"""
Multi-backend retriever module for the self-improving RAG system.
Supports ChromaDB, Elasticsearch, and ColBERT retrieval backends.
"""

import time
from typing import List, Dict, Any, Optional, Union
from dataclasses import dataclass
from abc import ABC, abstractmethod

import dspy
from dspy.retrieve import Retrieve
import chromadb
from elasticsearch import Elasticsearch
import httpx

from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class RetrievalConfig:
    """Configuration for retrieval parameters."""
    
    top_k: int = 5
    score_threshold: float = 0.7
    metadata_filters: Optional[Dict[str, Any]] = None
    use_hybrid_search: bool = False
    rerank_results: bool = False


class BaseRetriever(ABC):
    """Abstract base class for all retrievers."""
    
    @abstractmethod
    def retrieve(self, query: str, config: RetrievalConfig) -> List[Dict[str, Any]]:
        """Retrieve documents based on query.
        
        Args:
            query: The search query
            config: Retrieval configuration
            
        Returns:
            List of documents with metadata and scores
        """
        pass
    
    @abstractmethod
    def get_name(self) -> str:
        """Get the name of the retriever.
        
        Returns:
            str: Retriever name
        """
        pass


class ChromaDBRetriever(BaseRetriever):
    """ChromaDB-based retriever."""
    
    def __init__(self):
        """Initialize ChromaDB client."""
        try:
            self.client = chromadb.HttpClient(
                host=settings.vector_db_host,
                port=settings.vector_db_port
            )
            self.collection = self.client.get_or_create_collection("documents")
            logger.info("ChromaDB retriever initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize ChromaDB: {e}")
            raise
    
    def retrieve(self, query: str, config: RetrievalConfig) -> List[Dict[str, Any]]:
        """Retrieve documents from ChromaDB.
        
        Args:
            query: The search query
            config: Retrieval configuration
            
        Returns:
            List of documents with metadata and scores
        """
        try:
            start_time = time.time()
            
            # Build query parameters
            query_params = {
                "query_texts": [query],
                "n_results": config.top_k,
            }
            
            # Add metadata filters if provided
            if config.metadata_filters:
                query_params["where"] = config.metadata_filters
            
            # Execute query
            results = self.collection.query(**query_params)
            
            # Process results
            documents = []
            if results["documents"] and results["documents"][0]:
                for i, (doc, metadata, distance) in enumerate(zip(
                    results["documents"][0],
                    results["metadatas"][0] if results["metadatas"] else [{}] * len(results["documents"][0]),
                    results["distances"][0] if results["distances"] else [1.0] * len(results["documents"][0])
                )):
                    # Convert distance to similarity score (assuming cosine distance)
                    score = 1.0 - distance if distance <= 2.0 else 0.0
                    
                    if score >= config.score_threshold:
                        documents.append({
                            "content": doc,
                            "metadata": metadata or {},
                            "score": score,
                            "id": results["ids"][0][i] if results["ids"] else f"doc_{i}",
                            "retriever": self.get_name()
                        })
            
            retrieval_time = time.time() - start_time
            logger.info(
                f"ChromaDB retrieval completed: {len(documents)} documents in {retrieval_time:.3f}s"
            )
            
            return documents
            
        except Exception as e:
            logger.error(f"ChromaDB retrieval error: {e}")
            return []
    
    def get_name(self) -> str:
        """Get the name of the retriever.
        
        Returns:
            str: Retriever name
        """
        return "chromadb"


class ElasticsearchRetriever(BaseRetriever):
    """Elasticsearch-based retriever with hybrid search support."""
    
    def __init__(self):
        """Initialize Elasticsearch client."""
        try:
            self.client = Elasticsearch(
                [f"{settings.elasticsearch_host}:{settings.elasticsearch_port}"],
                http_auth=(
                    settings.elasticsearch_username,
                    settings.elasticsearch_password
                ) if settings.elasticsearch_username and settings.elasticsearch_password else None
            )
            
            # Check connection
            if not self.client.ping():
                raise ConnectionError("Cannot connect to Elasticsearch")
            
            logger.info("Elasticsearch retriever initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize Elasticsearch: {e}")
            raise
    
    def retrieve(self, query: str, config: RetrievalConfig) -> List[Dict[str, Any]]:
        """Retrieve documents from Elasticsearch.
        
        Args:
            query: The search query
            config: Retrieval configuration
            
        Returns:
            List of documents with metadata and scores
        """
        try:
            start_time = time.time()
            
            # Build search query
            search_body = {
                "size": config.top_k,
                "query": {
                    "bool": {
                        "must": []
                    }
                }
            }
            
            # Add text search
            if config.use_hybrid_search:
                # Hybrid search with BM25 and vector search
                search_body["query"]["bool"]["must"].extend([
                    {
                        "multi_match": {
                            "query": query,
                            "fields": ["content", "title"],
                            "type": "best_fields"
                        }
                    }
                ])
            else:
                # Standard text search
                search_body["query"]["bool"]["must"].append({
                    "match": {
                        "content": query
                    }
                })
            
            # Add metadata filters
            if config.metadata_filters:
                for field, value in config.metadata_filters.items():
                    search_body["query"]["bool"]["filter"] = {
                        "term": {field: value}
                    }
            
            # Execute search
            response = self.client.search(
                index="documents",
                body=search_body
            )
            
            # Process results
            documents = []
            for hit in response["hits"]["hits"]:
                score = hit["_score"] / 100.0  # Normalize score
                
                if score >= config.score_threshold:
                    documents.append({
                        "content": hit["_source"].get("content", ""),
                        "metadata": {
                            "id": hit["_id"],
                            **hit["_source"].get("metadata", {})
                        },
                        "score": score,
                        "id": hit["_id"],
                        "retriever": self.get_name()
                    })
            
            retrieval_time = time.time() - start_time
            logger.info(
                f"Elasticsearch retrieval completed: {len(documents)} documents in {retrieval_time:.3f}s"
            )
            
            return documents
            
        except Exception as e:
            logger.error(f"Elasticsearch retrieval error: {e}")
            return []
    
    def get_name(self) -> str:
        """Get the name of the retriever.
        
        Returns:
            str: Retriever name
        """
        return "elasticsearch"


class ColBERTRetriever(BaseRetriever):
    """ColBERT-based retriever for late interaction retrieval."""
    
    def __init__(self):
        """Initialize ColBERT client."""
        if not settings.colbert_endpoint:
            raise ValueError("COLBERT_ENDPOINT environment variable is required")
        
        self.endpoint = settings.colbert_endpoint
        self.client = httpx.AsyncClient(timeout=30.0)
        logger.info("ColBERT retriever initialized successfully")
    
    async def retrieve(self, query: str, config: RetrievalConfig) -> List[Dict[str, Any]]:
        """Retrieve documents using ColBERT.
        
        Args:
            query: The search query
            config: Retrieval configuration
            
        Returns:
            List of documents with metadata and scores
        """
        try:
            start_time = time.time()
            
            # Prepare request
            request_data = {
                "query": query,
                "top_k": config.top_k,
                "score_threshold": config.score_threshold
            }
            
            # Send request to ColBERT endpoint
            response = await self.client.post(
                f"{self.endpoint}/search",
                json=request_data
            )
            response.raise_for_status()
            
            results = response.json()
            
            # Process results
            documents = []
            for result in results.get("documents", []):
                documents.append({
                    "content": result.get("content", ""),
                    "metadata": result.get("metadata", {}),
                    "score": result.get("score", 0.0),
                    "id": result.get("id", ""),
                    "retriever": self.get_name()
                })
            
            retrieval_time = time.time() - start_time
            logger.info(
                f"ColBERT retrieval completed: {len(documents)} documents in {retrieval_time:.3f}s"
            )
            
            return documents
            
        except Exception as e:
            logger.error(f"ColBERT retrieval error: {e}")
            return []
    
    def get_name(self) -> str:
        """Get the name of the retriever.
        
        Returns:
            str: Retriever name
        """
        return "colbert"


class MultiBackendRetriever(Retrieve):
    """Multi-backend retriever that can use different retrieval backends."""
    
    def __init__(self, config: RetrievalConfig = None):
        """Initialize multi-backend retriever.
        
        Args:
            config: Retrieval configuration
        """
        self.config = config or RetrievalConfig()
        self.retrievers = {}
        
        # Initialize available retrievers based on configuration
        if settings.vector_db == "chromadb":
            self.retrievers["chromadb"] = ChromaDBRetriever()
        elif settings.vector_db == "elasticsearch":
            self.retrievers["elasticsearch"] = ElasticsearchRetriever()
        elif settings.vector_db == "colbert":
            self.retrievers["colbert"] = ColBERTRetriever()
        
        if not self.retrievers:
            raise ValueError("No retrievers configured. Check VECTOR_DB environment variable.")
        
        logger.info(f"MultiBackendRetriever initialized with: {list(self.retrievers.keys())}")
    
    def forward(self, query_or_queries: Union[str, List[str]]) -> List[str]:
        """Retrieve documents for the given query.
        
        Args:
            query_or_queries: Single query or list of queries
            
        Returns:
            List of retrieved document contents
        """
        if isinstance(query_or_queries, list):
            queries = query_or_queries
        else:
            queries = [query_or_queries]
        
        all_documents = []
        
        for query in queries:
            for retriever_name, retriever in self.retrievers.items():
                try:
                    if retriever_name == "colbert":
                        # ColBERT requires async handling
                        import asyncio
                        documents = asyncio.run(retriever.retrieve(query, self.config))
                    else:
                        documents = retriever.retrieve(query, self.config)
                    
                    all_documents.extend(documents)
                    
                except Exception as e:
                    logger.error(f"Error in {retriever_name} retriever: {e}")
                    continue
        
        # Sort by score and remove duplicates
        unique_documents = {}
        for doc in all_documents:
            doc_id = doc.get("id", doc["content"][:100])
            if doc_id not in unique_documents or doc["score"] > unique_documents[doc_id]["score"]:
                unique_documents[doc_id] = doc
        
        # Sort by score and take top_k
        sorted_documents = sorted(
            unique_documents.values(),
            key=lambda x: x["score"],
            reverse=True
        )[:self.config.top_k]
        
        # Return only the content for DSPy compatibility
        return [doc["content"] for doc in sorted_documents]
    
    def retrieve_with_metadata(self, query: str) -> List[Dict[str, Any]]:
        """Retrieve documents with full metadata.
        
        Args:
            query: The search query
            
        Returns:
            List of documents with full metadata
        """
        all_documents = []
        
        for retriever_name, retriever in self.retrievers.items():
            try:
                if retriever_name == "colbert":
                    # ColBERT requires async handling
                    import asyncio
                    documents = asyncio.run(retriever.retrieve(query, self.config))
                else:
                    documents = retriever.retrieve(query, self.config)
                
                all_documents.extend(documents)
                
            except Exception as e:
                logger.error(f"Error in {retriever_name} retriever: {e}")
                continue
        
        # Sort by score and remove duplicates
        unique_documents = {}
        for doc in all_documents:
            doc_id = doc.get("id", doc["content"][:100])
            if doc_id not in unique_documents or doc["score"] > unique_documents[doc_id]["score"]:
                unique_documents[doc_id] = doc
        
        # Sort by score and take top_k
        sorted_documents = sorted(
            unique_documents.values(),
            key=lambda x: x["score"],
            reverse=True
        )[:self.config.top_k]
        
        return sorted_documents


# Factory function to create retriever
def create_retriever(config: RetrievalConfig = None) -> MultiBackendRetriever:
    """Create a multi-backend retriever instance.
    
    Args:
        config: Retrieval configuration
        
    Returns:
        MultiBackendRetriever instance
    """
    return MultiBackendRetriever(config)
