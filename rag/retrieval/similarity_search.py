import logging
from typing import List, Dict, Optional
from config.rag_config import RAGConfig, SearchResult
from rag.storage.vector_store import VectorStore
from rag.embeddings.embedding_generator import EmbeddingGenerator

logger = logging.getLogger(__name__)


class SimilaritySearch:
    """Performs similarity search using Bedrock Knowledge Base."""
    
    def __init__(self, config: RAGConfig, vector_store: VectorStore, embedding_generator: EmbeddingGenerator):
        self.config = config
        self.vector_store = vector_store
        self.embedding_generator = embedding_generator
    
    def search(self, query: str, top_k: int = None, filters: Dict = None) -> List[SearchResult]:
        """Search using Bedrock Knowledge Base retrieval."""
        top_k = top_k or self.config.top_k
        
        try:
            logger.info(f"Starting Bedrock Knowledge Base search for: {query[:50]}...")
            
            # Use Bedrock Knowledge Base search
            results = self.vector_store.search(query, top_k=top_k, filters=filters)
            
            logger.info(f"Search complete: {len(results)} results found")
            return results
        
        except Exception as e:
            logger.error(f"Search error: {e}")
            return []
