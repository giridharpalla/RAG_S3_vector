import logging
from typing import List
from config.rag_config import RAGConfig, SearchResult

logger = logging.getLogger(__name__)


class ContextAugmenter:
    """Formats and augments queries with retrieved context."""
    
    def __init__(self, config: RAGConfig):
        self.config = config
    
    def format_context(self, chunks: List[SearchResult]) -> str:
        """Format chunks with attribution."""
        if not chunks:
            return ""
        
        context_parts = []
        for i, chunk in enumerate(chunks, 1):
            formatted_chunk = f"[Source {i}: {chunk.document_source} (Chunk {chunk.chunk_index}, Score: {chunk.similarity_score:.2f})]:\n{chunk.content}\n"
            context_parts.append(formatted_chunk)
        
        return "\n".join(context_parts)
    
    def augment_query(self, user_query: str, context_chunks: List[SearchResult]) -> str:
        """Prepend context to user query."""
        if not context_chunks:
            return user_query
        
        context = self.format_context(context_chunks)
        
        augmented_prompt = f"""You are a helpful AI assistant. Use the following context to answer the user's question.

CONTEXT:
{context}

USER QUESTION:
{user_query}

Please provide an answer based on the context provided above."""
        
        return augmented_prompt
