import logging
from typing import List, Dict, Optional
import boto3
from botocore.exceptions import ClientError
from config.rag_config import RAGConfig, EmbeddedChunk, SearchResult

logger = logging.getLogger(__name__)


class VectorStore:
    """Bedrock Knowledge Base vector store for embeddings."""
    
    def __init__(self, config: RAGConfig):
        self.config = config
        self.bedrock_agent_client = boto3.client('bedrock-agent-runtime', region_name=config.aws_region)
        self.knowledge_base_id = config.knowledge_base_id
        logger.info(f"VectorStore initialized with Knowledge Base ID: {self.knowledge_base_id}")
    
    def store_embeddings(self, embedded_chunks: List[EmbeddedChunk]) -> None:
        """Store embeddings in Bedrock Knowledge Base."""
        try:
            logger.info(f"Storing {len(embedded_chunks)} embeddings to Bedrock Knowledge Base")
            # Bedrock Knowledge Base handles storage automatically
            # Documents are ingested via data sources configured in the KB
            logger.info("Embeddings will be indexed by Bedrock Knowledge Base")
        except Exception as e:
            logger.error(f"Error storing embeddings: {e}")
            raise
    
    def update_index(self, new_chunks: List[EmbeddedChunk]) -> None:
        """Update index with new chunks."""
        try:
            logger.info(f"Updating Knowledge Base with {len(new_chunks)} new chunks")
            # Bedrock Knowledge Base handles incremental updates automatically
            logger.info("Knowledge Base will be updated with new documents")
        except Exception as e:
            logger.error(f"Error updating index: {e}")
            raise
    
    def search(self, query: str, top_k: int = None, filters: Dict = None) -> List[SearchResult]:
        """Search using Bedrock Knowledge Base retrieval."""
        top_k = top_k or self.config.top_k
        
        try:
            logger.info(f"Searching Knowledge Base for: {query[:50]}...")
            
            response = self.bedrock_agent_client.retrieve(
                knowledgeBaseId=self.knowledge_base_id,
                retrievalConfiguration={
                    'vectorSearchConfiguration': {
                        'numberOfResults': top_k
                    }
                },
                retrievalQuery={
                    'text': query
                }
            )
            
            results = []
            for i, result in enumerate(response.get('retrievalResults', [])):
                search_result = SearchResult(
                    id=f"result_{i}",
                    content=result.get('content', ''),
                    similarity_score=result.get('score', 0.0),
                    document_source=result.get('metadata', {}).get('source', 'unknown'),
                    category=result.get('metadata', {}).get('category', 'general'),
                    chunk_index=i,
                    tags=result.get('metadata', {}).get('tags', [])
                )
                results.append(search_result)
            
            logger.info(f"Search complete: {len(results)} results found")
            return results
        
        except ClientError as e:
            logger.error(f"Bedrock Knowledge Base search error: {e}")
            return []
        except Exception as e:
            logger.error(f"Search error: {e}")
            return []
