import logging
import time
from typing import List
import boto3
from botocore.exceptions import ClientError
from config.rag_config import RAGConfig, DocumentChunk, EmbeddedChunk

logger = logging.getLogger(__name__)


class EmbeddingGenerator:
    """Generates embeddings using AWS Titan Text Embedding model."""
    
    def __init__(self, config: RAGConfig):
        self.config = config
        self.client = boto3.client('bedrock-runtime', region_name=config.aws_region)
        self.model_id = config.embedding_model
    
    def embed_text(self, text: str) -> List[float]:
        """Generate embedding for a single text."""
        try:
            response = self.client.invoke_model(
                modelId=self.model_id,
                body=f'{{"inputText": "{text}"}}'
            )
            result = response['body'].read()
            import json
            embedding_data = json.loads(result)
            return embedding_data['embedding']
        except ClientError as e:
            logger.error(f"Error embedding text: {e}")
            raise
    
    def embed_query(self, query: str) -> List[float]:
        """Generate embedding for a user query."""
        return self.embed_text(query)
    
    def generate_embeddings(self, chunks: List[DocumentChunk], batch_size: int = None) -> List[EmbeddedChunk]:
        """Generate embeddings for chunks with batch processing."""
        batch_size = batch_size or self.config.batch_size
        embedded_chunks = []
        failed_count = 0
        
        logger.info(f"Starting embedding generation for {len(chunks)} chunks")
        
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            
            for chunk in batch:
                try:
                    embedding = self.embed_text(chunk.content)
                    embedded_chunk = EmbeddedChunk(
                        id=chunk.id,
                        content=chunk.content,
                        embedding=embedding,
                        document_source=chunk.document_source,
                        document_path=chunk.document_path,
                        chunk_index=chunk.chunk_index,
                        category=chunk.category,
                        tags=chunk.tags,
                        created_at=chunk.created_at
                    )
                    embedded_chunks.append(embedded_chunk)
                except Exception as e:
                    logger.error(f"Failed to embed chunk {chunk.id}: {e}")
                    failed_count += 1
                    continue
            
            logger.info(f"Processed batch {i // batch_size + 1}: {len(batch)} chunks")
        
        logger.info(f"Embedding complete: {len(embedded_chunks)} successful, {failed_count} failed")
        return embedded_chunks
