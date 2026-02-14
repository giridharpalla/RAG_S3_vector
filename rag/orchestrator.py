import logging
from typing import List, Dict, Optional
from config.rag_config import RAGConfig
from rag.ingestion.document_ingester import DocumentIngester
from rag.embeddings.embedding_generator import EmbeddingGenerator
from rag.storage.vector_store import VectorStore
from rag.retrieval.similarity_search import SimilaritySearch
from rag.augmentation.context_augmenter import ContextAugmenter

logger = logging.getLogger(__name__)


class RAGOrchestrator:
    """Coordinates all RAG components."""
    
    def __init__(self, config: RAGConfig = None):
        self.config = config or RAGConfig()
        self.config.validate()
        
        self.ingester = DocumentIngester(self.config)
        self.embedding_gen = EmbeddingGenerator(self.config)
        self.vector_store = VectorStore(self.config)
        self.search = SimilaritySearch(self.config, self.vector_store, self.embedding_gen)
        self.augmenter = ContextAugmenter(self.config)
        
        logger.info("RAG Orchestrator initialized")
    
    def ingest_knowledge_base(self) -> None:
        """One-time ingestion of knowledge base."""
        try:
            logger.info("Starting knowledge base ingestion")
            
            # Discover and ingest documents
            chunks = self.ingester.ingest_documents()
            if not chunks:
                logger.warning("No documents found to ingest")
                return
            
            # Generate embeddings
            embedded_chunks = self.embedding_gen.generate_embeddings(chunks)
            if not embedded_chunks:
                logger.warning("No embeddings generated")
                return
            
            # Store in S3
            self.vector_store.store_embeddings(embedded_chunks)
            
            logger.info(f"Knowledge base ingestion complete: {len(embedded_chunks)} chunks stored")
        
        except Exception as e:
            logger.error(f"Error during knowledge base ingestion: {e}")
            raise
    
    def update_knowledge_base(self) -> None:
        """Detect and ingest new documents."""
        try:
            logger.info("Starting knowledge base update")
            
            # Discover documents
            all_files = self.ingester.discover_documents()
            
            # Load existing index
            try:
                existing_index = self.vector_store.load_index()
                existing_sources = {e['metadata']['document_path'] for e in existing_index.embeddings}
            except:
                existing_sources = set()
            
            # Find new documents
            new_files = [f for f in all_files if f not in existing_sources]
            
            if not new_files:
                logger.info("No new documents found")
                return
            
            logger.info(f"Found {len(new_files)} new documents")
            
            # Ingest new documents
            new_chunks = self.ingester.ingest_documents(new_files)
            if not new_chunks:
                logger.warning("No chunks from new documents")
                return
            
            # Generate embeddings
            embedded_chunks = self.embedding_gen.generate_embeddings(new_chunks)
            if not embedded_chunks:
                logger.warning("No embeddings generated for new chunks")
                return
            
            # Update index
            self.vector_store.update_index(embedded_chunks)
            
            logger.info(f"Knowledge base updated: {len(embedded_chunks)} new chunks added")
        
        except Exception as e:
            logger.error(f"Error during knowledge base update: {e}")
            raise
    
    def augment_and_respond(self, user_query: str, filters: Dict = None) -> str:
        """Main entry point: retrieve context and augment query."""
        try:
            logger.info(f"Processing query: {user_query[:50]}...")
            
            # Search for relevant context
            search_results = self.search.search(user_query, filters=filters)
            
            # Augment query with context
            augmented_prompt = self.augmenter.augment_query(user_query, search_results)
            
            logger.info(f"Query augmented with {len(search_results)} context chunks")
            return augmented_prompt
        
        except Exception as e:
            logger.error(f"Error during augmentation: {e}")
            return user_query
