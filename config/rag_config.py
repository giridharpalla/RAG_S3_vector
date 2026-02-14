import os
import logging
from dataclasses import dataclass, field, asdict
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


@dataclass
class RAGConfig:
    """Configuration for RAG system."""
    
    docs_path: str = field(default_factory=lambda: os.getenv("RAG_DOCS_PATH", "./docs"))
    chunk_size: int = field(default_factory=lambda: int(os.getenv("RAG_CHUNK_SIZE", "512")))
    embedding_model: str = field(default_factory=lambda: os.getenv("RAG_EMBEDDING_MODEL", "amazon.titan-embed-text-v2:0"))
    batch_size: int = field(default_factory=lambda: int(os.getenv("RAG_BATCH_SIZE", "10")))
    top_k: int = field(default_factory=lambda: int(os.getenv("RAG_TOP_K", "5")))
    similarity_threshold: float = field(default_factory=lambda: float(os.getenv("RAG_SIMILARITY_THRESHOLD", "0.5")))
    knowledge_base_id: str = field(default_factory=lambda: os.getenv("RAG_KNOWLEDGE_BASE_ID", ""))
    aws_region: str = field(default_factory=lambda: os.getenv("AWS_REGION", "us-east-1"))
    
    def validate(self) -> None:
        """Validate configuration parameters."""
        errors = []
        if self.chunk_size <= 0:
            errors.append("chunk_size must be positive")
        if self.batch_size <= 0:
            errors.append("batch_size must be positive")
        if self.top_k <= 0:
            errors.append("top_k must be positive")
        if not (0 <= self.similarity_threshold <= 1):
            errors.append("similarity_threshold must be between 0 and 1")
        if not self.knowledge_base_id:
            errors.append("knowledge_base_id cannot be empty")
        if not self.embedding_model:
            errors.append("embedding_model cannot be empty")
        
        if errors:
            raise ValueError("Configuration validation failed: " + "; ".join(errors))
    
    def to_dict(self) -> dict:
        """Convert configuration to dictionary."""
        return asdict(self)


@dataclass
class DocumentChunk:
    """Represents a chunk of a document."""
    
    id: str
    content: str
    document_source: str
    document_path: str
    chunk_index: int
    category: str = "general"
    tags: list = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")
    
    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return asdict(self)


@dataclass
class EmbeddedChunk:
    """Represents a chunk with its embedding vector."""
    
    id: str
    content: str
    embedding: list
    document_source: str
    document_path: str
    chunk_index: int
    category: str = "general"
    tags: list = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")
    
    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return asdict(self)


@dataclass
class SearchResult:
    """Represents a search result."""
    
    id: str
    content: str
    similarity_score: float
    document_source: str
    category: str
    chunk_index: int
    tags: list = field(default_factory=list)
    
    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return asdict(self)


@dataclass
class VectorIndex:
    """Represents the vector index."""
    
    total_chunks: int
    categories: list
    embeddings: list
    last_updated: str = field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")
    
    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "total_chunks": self.total_chunks,
            "categories": self.categories,
            "embeddings": [e.to_dict() if hasattr(e, 'to_dict') else e for e in self.embeddings],
            "last_updated": self.last_updated
        }
