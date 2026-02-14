import os
import logging
from pathlib import Path
from typing import List
import tiktoken
from config.rag_config import RAGConfig, DocumentChunk

logger = logging.getLogger(__name__)


class DocumentIngester:
    """Handles document discovery, parsing, and chunking."""
    
    SUPPORTED_FORMATS = {'.pdf', '.txt', '.docx', '.md', '.csv'}
    
    def __init__(self, config: RAGConfig):
        self.config = config
        self.encoding = tiktoken.get_encoding("cl100k_base")
    
    def discover_documents(self, docs_path: str = None) -> List[str]:
        """Discover all supported document files in the docs folder."""
        docs_path = docs_path or self.config.docs_path
        
        if not os.path.exists(docs_path):
            logger.warning(f"Docs path does not exist: {docs_path}")
            return []
        
        documents = []
        for file_path in Path(docs_path).rglob('*'):
            if file_path.is_file() and file_path.suffix.lower() in self.SUPPORTED_FORMATS:
                documents.append(str(file_path))
        
        logger.info(f"Discovered {len(documents)} documents in {docs_path}")
        return documents
    
    def chunk_document(self, content: str, chunk_size: int = None) -> List[str]:
        """Split document content into chunks based on token count."""
        chunk_size = chunk_size or self.config.chunk_size
        
        tokens = self.encoding.encode(content)
        chunks = []
        
        for i in range(0, len(tokens), chunk_size):
            chunk_tokens = tokens[i:i + chunk_size]
            chunk_text = self.encoding.decode(chunk_tokens)
            chunks.append(chunk_text)
        
        return chunks
    
    def _parse_pdf(self, file_path: str) -> str:
        """Parse PDF file and extract text."""
        try:
            from PyPDF2 import PdfReader
            with open(file_path, 'rb') as f:
                reader = PdfReader(f)
                text = ""
                for page in reader.pages:
                    text += page.extract_text()
            return text
        except Exception as e:
            logger.error(f"Error parsing PDF {file_path}: {e}")
            return ""
    
    def _parse_txt(self, file_path: str) -> str:
        """Parse TXT file."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        except Exception as e:
            logger.error(f"Error parsing TXT {file_path}: {e}")
            return ""
    
    def _parse_docx(self, file_path: str) -> str:
        """Parse DOCX file and extract text."""
        try:
            from docx import Document
            doc = Document(file_path)
            text = ""
            for para in doc.paragraphs:
                text += para.text + "\n"
            return text
        except Exception as e:
            logger.error(f"Error parsing DOCX {file_path}: {e}")
            return ""
    
    def _parse_markdown(self, file_path: str) -> str:
        """Parse Markdown file."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        except Exception as e:
            logger.error(f"Error parsing Markdown {file_path}: {e}")
            return ""
    
    def _parse_document(self, file_path: str) -> str:
        """Parse document based on file type."""
        suffix = Path(file_path).suffix.lower()
        
        if suffix == '.pdf':
            return self._parse_pdf(file_path)
        elif suffix == '.txt':
            return self._parse_txt(file_path)
        elif suffix == '.docx':
            return self._parse_docx(file_path)
        elif suffix == '.md':
            return self._parse_markdown(file_path)
        elif suffix == '.csv':
                return self._parse_csv(file_path)
        else:
            logger.warning(f"Unsupported file format: {suffix}")
            return ""
    
    def ingest_documents(self, file_paths: List[str] = None) -> List[DocumentChunk]:
        """Ingest documents and return list of chunks."""
        if file_paths is None:
            file_paths = self.discover_documents()
        
        logger.info(f"Starting ingestion of {len(file_paths)} documents")
        chunks = []
        
        for file_path in file_paths:
            try:
                content = self._parse_document(file_path)
                if not content:
                    logger.warning(f"No content extracted from {file_path}")
                    continue
                
                doc_chunks = self.chunk_document(content)
                file_name = Path(file_path).name
                
                for chunk_idx, chunk_content in enumerate(doc_chunks):
                    chunk_id = f"{Path(file_path).stem}_chunk_{chunk_idx}"
                    chunk = DocumentChunk(
                        id=chunk_id,
                        content=chunk_content,
                        document_source=file_name,
                        document_path=file_path,
                        chunk_index=chunk_idx,
                        category="general"
                    )
                    chunks.append(chunk)
                
                logger.info(f"Ingested {file_name}: {len(doc_chunks)} chunks")
            
            except Exception as e:
                logger.error(f"Error ingesting {file_path}: {e}")
                continue
        
        logger.info(f"Ingestion complete: {len(chunks)} total chunks created")
        return chunks
