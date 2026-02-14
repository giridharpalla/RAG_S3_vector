#!/usr/bin/env python3
"""Test script for RAG system with Bedrock Knowledge Base."""

import logging
from config.rag_config import RAGConfig
from rag.orchestrator import RAGOrchestrator
from llm.llm_handler import LLMHandler

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def test_rag_system():
    """Test the RAG system end-to-end."""
    
    print("\n" + "="*60)
    print("RAG System Test with Bedrock Knowledge Base")
    print("="*60 + "\n")
    
    try:
        # Initialize RAG
        print("1. Initializing RAG Orchestrator...")
        config = RAGConfig()
        config.validate()
        rag = RAGOrchestrator(config)
        print("   ✓ RAG Orchestrator initialized")
        print(f"   ✓ Knowledge Base ID: {config.knowledge_base_id}")
        
        # Initialize LLM
        print("\n2. Initializing LLM Handler...")
        llm = LLMHandler()
        model_info = llm.get_model_info()
        print(f"   ✓ LLM initialized: {model_info}")
        
        # Test query
        print("\n3. Testing RAG retrieval and augmentation...")
        test_query = "What is the main topic of the documents?"
        print(f"   Query: {test_query}")
        
        augmented_prompt = rag.augment_and_respond(test_query)
        print(f"   ✓ Query augmented with context")
        
        # Get LLM response
        print("\n4. Getting LLM response with context...")
        response = llm.invoke(augmented_prompt)
        print(f"   ✓ Response received")
        print(f"\n   Bot: {response}\n")
        
        print("="*60)
        print("✓ RAG System Test Completed Successfully!")
        print("="*60 + "\n")
        
    except Exception as e:
        print(f"\n✗ Error: {e}")
        logger.exception("Test failed")
        return False
    
    return True


if __name__ == "__main__":
    success = test_rag_system()
    exit(0 if success else 1)
