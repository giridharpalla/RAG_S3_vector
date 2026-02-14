import logging
from llm.llm_handler import LLMHandler
from rag.orchestrator import RAGOrchestrator
from config.rag_config import RAGConfig

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    llm = LLMHandler()
    model_info = llm.get_model_info()
    print(f"Model info: {model_info}")
    
    # Initialize RAG orchestrator
    try:
        config = RAGConfig()
        rag = RAGOrchestrator(config)
        print("RAG system initialized")
        
        # Ingest knowledge base on first run
        try:
            rag.ingest_knowledge_base()
            print("Knowledge base ingested")
        except Exception as e:
            logger.warning(f"Knowledge base ingestion skipped: {e}")
    except Exception as e:
        logger.warning(f"RAG system not available: {e}")
        rag = None
    
    while True:
        user_input = input("You: ")
        if user_input.lower() in ["quit", "exit", "bye"]:
            break
        
        # Use RAG if available
        if rag:
            try:
                augmented_prompt = rag.augment_and_respond(user_input)
                response = llm.invoke(augmented_prompt)
            except Exception as e:
                logger.warning(f"RAG augmentation failed: {e}, using direct query")
                response = llm.get_response(user_input)
        else:
            response = llm.get_response(user_input)
        
        print(f"Bot: {response}")

if __name__ == "__main__":
    main()
