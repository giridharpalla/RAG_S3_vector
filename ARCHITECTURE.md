# RAG System Architecture

## System Overview

This document describes the architecture of the RAG (Retrieval-Augmented Generation) system with AWS Bedrock Knowledge Base integration.

## High-Level Architecture

```mermaid
graph TB
    User["👤 User"]
    Main["main.py<br/>Application Entry"]
    LLMHandler["LLM Handler<br/>Bedrock Integration"]
    RAGOrch["RAG Orchestrator<br/>Coordination"]
    
    User -->|Query| Main
    Main -->|Initialize| LLMHandler
    Main -->|Initialize| RAGOrch
    Main -->|User Input| RAGOrch
    RAGOrch -->|Augmented Prompt| LLMHandler
    LLMHandler -->|Response| Main
    Main -->|Answer| User
```

## Complete RAG Pipeline Flow

```mermaid
graph LR
    A["User Query"] -->|Input| B["RAG Orchestrator"]
    B -->|Search| C["Bedrock Knowledge Base"]
    C -->|Retrieve| D["Top-K Results<br/>5 Chunks"]
    D -->|Format| E["Context Augmenter"]
    E -->|Augmented Prompt| F["LLM Handler"]
    F -->|Invoke| G["Bedrock LLM<br/>Nova Model"]
    G -->|Generate| H["Grounded Response"]
    H -->|Return| I["User"]
    
    style A fill:#e1f5ff
    style C fill:#fff3e0
    style G fill:#f3e5f5
    style H fill:#e8f5e9
```

## Document Ingestion Flow

```mermaid
graph TD
    A["Documents<br/>PDF, TXT, DOCX, MD"] -->|Discover| B["Document Ingester"]
    B -->|Parse| C["Extract Text"]
    C -->|Chunk| D["Split by Tokens<br/>512 tokens/chunk"]
    D -->|Metadata| E["Add Source Info<br/>Filename, Path, Index"]
    E -->|Output| F["DocumentChunk Objects"]
    F -->|Send| G["Embedding Generator"]
    G -->|Embed| H["Bedrock Titan<br/>Embeddings"]
    H -->|Generate| I["1024-D Vectors"]
    I -->|Store| J["Bedrock Knowledge Base"]
    J -->|Index| K["Vector Index<br/>Ready for Search"]
    
    style A fill:#fff3e0
    style B fill:#e3f2fd
    style H fill:#f3e5f5
    style K fill:#e8f5e9
```

## Query Processing Flow

```mermaid
graph TD
    A["User Query"] -->|Input| B["RAG Orchestrator"]
    B -->|Extract| C["Query Text"]
    C -->|Search| D["Similarity Search"]
    D -->|Query| E["Bedrock Knowledge Base"]
    E -->|Semantic Search| F["Vector Similarity"]
    F -->|Retrieve| G["Top-K Results<br/>Default: 5"]
    G -->|Filter| H["Apply Threshold<br/>Min Score: 0.5"]
    H -->|Format| I["Context Augmenter"]
    I -->|Combine| J["Original Query +<br/>Retrieved Context"]
    J -->|Create| K["Augmented Prompt"]
    K -->|Send| L["LLM Handler"]
    L -->|Invoke| M["Bedrock LLM"]
    M -->|Generate| N["Response"]
    N -->|Return| O["User"]
    
    style A fill:#e1f5ff
    style E fill:#fff3e0
    style M fill:#f3e5f5
    style N fill:#e8f5e9
```

## Component Interaction Diagram

```mermaid
graph TB
    subgraph Config["Configuration Layer"]
        RC["RAGConfig<br/>Settings & Models"]
    end
    
    subgraph Ingestion["Ingestion Layer"]
        DI["Document Ingester<br/>Discovery & Parsing"]
    end
    
    subgraph Embedding["Embedding Layer"]
        EG["Embedding Generator<br/>Titan Embeddings"]
    end
    
    subgraph Storage["Storage Layer"]
        VS["Vector Store<br/>Bedrock KB"]
    end
    
    subgraph Retrieval["Retrieval Layer"]
        SS["Similarity Search<br/>Semantic Search"]
    end
    
    subgraph Augmentation["Augmentation Layer"]
        CA["Context Augmenter<br/>Prompt Enhancement"]
    end
    
    subgraph LLM["LLM Layer"]
        LH["LLM Handler<br/>Bedrock Integration"]
    end
    
    subgraph Orchestration["Orchestration Layer"]
        RO["RAG Orchestrator<br/>Coordination"]
    end
    
    RC -->|Config| DI
    RC -->|Config| EG
    RC -->|Config| SS
    RC -->|Config| CA
    RC -->|Config| LH
    
    DI -->|Chunks| EG
    EG -->|Embeddings| VS
    VS -->|Index| SS
    SS -->|Results| CA
    CA -->|Augmented| LH
    
    RO -->|Orchestrate| DI
    RO -->|Orchestrate| EG
    RO -->|Orchestrate| VS
    RO -->|Orchestrate| SS
    RO -->|Orchestrate| CA
    RO -->|Orchestrate| LH
    
    style Config fill:#e0e0e0
    style Ingestion fill:#e3f2fd
    style Embedding fill:#f3e5f5
    style Storage fill:#fff3e0
    style Retrieval fill:#e8f5e9
    style Augmentation fill:#fce4ec
    style LLM fill:#f1f8e9
    style Orchestration fill:#ede7f6
```

## Data Flow Diagram

```mermaid
graph LR
    subgraph Input["Input"]
        UQ["User Query"]
        Docs["Documents"]
    end
    
    subgraph Processing["Processing"]
        DI["Ingest &<br/>Chunk"]
        EG["Generate<br/>Embeddings"]
        SS["Semantic<br/>Search"]
        CA["Augment<br/>Query"]
    end
    
    subgraph Storage["Storage"]
        KB["Bedrock<br/>Knowledge Base"]
    end
    
    subgraph LLM["LLM"]
        LH["Bedrock<br/>LLM"]
    end
    
    subgraph Output["Output"]
        Response["Grounded<br/>Response"]
    end
    
    Docs -->|Discover| DI
    DI -->|Chunks| EG
    EG -->|Vectors| KB
    
    UQ -->|Query| SS
    KB -->|Index| SS
    SS -->|Context| CA
    UQ -->|Original| CA
    
    CA -->|Augmented| LH
    LH -->|Generate| Response
    
    style Input fill:#e1f5ff
    style Processing fill:#f5f5f5
    style Storage fill:#fff3e0
    style LLM fill:#f3e5f5
    style Output fill:#e8f5e9
```

## Error Handling Flow

```mermaid
graph TD
    A["Operation"] -->|Try| B{Success?}
    B -->|Yes| C["Continue"]
    B -->|No| D{Error Type?}
    
    D -->|Document Parse| E["Log Error<br/>Skip Document"]
    D -->|Embedding API| F["Retry<br/>Max 3 Times"]
    D -->|Search| G["Return Empty<br/>Log Error"]
    D -->|Augmentation| H["Use Original<br/>Query"]
    D -->|Storage| I["Raise Exception<br/>Log Error"]
    
    E --> J["Continue Processing"]
    F -->|Success| C
    F -->|Fail| E
    G --> J
    H --> J
    I --> K["Stop & Alert"]
    
    style A fill:#e3f2fd
    style C fill:#e8f5e9
    style K fill:#ffebee
```

## Deployment Architecture

```mermaid
graph TB
    subgraph Local["Local Development"]
        App["Python Application"]
        Env[".env Configuration"]
    end
    
    subgraph AWS["AWS Services"]
        Bedrock["AWS Bedrock<br/>LLM & Embeddings"]
        KB["Knowledge Base<br/>Vector Storage"]
        S3["S3 Bucket<br/>Document Source"]
    end
    
    subgraph External["External Services"]
        GitHub["GitHub<br/>Version Control"]
    end
    
    App -->|API Calls| Bedrock
    App -->|Query| KB
    KB -->|Index| S3
    Env -->|Credentials| AWS
    App -->|Push Code| GitHub
    
    style Local fill:#e3f2fd
    style AWS fill:#fff3e0
    style External fill:#f3e5f5
```

## Module Dependencies

```mermaid
graph TD
    Main["main.py"]
    
    Main -->|Import| LLMHandler["llm.llm_handler"]
    Main -->|Import| RAGOrch["rag.orchestrator"]
    Main -->|Import| Config["config.rag_config"]
    
    RAGOrch -->|Import| DI["rag.ingestion"]
    RAGOrch -->|Import| EG["rag.embeddings"]
    RAGOrch -->|Import| VS["rag.storage"]
    RAGOrch -->|Import| SS["rag.retrieval"]
    RAGOrch -->|Import| CA["rag.augmentation"]
    RAGOrch -->|Import| Config
    
    LLMHandler -->|Import| SessionStore["llm.session_store"]
    
    DI -->|Import| Config
    EG -->|Import| Config
    VS -->|Import| Config
    SS -->|Import| Config
    CA -->|Import| Config
    
    style Main fill:#e3f2fd
    style Config fill:#e0e0e0
    style LLMHandler fill:#f1f8e9
    style RAGOrch fill:#ede7f6
```

## Performance Characteristics

```mermaid
graph LR
    A["Document Ingestion<br/>1-5 sec"] -->|Chunks| B["Embedding Generation<br/>2-10 sec<br/>Batch: 10"]
    B -->|Vectors| C["Storage<br/>1-2 sec"]
    C -->|Index| D["Query Processing<br/>3-5 sec"]
    D -->|Results| E["LLM Response<br/>2-5 sec"]
    E -->|Answer| F["Total: 8-22 sec"]
    
    style A fill:#e3f2fd
    style B fill:#f3e5f5
    style C fill:#fff3e0
    style D fill:#e8f5e9
    style E fill:#f1f8e9
    style F fill:#ede7f6
```

## Security Architecture

```mermaid
graph TB
    subgraph Secrets["Secrets Management"]
        ENV[".env File<br/>Local Only"]
        GITIGNORE[".gitignore<br/>Prevent Commits"]
    end
    
    subgraph AWS["AWS Security"]
        IAM["IAM Credentials<br/>Access Keys"]
        KB["Knowledge Base<br/>Encrypted"]
    end
    
    subgraph Code["Code Security"]
        NoHardcode["No Hardcoded<br/>Secrets"]
        EnvVars["Environment<br/>Variables"]
    end
    
    ENV -->|Protect| GITIGNORE
    IAM -->|Authenticate| KB
    NoHardcode -->|Use| EnvVars
    EnvVars -->|Load| IAM
    
    style Secrets fill:#ffebee
    style AWS fill:#fff3e0
    style Code fill:#e3f2fd
```

## Scalability Considerations

- **Batch Processing**: Embeddings processed in batches of 10 for efficiency
- **Vector Indexing**: Bedrock Knowledge Base handles indexing automatically
- **Caching**: Query results can be cached for repeated queries
- **Async Processing**: Can be extended for async document ingestion
- **Distributed**: Can be deployed on multiple instances with shared Knowledge Base

## Future Enhancements

- [ ] Multi-language support
- [ ] Real-time document updates
- [ ] Query result caching
- [ ] Advanced filtering options
- [ ] Custom embedding models
- [ ] Feedback loop for relevance improvement
- [ ] Analytics and monitoring
- [ ] API endpoint exposure
