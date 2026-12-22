from functools import lru_cache
import os
from pathlib import Path

from pydantic import BaseModel, Field


class Settings(BaseModel):
    # API & Service
    request_timeout_seconds: float = Field(default=60.0, gt=0)

    # LLM & Agents
    default_agent: str = "ollama:qwen3:0.6b"
    default_research_agent: str = "ollama:qwen3:0.6b"
    ollama_url: str = "http://ollama:11434"
    ollama_num_ctx: int = Field(default=2048, gt=0)

    # RAG & Documents
    vector_store: str = "chroma_db"
    embedding_path: str = "/app/models/paraphrase-multilingual-MiniLM-L12-v2"
    raw_documents: Path = Path("raw_documents")
    processed_documents: Path = Path("processed_documents")
    chunk_size: int = Field(default=1000, gt=0)
    chunk_overlap: int = Field(default=150, ge=0)
    rag_top_k: int = Field(default=5, gt=0)
    rag_min_score: float = Field(default=0.3, ge=0.0, le=1.0)

    # ChromaDB
    chroma_path: str | None = None
    chroma_collection: str | None = None

    # Neo4j
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "password"
    neo4j_database: str = "neo4j"
    neo4j_index: str = "neo4j_index"

    # Postgres
    database_url: str = "postgresql://app:app_password@db:5432/app_db"

    # Redis
    redis_host: str = "localhost"
    redis_port: str = "6379"
    redis_url: str = "redis://localhost:6379/0"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    redis_host = os.getenv("REDIS_HOST", "localhost")
    redis_port = os.getenv("REDIS_PORT", "6379")

    return Settings(
        request_timeout_seconds=float(os.getenv("REQUEST_TIMEOUT_SECONDS", "60")),
        default_agent=os.environ.get("DEFAULT_AGENT", "ollama:qwen3:0.6b"),
        default_research_agent=os.environ.get(
            "DEFAULT_RESEARCH_AGENT", "ollama:qwen3:0.6b"
        ),
        ollama_url=os.getenv("OLLAMA_URL", "http://ollama:11434"),
        ollama_num_ctx=int(os.getenv("OLLAMA_NUM_CTX", "2048")),
        vector_store=os.environ.get("VECTOR_STORE", "chroma_db"),
        embedding_path=os.environ.get(
            "EMBEDDING_PATH",
            "/app/models/paraphrase-multilingual-MiniLM-L12-v2",
        ),
        raw_documents=Path(os.environ.get("RAW_DOCUMENTS", "raw_documents")),
        processed_documents=Path(
            os.environ.get("PROCESSED_DOCUMENTS", "processed_documents")
        ),
        chunk_size=int(os.getenv("CHUNK_SIZE", "1000")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "150")),
        rag_top_k=int(os.getenv("RAG_TOP_K", "5")),
        rag_min_score=float(os.getenv("RAG_MIN_SCORE", "0.3")),
        chroma_path=os.environ.get("CHROMA_PATH"),
        chroma_collection=os.environ.get("CHROMA_COLLECTION"),
        neo4j_uri=os.getenv("NEO4J_URI", "bolt://localhost:7687"),
        neo4j_user=os.getenv("NEO4J_USER", "neo4j"),
        neo4j_password=os.getenv("NEO4J_PASSWORD", "password"),
        neo4j_database=os.getenv("NEO4J_DATABASE", "neo4j"),
        neo4j_index=os.getenv("NEO4J_INDEX", "neo4j"),
        database_url=os.getenv(
            "DATABASE_URL",
            "postgresql://app:app_password@db:5432/app_db",
        ),
        redis_host=redis_host,
        redis_port=redis_port,
        redis_url=os.getenv("REDIS_URL", f"redis://{redis_host}:{redis_port}/0"),
    )


settings = get_settings()
