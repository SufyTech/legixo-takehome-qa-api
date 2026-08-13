"""
All environment configuration lives here, loaded once at import time.
Everything else in the app imports `settings` from this module instead of
calling os.environ directly, so there is exactly one place that knows the
env var names.
"""
import os
from dotenv import load_dotenv

load_dotenv()  # reads .env if present; real env vars always win


def _int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


class Settings:
    # Pinecone
    pinecone_api_key: str = os.getenv("PINECONE_API_KEY", "")
    pinecone_index_name: str = os.getenv("PINECONE_INDEX_NAME", "legixo-takehome")
    pinecone_cloud: str = os.getenv("PINECONE_CLOUD", "aws")
    pinecone_region: str = os.getenv("PINECONE_REGION", "us-east-1")
    pinecone_namespace: str = os.getenv("PINECONE_NAMESPACE", "default")

    # Embeddings - Pinecone's own hosted model, no OpenAI account needed
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "llama-text-embed-v2")
    embedding_dimension: int = _int("EMBEDDING_DIMENSION", 1024)

    # Groq (LLM)
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    groq_model: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

    # Ingestion
    data_dir: str = os.getenv("DATA_DIR", "data")
    chunk_size: int = _int("CHUNK_SIZE", 400)
    chunk_overlap: int = _int("CHUNK_OVERLAP", 80)

    # Graph behaviour
    retrieve_top_k: int = _int("RETRIEVE_TOP_K", 5)
    max_retrieve_loops: int = _int("MAX_RETRIEVE_LOOPS", 2)


settings = Settings()
