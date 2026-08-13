"""
One place that builds the external clients (Groq, Pinecone) and the
embedding function. Everything else imports functions from here instead of
talking to the SDKs directly, so swapping a provider later only touches this
file.

Embeddings use Pinecone's own hosted inference (llama-text-embed-v2) instead
of OpenAI, so the only accounts you need are Pinecone + Groq. This is free on
Pinecone's Starter plan (5M tokens/month for hosted embedding models as of
Oct 2025 pricing) - see https://docs.pinecone.io/models/llama-text-embed-v2.
"""
from functools import lru_cache

from groq import Groq
from pinecone import Pinecone, ServerlessSpec

from app.config import settings


@lru_cache
def get_groq_client() -> Groq:
    return Groq(api_key=settings.groq_api_key)


@lru_cache
def get_pinecone_client() -> Pinecone:
    return Pinecone(api_key=settings.pinecone_api_key)


def ensure_index_exists() -> None:
    """Create the Pinecone index if it doesn't exist yet. Safe to call every
    startup — has_index() makes this idempotent."""
    pc = get_pinecone_client()
    if not pc.has_index(settings.pinecone_index_name):
        pc.create_index(
            name=settings.pinecone_index_name,
            dimension=settings.embedding_dimension,
            metric="cosine",
            spec=ServerlessSpec(cloud=settings.pinecone_cloud, region=settings.pinecone_region),
        )


def get_index():
    return get_pinecone_client().Index(settings.pinecone_index_name)


def embed_texts(texts: list[str], input_type: str = "passage") -> list[list[float]]:
    """Embed a batch of strings with Pinecone's hosted embedding model.
    Returns one vector per input, same order.

    input_type matters for retrieval quality: use "passage" when embedding
    corpus chunks at ingest time and "query" when embedding the user's
    question at retrieve time - the model was trained asymmetrically, so
    matching this to the call site helps recall.
    """
    if not texts:
        return []
    pc = get_pinecone_client()
    result = pc.inference.embed(
        model=settings.embedding_model,
        inputs=texts,
        parameters={"input_type": input_type, "truncate": "END"},
    )
    return [item["values"] for item in result]
