"""
qdrant_store.py

Embedding + vector storage layer. Keeps OpenAI and Qdrant client setup,
collection management, and upsert/search logic in one place, separate
from the MCP tool definitions in main.py and the PDF parsing logic in
pdf_parser.py -- each module has one job.
"""

import os
import uuid
from typing import Optional

from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIM = 1536
EMBED_BATCH_SIZE = 100  # stay comfortably under OpenAI's per-request limits

_qdrant_client: Optional[QdrantClient] = None
_openai_client: Optional[OpenAI] = None


def get_qdrant_client() -> QdrantClient:
    global _qdrant_client
    if _qdrant_client is None:
        host = os.environ.get("QDRANT_HOST", "localhost")
        port = int(os.environ.get("QDRANT_PORT", "6333"))
        _qdrant_client = QdrantClient(host=host, port=port)
    return _qdrant_client


def get_openai_client() -> OpenAI:
    global _openai_client
    if _openai_client is None:
        _openai_client = OpenAI()  # reads OPENAI_API_KEY from env
    return _openai_client


def ensure_collection(collection_name: str) -> None:
    """Create the collection if it doesn't exist yet. Safe to call
    on every ingest/search -- it's a no-op if already present."""
    client = get_qdrant_client()
    existing = [c.name for c in client.get_collections().collections]
    if collection_name not in existing:
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
        )


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Batch-embed a list of texts via OpenAI, chunked to stay under
    request size limits."""
    client = get_openai_client()
    all_embeddings: list[list[float]] = []
    for i in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[i:i + EMBED_BATCH_SIZE]
        response = client.embeddings.create(model=EMBEDDING_MODEL, input=batch)
        all_embeddings.extend(item.embedding for item in response.data)
    return all_embeddings


def chunk_point_id(source: str, page: int) -> str:
    """Deterministic UUID from source+page, so re-ingesting the same
    PDF updates existing points in place instead of creating duplicates."""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{source}:{page}"))


def upsert_chunks(chunks: list[dict], collection_name: str) -> int:
    """Embed and upsert a list of chunk dicts (as produced by
    pdf_parser.parse_recipe_pdf(...)[i].to_dict()). Returns count upserted."""
    if not chunks:
        return 0

    ensure_collection(collection_name)
    texts = [c["text"] for c in chunks]
    vectors = embed_texts(texts)

    points = [
        PointStruct(
            id=chunk_point_id(chunk["source"], chunk["page"]),
            vector=vector,
            payload=chunk,  # title, page, type, source, text -- all searchable/filterable metadata
        )
        for chunk, vector in zip(chunks, vectors)
    ]

    client = get_qdrant_client()
    client.upsert(collection_name=collection_name, points=points)
    return len(points)


def search_chunks(query: str, collection_name: str, limit: int = 5) -> list[dict]:
    """Embed the query and return the top-`limit` most similar chunks."""
    ensure_collection(collection_name)
    query_vector = embed_texts([query])[0]

    client = get_qdrant_client()
    response = client.query_points(
        collection_name=collection_name,
        query=query_vector,
        limit=limit,
    )
    results = response.points

    return [
        {
            "score": round(r.score, 4),
            "title": r.payload.get("title"),
            "type": r.payload.get("type"),
            "page": r.payload.get("page"),
            "source": r.payload.get("source"),
            "snippet": (r.payload.get("text", "") or "")[:300],
        }
        for r in results
    ]
