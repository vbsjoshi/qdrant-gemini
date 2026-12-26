import os
import uuid
from typing import List, Dict, Any, Optional
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
    PayloadSchemaType,
)

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

VECTOR_DIM = 3072  # Gemini Embedding 2 default dimensions


def get_qdrant_client() -> QdrantClient:
    """
    Connects to local Qdrant running in Docker (default http://localhost:6333)
    and runs get_collections() as a health check.
    """
    url = os.getenv("QDRANT_URL", "http://localhost:6333").strip()
    api_key = os.getenv("QDRANT_API_KEY", "").strip() or None

    client = QdrantClient(url=url, api_key=api_key, timeout=60)

    # Requirement 1: Health check via get_collections()
    try:
        collections_resp = client.get_collections()
    except Exception as e:
        raise ConnectionError(
            f"❌ Could not reach Qdrant at '{url}'. "
            f"Make sure Docker is running (`docker compose up -d`). Error: {e}"
        )

    existing = [c.name for c in collections_resp.collections]
    print(f"✅ Qdrant Docker health check passed at '{url}'! Existing collections: {existing}")
    return client


def ensure_collection(client: QdrantClient, collection_name: str, recreate: bool = False) -> None:
    """
    Creates the Qdrant collection with 3072-dimensional Cosine vectors and adds
    a keyword payload index on `document_type` for fast filtered searches.
    """
    existing = [c.name for c in client.get_collections().collections]

    if recreate and collection_name in existing:
        print(f"♻️  Recreating collection '{collection_name}'...")
        client.delete_collection(collection_name=collection_name)
        existing.remove(collection_name)

    if collection_name not in existing:
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=VECTOR_DIM, distance=Distance.COSINE),
        )
        print(f"🏗️  Created Qdrant collection '{collection_name}' (size={VECTOR_DIM}, distance=COSINE)")
    else:
        print(f"📦 Using existing Qdrant collection '{collection_name}'")

    # Create KEYWORD payload index on `document_type` for fast filtered search
    client.create_payload_index(
        collection_name=collection_name,
        field_name="document_type",
        field_schema=PayloadSchemaType.KEYWORD,
    )
    print("🔑 Ensured KEYWORD payload index on 'document_type'")


def deterministic_point_id(source_document: str, chunk_number: int) -> str:
    """Generates a stable UUIDv5 per (source_document, chunk_number) so upserts are idempotent."""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"sentinel::{source_document}::chunk::{chunk_number}"))


def upsert_chunks(
    client: QdrantClient,
    collection_name: str,
    chunks: List[Dict[str, Any]],
    vectors: List[List[float]],
    batch_size: int = 64,
) -> int:
    """Upserts embedded chunks with structured payloads into local Qdrant in batches."""
    assert len(chunks) == len(vectors), "Mismatch between chunk count and vector count!"

    points = []
    for chunk, vec in zip(chunks, vectors):
        pid = deterministic_point_id(chunk["source_document"], chunk["chunk_number"])
        points.append(
            PointStruct(
                id=pid,
                vector=vec,
                payload={
                    "source_document": chunk["source_document"],
                    "document_type": chunk["document_type"],
                    "chunk_number": int(chunk["chunk_number"]),
                    "total_chunks": int(chunk["total_chunks"]),
                    "title": chunk["title"],
                    "text": chunk["text"],
                },
            )
        )

    total = len(points)
    for start in range(0, total, batch_size):
        batch = points[start : start + batch_size]
        client.upsert(collection_name=collection_name, points=batch, wait=True)
        print(f"   Upserted {min(start + batch_size, total):,} / {total:,} points")

    info = client.get_collection(collection_name=collection_name)
    print(f"✅ Collection '{collection_name}' now holds {info.points_count:,} points.")
    return info.points_count


def semantic_search(
    client: QdrantClient,
    collection_name: str,
    query_vector: List[float],
    top_k: int = 5,
    document_type_filter: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Runs cosine similarity search with optional payload filter on `document_type`."""
    q_filter = None
    if document_type_filter:
        q_filter = Filter(
            must=[
                FieldCondition(
                    key="document_type",
                    match=MatchValue(value=document_type_filter),
                )
            ]
        )

    response = client.query_points(
        collection_name=collection_name,
        query=query_vector,
        query_filter=q_filter,
        limit=top_k,
        with_payload=True,
    )

    results = []
    for hit in response.points:
        p = hit.payload or {}
        results.append({
            "score": round(float(hit.score), 4),
            "source_document": p.get("source_document"),
            "document_type": p.get("document_type"),
            "chunk_number": p.get("chunk_number"),
            "title": p.get("title"),
            "snippet": str(p.get("text", ""))[:180].replace("\n", " ") + "...",
        })
    return results
