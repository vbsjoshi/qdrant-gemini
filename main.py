import os
import time
from src.qdrant_store import get_qdrant_client, ensure_collection, upsert_chunks
from src.corpus_prep import sample_clean_and_chunk_corpus
from src.embedder import EuriGeminiEmbedder
from src.search_demo import run_search_suite

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


def main():
    print("🚀 Starting Project SENTINEL — Gemini Embedding 2 + Qdrant Vector Search Pipeline\n")

    collection_name = os.getenv("QDRANT_COLLECTION_NAME", "sentinel_corpus_gemini2").strip()
    num_docs = int(os.getenv("NUM_DOCUMENTS", "220"))

    # Step 1: Connect to Qdrant Cloud & run get_collections() health check
    qdrant = get_qdrant_client()

    # Step 2: Load >= 200 SENTINEL documents, clean boilerplate, and split into chunks
    chunks = sample_clean_and_chunk_corpus(num_documents=num_docs)

    # Step 3: Embed every chunk with Gemini Embedding 2 (3072 dims) via EURI Gateway
    embedder = EuriGeminiEmbedder()
    texts = [ch["text"] for ch in chunks]
    vectors = []
    for start in range(0, len(texts), embedder.batch_size):
        batch = texts[start : start + embedder.batch_size]
        vectors.extend(embedder.embed_batch(batch))
        if start + embedder.batch_size < len(texts) and embedder.sleep_seconds > 0:
            time.sleep(embedder.sleep_seconds)

    # Step 4: Create Qdrant collection (3072 dims, Cosine) + payload index & upsert points
    ensure_collection(qdrant, collection_name=collection_name, recreate=False)
    upsert_chunks(qdrant, collection_name=collection_name, chunks=chunks, vectors=vectors)

    # Step 5: Run 10 natural-language searches + 1 payload-filtered search
    run_search_suite(qdrant, collection_name=collection_name, embedder=embedder)

    print("\n✅ Project SENTINEL Vector Search Pipeline completed successfully!")


if __name__ == "__main__":
    main()
