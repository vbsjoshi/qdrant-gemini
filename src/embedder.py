import os
import re
import time
from typing import List, Dict, Any
import requests

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


class EuriGeminiEmbedder:
    """
    Client for Gemini Embedding 2 (3072 dims) via Euron EURI Gateway.
    Includes robust 429 rate-limit parsing (`retry in Xs`), exponential backoff,
    and batch processing.
    """

    def __init__(self):
        self.api_url = os.getenv(
            "EURI_EMBEDDINGS_URL", "https://api.euron.one/api/v1/euri/embeddings"
        ).strip()
        self.api_key = os.getenv("EURI_API_KEY", "").strip()
        self.model = os.getenv("EMBEDDING_MODEL", "gemini-embedding-2").strip()
        self.batch_size = int(os.getenv("EMBEDDING_BATCH_SIZE", "16"))
        self.sleep_seconds = float(os.getenv("EMBEDDING_SLEEP_SECONDS", "2.0"))

        if not self.api_key or "your_euri" in self.api_key:
            raise ValueError(
                "Missing EURI_API_KEY! Copy .env.example to .env and paste your Euron EURI API key."
            )

        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def embed_batch(self, texts: List[str], max_retries: int = 10) -> List[List[float]]:
        """Embeds a batch of strings with 429 quota/rate-limit retry handling."""
        if not texts or not all(isinstance(t, str) and t.strip() for t in texts):
            raise ValueError("embed_batch expects a non-empty list of non-empty strings.")
        
        payload = {"model": self.model, "input": texts}

        for attempt in range(1, max_retries + 1):
            try:
                resp = requests.post(
                    self.api_url,
                    headers=self.headers,
                    json=payload,
                    timeout=120,
                )
                if resp.status_code == 429:
                    error_text = resp.text
                    match = re.search(r"retry in ([\d.]+)s", error_text, re.IGNORECASE)
                    wait = float(match.group(1)) + 3.0 if match else min(60.0, 10.0 * attempt)
                    print(f"   ⏳ Rate limit (429) hit on attempt {attempt}/{max_retries}. Waiting {wait:.1f}s...")
                    time.sleep(wait)
                    continue

                resp.raise_for_status()
                data = resp.json()
                vectors = [item["embedding"] for item in data["data"]]

                if len(vectors) != len(texts):
                    raise RuntimeError(f"Expected {len(texts)} vectors, got {len(vectors)}")

                dims = len(vectors[0])
                tokens = data.get("usage", {}).get("total_tokens", "N/A")
                print(f"   ✅ Embedded batch of {len(vectors)} | dims={dims} | tokens={tokens}")
                return vectors

            except requests.exceptions.HTTPError as e:
                error_str = f"{e} {getattr(e.response, 'text', '')}"
                if "429" in error_str or "quota" in error_str.lower():
                    match = re.search(r"retry in ([\d.]+)s", error_str, re.IGNORECASE)
                    wait = float(match.group(1)) + 3.0 if match else 60.0
                    print(f"   ⏳ Rate limit exceeded ({attempt}/{max_retries}). Waiting {wait:.1f}s...")
                    time.sleep(wait)
                elif getattr(e.response, "status_code", 0) in {500, 502, 503, 504}:
                    wait = 5.0 * attempt
                    print(f"   ⚠️  Transient server error ({e.response.status_code}). Retrying in {wait:.1f}s...")
                    time.sleep(wait)
                else:
                    print(f"   ❌ Permanent HTTP error: {error_str}")
                    raise
            except requests.exceptions.RequestException as e:
                wait = 5.0 * attempt
                print(f"   ⚠️  Network error: {e}. Retrying in {wait:.1f}s...")
                time.sleep(wait)

        raise RuntimeError(f"Failed to embed batch after {max_retries} retries.")

    def embed_single(self, text: str) -> List[float]:
        """Convenience helper for embedding a single search query."""
        return self.embed_batch([text])[0]

    def embed_chunks(self, chunks: List[Dict[str, Any]]) -> List[List[float]]:
        """Embeds all chunks in batches without using a local cache file."""
        if not chunks:
            return []

        print(
            f"🚀 Embedding {len(chunks):,} chunks using '{self.model}' "
            f"(batch_size={self.batch_size})..."
        )
        embeddings: List[List[float]] = []

        for start in range(0, len(chunks), self.batch_size):
            batch_chunks = chunks[start : start + self.batch_size]
            batch_texts = [ch["text"] for ch in batch_chunks]
            batch_vecs = self.embed_batch(batch_texts)
            embeddings.extend(batch_vecs)

            if start + self.batch_size < len(chunks):
                time.sleep(self.sleep_seconds)

        return embeddings