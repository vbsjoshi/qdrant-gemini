import io
import os
import re
import zipfile
from pathlib import Path
from typing import List, Dict, Any
import pandas as pd

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Chunking hyperparameters (justified in README.md and Explanation.md)
CHUNK_SIZE = 750       # characters (~150-180 tokens: cohesive paragraph/section granularity)
CHUNK_OVERLAP = 120    # characters (~16% overlap: preserves context across boundaries)

# Repeated synthetic disclaimer banner present in every corpus doc;
# stripping it prevents artificial cosine-similarity inflation across unrelated documents.
BOILERPLATE_PATTERN = re.compile(
    r"SYNTHETIC TRAINING MATERIAL\.[^\n]*",
    flags=re.IGNORECASE,
)


def clean_document_text(raw_text: str) -> str:
    """Cleans markdown noise, synthetic boilerplate banners, and irregular whitespace."""
    if not isinstance(raw_text, str):
        return ""
    text = BOILERPLATE_PATTERN.sub("", raw_text)
    text = re.sub(r"^#{1,6}\s*", "", text, flags=re.MULTILINE)  # Strip markdown headings
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def split_into_chunks(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """
    Splits cleaned text into overlapping chunks respecting paragraph and sentence boundaries.
    """
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks: List[str] = []
    start = 0
    n = len(text)

    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            # Prefer breaking on paragraph, newline, or sentence end inside the second half of the chunk
            window = text[start:end]
            break_pos = -1
            for sep in ["\n\n", ". ", "\n", " "]:
                idx = window.rfind(sep)
                if idx >= chunk_size // 2:
                    break_pos = start + idx + len(sep)
                    break
            if break_pos > start:
                end = break_pos

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= n:
            break
        start = max(end - overlap, start + 1)

    return chunks


def _load_documents_df() -> pd.DataFrame:
    """Loads the `documents` table (train split only) from Supabase, local data dir, or ZIP."""
    supabase_url = os.getenv("SUPABASE_DB_URL", "").strip()
    data_dir = Path(os.getenv("SENTINEL_DATA_DIR", "./data").strip())
    zip_path = Path(os.getenv("SENTINEL_ZIP_PATH", "./supabase_db_kit.zip").strip())

    if supabase_url:
        import psycopg2
        print("📡 Loading SENTINEL documents (train split) from Supabase Postgres...")
        conn = psycopg2.connect(supabase_url)
        df = pd.read_sql(
            "SELECT document_id, kind, title, content, split FROM public.documents WHERE split = 'train';",
            conn,
        )
        conn.close()
        return df

    if (data_dir / "tables" / "documents").exists():
        print(f"📂 Loading SENTINEL documents (train split) from {data_dir.resolve()}...")
        files = sorted((data_dir / "tables" / "documents" / "train").rglob("*.csv.gz"))
        if not files:
            files = sorted((data_dir / "tables" / "documents" / "train").rglob("*.csv"))
        return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)

    if zip_path.exists():
        print(f"📦 Loading SENTINEL documents (train split) from {zip_path.resolve()}...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            matching = sorted(
                n for n in zf.namelist()
                if "/tables/documents/train/" in n and (n.endswith(".csv.gz") or n.endswith(".csv"))
            )
            dfs = []
            for name in matching:
                with zf.open(name) as f:
                    comp = "gzip" if name.endswith(".csv.gz") else None
                    dfs.append(pd.read_csv(io.BytesIO(f.read()), compression=comp))
            return pd.concat(dfs, ignore_index=True)

    raise FileNotFoundError(
        "No SENTINEL documents source found! Set SUPABASE_DB_URL, SENTINEL_DATA_DIR, or SENTINEL_ZIP_PATH in .env."
    )


def sample_clean_and_chunk_corpus(num_documents: int = 220) -> List[Dict[str, Any]]:
    """
    Selects a stratified sample of >= 200 documents covering all SENTINEL corpus types
    (guidelines, rba_guides, regulatory_exercises, playbooks, investigator_notes, chargeback_narratives),
    cleans them, and splits them into overlapping chunks.
    """
    df = _load_documents_df()
    df = df.dropna(subset=["content"]).drop_duplicates(subset=["document_id"]).reset_index(drop=True)

    # Stratified sampling so every corpus category is well-represented
    # Include all small reference docs (guidelines, rba_guides) first, then distribute evenly
    small_kinds = ["guidelines", "rba_guides"]
    major_kinds = ["regulatory_exercises", "playbooks", "investigator_notes", "chargeback_narratives"]

    selected_parts = []
    for k in small_kinds:
        sub = df[df["kind"] == k]
        if len(sub) > 0:
            selected_parts.append(sub)

    remaining_needed = max(num_documents - sum(len(p) for p in selected_parts), 0)
    per_major = max(remaining_needed // len(major_kinds), 1)

    for idx, k in enumerate(major_kinds):
        sub = df[df["kind"] == k].sort_values("document_id")
        take = per_major + (remaining_needed % len(major_kinds) if idx == 0 else 0)
        selected_parts.append(sub.head(take))

    sampled_df = pd.concat(selected_parts, ignore_index=True)

    print(f"\n📚 Sampled {len(sampled_df)} SENTINEL documents (stratified across document types):")
    for kind, cnt in sampled_df["kind"].value_counts().items():
        print(f"   • {kind:<24}: {cnt:>4} docs")

    all_chunks: List[Dict[str, Any]] = []
    for row in sampled_df.itertuples(index=False):
        cleaned = clean_document_text(str(row.content))
        pieces = split_into_chunks(cleaned, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)
        total_c = len(pieces)
        for idx, piece in enumerate(pieces, start=1):
            all_chunks.append({
                "source_document": str(row.document_id),
                "document_type": str(row.kind),
                "title": str(row.title),
                "chunk_number": idx,
                "total_chunks": total_c,
                "text": piece,
            })

    avg_len = sum(len(c["text"]) for c in all_chunks) / max(len(all_chunks), 1)
    print(
        f"✂️  Produced {len(all_chunks):,} chunks (chunk_size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP}, avg_len={avg_len:.0f} chars)"
    )
    return all_chunks
