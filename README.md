# Project SENTINEL — Semantic Search with Gemini Embedding 2 & Qdrant (Docker)

Turns the **Project SENTINEL** unstructured fraud corpus (RBI/NPCI guidelines, playbooks, investigator notes, and chargeback narratives) into **3,072-dimensional semantic vectors** using **Gemini Embedding 2** via the Euron EURI gateway and indexes them in a **local Qdrant vector database running in Docker** for fast natural-language and payload-filtered search.

---

## 1. Chunking Strategy & Rationale

* **Document Cleaning:** Every SENTINEL synthetic document contains a repeated disclaimer banner (`SYNTHETIC TRAINING MATERIAL...`). We strip this boilerplate and normalize markdown headers/whitespace **before** chunking so unrelated documents do not share artificially inflated cosine similarity.
* **Chunk Size:** **`750 characters`** (~150–180 tokens)
* **Chunk Overlap:** **`120 characters`** (~16% overlap)
* **Why these values?**
  1. Cleaned SENTINEL documents average **~1,700 characters**. A `750`-character window cleanly breaks each document into **2–3 focused semantic chunks** (e.g., *Purpose/Context*, *Investigation Checklist*, and *Resolution/Outcome*), rather than diluting multiple sections into one noisy vector.
  2. Our splitter prefers paragraph (`\n\n`) and sentence (`. `) boundaries, while the **`120`-character overlap** ensures key fraud context (such as a device change or velocity threshold mentioned at the end of one section) is never severed across chunk boundaries.

---

## 2. Qdrant Collection & Payload Schema

* **Runtime:** Local Docker container (`qdrant/qdrant:latest`) on port `6333` (HTTP/Dashboard) and `6334` (gRPC) with persistent volume `qdrant_storage`.
* **Collection Name:** `sentinel_corpus_gemini2`
* **Vector Size:** `3072` (Gemini Embedding 2 default output dimensions)
* **Distance Metric:** `COSINE` (standard for high-dimensional semantic text embeddings)
* **Payload Index:** `KEYWORD` index on `document_type` for fast metadata-filtered vector search.
* **Point IDs:** Deterministic `UUIDv5(source_document, chunk_number)` so re-running ingestion is 100% idempotent with zero duplicate points.
* **Point Payload:**
  ```json
  {
    "source_document": "DOC_playbooks_0000001",
    "document_type": "playbooks",
    "chunk_number": 1,
    "total_chunks": 3,
    "title": "Internal teaching playbook 0001 on device change",
    "text": "..."
  }
  ```

---

## 3. Project Structure

```text
sentinel-qdrant-embeddings/
├── docker-compose.yml     # Runs Qdrant locally in Docker with persistent storage
├── src/
│   ├── qdrant_store.py    # Local Qdrant client, get_collections() health check, upsert & search
│   ├── corpus_prep.py     # Stratified >=200 doc loader, boilerplate cleaner & boundary-aware chunker
│   ├── embedder.py        # Gemini Embedding 2 client via EURI with 429 retry/backoff & local cache
│   └── search_demo.py     # 10 natural-language queries + 1 payload-filtered search
├── main.py                # End-to-end runner
├── requirements.txt       # Python dependencies
├── .env.example           # Secret-safe configuration template (never commit .env!)
├── .gitignore             # Excludes .env, caches, and raw data archives
├── README.md              # Setup guide and architecture rationale
└── Explanation.md         # YouTube walkthrough script
```

---

## 4. Setup & How to Run

### Step 1: Start Qdrant Locally via Docker
```bash
docker compose up -d
```
Verify the container is running (`docker ps`) and open the built-in **Qdrant Web Dashboard**:
* **Dashboard UI:** [http://localhost:6333/dashboard](http://localhost:6333/dashboard)
* **REST Endpoint:** `http://localhost:6333`

### Step 2: Install Python Dependencies
```bash
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Step 3: Configure `.env`
```bash
cp .env.example .env
```
Edit `.env` and set your **Euron EURI API Key** (`EURI_API_KEY`) and your preferred SENTINEL data source (`SUPABASE_DB_URL`, `SENTINEL_DATA_DIR`, or `SENTINEL_ZIP_PATH`). `QDRANT_URL` is already pre-configured to `http://localhost:6333`.

### Step 4: Run the End-to-End Pipeline
```bash
python main.py
```
*Note:  If a rate limit interrupts a run, re-running `python main.py` resumes instantly without re-embedding completed chunks.*

---

## 5. Searches Demonstrated (`src/search_demo.py`)

* **10 Natural-Language Searches:** Covers new-device large payments, odd-hour UPI transfers, electronics chargebacks, RBI compliance guidelines, failed-attempt velocity, device-sharing fraud rings, high-risk MCCs, new-account checks, audit documentation, and block-vs-review escalation—returning **Top 5 results with cosine scores**.
* **1 Payload-Filtered Search:** Runs `"what should an investigator check when a new device makes a large payment"` restricted strictly to `document_type == "playbooks"`.
