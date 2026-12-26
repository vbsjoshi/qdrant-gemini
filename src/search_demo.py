import json
from pathlib import Path
from typing import List, Dict, Any
from src.qdrant_store import semantic_search


TEN_NATURAL_LANGUAGE_QUERIES: List[str] = [
    "what should an investigator check when a new device makes a large payment",
    "how to handle a suspicious UPI payment made late at night from a new city",
    "what evidence is required when reviewing a chargeback dispute for electronics",
    "RBI guidelines and compliance rules for digital payment fraud reporting",
    "steps to investigate multiple failed payment attempts before a successful transaction",
    "how to detect a fraud ring where multiple customers share the same device",
    "what triggers high risk merchant category alerts in gaming and gift cards",
    "playbook procedure for reviewing a brand new account making a high value transfer",
    "how should investigators document their case notes and evidence for audit",
    "when should a suspicious payment be escalated to manual review versus blocked",
]


def run_search_suite(
    client,
    collection_name: str,
    embedder,
    output_path: str = "outputs/search_results.json",
) -> Dict[str, Any]:
    """
    Runs 10 natural-language semantic searches (Top-5 results with scores)
    plus 1 payload-filtered search (`document_type == 'playbooks'`).
    """
    print("\n" + "=" * 78)
    print("🔍 STEP 5A: 10 NATURAL-LANGUAGE SEMANTIC SEARCHES (TOP 5 RESULTS EACH)")
    print("=" * 78)

    all_results: Dict[str, Any] = {"unfiltered_searches": [], "filtered_search": {}}

    for idx, query in enumerate(TEN_NATURAL_LANGUAGE_QUERIES, start=1):
        print(f"\n[{idx}/10] Query: \"{query}\"")
        q_vec = embedder.embed_single(query)
        hits = semantic_search(client, collection_name, q_vec, top_k=5)

        for rank, h in enumerate(hits, start=1):
            print(
                f"   #{rank} | Score: {h['score']:.4f} | Type: {h['document_type']:<21} | "
                f"Doc: {h['source_document']} (Chunk {h['chunk_number']})"
            )
            print(f"       ↳ {h['snippet']}")

        all_results["unfiltered_searches"].append({
            "query_number": idx,
            "query": query,
            "top_5_results": hits,
        })

    # Payload-Filtered Search
    print("\n" + "=" * 78)
    print("🎯 STEP 5B: PAYLOAD-FILTERED SEARCH (document_type == 'playbooks')")
    print("=" * 78)

    filtered_query = "what should an investigator check when a new device makes a large payment"
    filter_type = "playbooks"
    print(f"Query : \"{filtered_query}\"")
    print(f"Filter: document_type == '{filter_type}'\n")

    q_vec = embedder.embed_single(filtered_query)
    filtered_hits = semantic_search(
        client,
        collection_name,
        q_vec,
        top_k=5,
        document_type_filter=filter_type,
    )

    for rank, h in enumerate(filtered_hits, start=1):
        print(
            f"   #{rank} | Score: {h['score']:.4f} | Type: {h['document_type']:<21} | "
            f"Doc: {h['source_document']} (Chunk {h['chunk_number']})"
        )
        print(f"       ↳ {h['snippet']}")

    all_results["filtered_search"] = {
        "query": filtered_query,
        "filter": {"document_type": filter_type},
        "top_5_results": filtered_hits,
    }

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n💾 Saved all search outputs to '{output_path}'")
    return all_results
