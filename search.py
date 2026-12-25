"""Semantic search over the ap_gov_portal collection.

Usage:
    python search.py "Who founded the Kakatiya dynasty?"
"""

import sys

from pymilvus import MilvusClient

from embeddings import embed_query
from ingest import COLLECTION, MILVUS_URI


def search(query: str, top_k: int = 5) -> list[dict]:
    vector = embed_query(query)
    client = MilvusClient(uri=MILVUS_URI)
    hits = client.search(
        COLLECTION,
        data=[vector],
        limit=top_k,
        search_params={"metric_type": "COSINE", "params": {"ef": 64}},
        output_fields=["title", "url", "text"],
    )[0]
    return [{"score": h["distance"], **h["entity"]} for h in hits]


if __name__ == "__main__":
    query = " ".join(sys.argv[1:]) or "What is the capital of Andhra Pradesh?"
    print(f"Query: {query}\n")
    for i, hit in enumerate(search(query), 1):
        snippet = hit["text"].replace("\n", " ")[:300]
        print(f"{i}. [{hit['score']:.3f}] {hit['title']}  ({hit['url']})\n   {snippet}\n")
