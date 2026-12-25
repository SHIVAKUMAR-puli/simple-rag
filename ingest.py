"""Chunk the crawled pages, embed them, and store them in Milvus (collection: ap_gov_portal).

Usage:
    python ingest.py            # drops and recreates the collection, then inserts everything
"""

import hashlib
import json
import time
from pathlib import Path

from pymilvus import DataType, MilvusClient

from embeddings import DIM, EMBED_MODEL, embed_documents

MILVUS_URI = "http://127.0.0.1:19531"  # host port mapped in docker-compose.yml
COLLECTION = "ap_gov_portal"
PAGES_FILE = Path("data/pages.jsonl")

CHUNK_SIZE = 800  # characters
CHUNK_OVERLAP = 120


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Greedily pack lines (long lines split at sentence ends) into ~size-char chunks.

    Each new chunk starts with the last ~`overlap` chars of the previous one, so a fact that
    straddles a boundary is still retrievable from either side.
    """
    units = []
    for line in text.split("\n"):
        while len(line) > size:
            cut = line.rfind(". ", 0, size) + 1 or line.rfind(" ", 0, size) or size
            units.append(line[:cut].strip())
            line = line[cut:].strip()
        if line.strip():
            units.append(line.strip())

    chunks, current, has_new = [], "", False
    for unit in units:
        if current and len(current) + len(unit) + 1 > size:
            chunks.append(current)
            tail = current[-overlap:]
            current, has_new = tail[tail.find(" ") + 1:], False  # don't start mid-word
        current = f"{current}\n{unit}" if current else unit
        has_new = True
    if has_new:
        chunks.append(current)
    return [c for c in chunks if len(c) > 30]


def embed_with_cache(texts: list[str], batch_size: int = 4) -> list[list[float]]:
    """Embed texts, appending each vector to a cache file so an interrupted run can resume.

    bge-m3 on this laptop's CPU takes ~2 s per chunk, so a full run is 15-30 minutes.
    """
    cache_file = Path(f"data/embeddings_{EMBED_MODEL.replace('/', '_')}.jsonl")
    cache = {}
    if cache_file.exists():
        for line in cache_file.open(encoding="utf-8"):
            rec = json.loads(line)
            cache[rec["sha1"]] = rec["vector"]
    keys = [hashlib.sha1(t.encode("utf-8")).hexdigest() for t in texts]
    todo = [(k, t) for k, t in dict(zip(keys, texts)).items() if k not in cache]
    print(f"Embedding with {EMBED_MODEL} ({DIM}-dim): {len(texts) - len(todo)} cached, {len(todo)} to do", flush=True)

    start = time.time()
    with cache_file.open("a", encoding="utf-8") as out:
        for i in range(0, len(todo), batch_size):
            batch = todo[i:i + batch_size]
            for (k, _), v in zip(batch, embed_documents([t for _, t in batch], batch_size=batch_size)):
                cache[k] = v
                out.write(json.dumps({"sha1": k, "vector": v}) + "\n")
            out.flush()
            done = min(i + batch_size, len(todo))
            eta = (time.time() - start) / done * (len(todo) - done)
            print(f"  {done}/{len(todo)} embedded, ~{eta / 60:.1f} min left", flush=True)
    return [cache[k] for k in keys]


def create_collection(client: MilvusClient) -> None:
    if client.has_collection(COLLECTION):
        client.drop_collection(COLLECTION)

    schema = MilvusClient.create_schema(auto_id=True, enable_dynamic_field=False)
    schema.add_field("id", DataType.INT64, is_primary=True)
    schema.add_field("url", DataType.VARCHAR, max_length=512)
    schema.add_field("route", DataType.VARCHAR, max_length=256)
    schema.add_field("section", DataType.VARCHAR, max_length=64)
    schema.add_field("title", DataType.VARCHAR, max_length=256)
    schema.add_field("chunk_index", DataType.INT32)
    schema.add_field("text", DataType.VARCHAR, max_length=4096)
    schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=DIM)

    index_params = client.prepare_index_params()
    index_params.add_index(
        field_name="embedding",
        index_type="HNSW",
        metric_type="COSINE",
        params={"M": 16, "efConstruction": 200},
    )
    client.create_collection(COLLECTION, schema=schema, index_params=index_params)


def main() -> None:
    pages = [json.loads(line) for line in PAGES_FILE.open(encoding="utf-8")]
    rows = []
    for page in pages:
        for i, chunk in enumerate(chunk_text(page["text"])):
            rows.append({
                "url": page["url"],
                "route": page["route"][:256],
                "section": page["section"][:64],
                "title": page["title"][:256],
                "chunk_index": i,
                "text": chunk[:4096],
            })
    print(f"{len(pages)} pages -> {len(rows)} chunks")

    # Prepend the title so a chunk like "Prola II ruled from A.D.1110..." still carries "Kakatiyas".
    inputs = [f"{r['title']}\n{r['text']}" for r in rows]
    vectors = embed_with_cache(inputs)
    for r, v in zip(rows, vectors):
        r["embedding"] = v

    client = MilvusClient(uri=MILVUS_URI)
    create_collection(client)
    for start in range(0, len(rows), 500):
        client.insert(COLLECTION, rows[start:start + 500])
    client.flush(COLLECTION)
    client.load_collection(COLLECTION)
    stats = client.get_collection_stats(COLLECTION)
    print(f"Inserted into '{COLLECTION}': {stats['row_count']} rows")


if __name__ == "__main__":
    main()
