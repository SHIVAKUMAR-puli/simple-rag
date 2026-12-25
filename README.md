# simple_rag — AP State Portal → Milvus

Crawls https://ap.gov.in/#/ , chunks + embeds the text, and stores it in Milvus (browse it in Attu).

| Service | URL |
|---|---|
| Milvus gRPC | `127.0.0.1:19531` |
| Milvus health | http://127.0.0.1:9092/healthz |
| Attu UI | http://127.0.0.1:8002 (Milvus address: `standalone:19530`, no auth) |
| MinIO console | http://127.0.0.1:9011 (minioadmin / minioadmin) |

Ports differ from the Milvus defaults (19530/9091/8000) because another Milvus stack
(`C:\wss_clone`) already uses them on this machine.

## Run

```powershell
docker compose up -d                       # Milvus + etcd + MinIO + Attu
python -m venv .venv; .venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m playwright install chromium

.venv\Scripts\python crawler.py            # -> data/pages.jsonl
.venv\Scripts\python ingest.py             # -> Milvus collection ap_gov_portal (drops & recreates)
.venv\Scripts\python search.py "Who was the greatest Kakatiya ruler?"
```

## Pipeline

1. **crawler.py** — the portal is an Angular SPA (empty HTML shell, content loaded from
   `www.ap.gov.in/api/api/...`), so each `#/route` is rendered in headless Chromium via Playwright.
   BFS over same-site hash routes; keeps only the page body (drops shared menu/footer), un-hides
   collapsed accordions, dedupes identical pages, 3 workers with a 0.5 s pause.
2. **ingest.py** — ~800-char chunks with 120-char overlap; embeds `title + chunk` with
   **BAAI/bge-m3** dense vectors (1024-dim) via [embeddings.py](embeddings.py); HNSW index, COSINE metric.
   bge-m3 runs from its official ONNX export through FastEmbed/ONNX Runtime, because PyTorch is
   blocked by this PC's Application Control policy. The ~2.3 GB model is downloaded once into `models/`.
3. **search.py** — embeds the question and returns top-k chunks with title/URL.

Collection schema: `id (INT64, auto) | url | route | section | title | chunk_index | text | embedding (FLOAT_VECTOR 1024)`.

## Voice UI (Groq)

Speak a question → Whisper transcribes → Milvus search → LLM answer → spoken back.

| Step | Model (Groq) |
|---|---|
| Speech-to-text | `whisper-large-v3` |
| Answer | `openai/gpt-oss-20b` |
| Text-to-speech | `canopylabs/orpheus-v1-english` (accept the model terms once in the Groq console) |

```powershell
copy .env.example .env                     # then set GROQ_API_KEY=gsk_...
.venv\Scripts\python -m uvicorn app:app --port 8010
# open http://127.0.0.1:8010
```

Optional `.env` overrides: `STT_MODEL`, `LLM_MODEL`, `TTS_MODEL`, `TTS_VOICE`.
