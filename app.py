"""Web UI: record speech -> Whisper STT -> RAG search.

Run:  python -m uvicorn app:app --port 8010
Open: http://127.0.0.1:8010
"""

from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

from stt import transcribe
from tts import synthesize
from llm import answer

app = FastAPI(title="simple_rag voice")
STATIC = Path(__file__).parent / "static"


def _search(query: str, top_k: int = 5) -> list[dict]:
    from search import search  # lazy: loads the 2.3 GB embedding model on first use

    return search(query, top_k)


class Speak(BaseModel):
    text: str


class Ask(BaseModel):
    query: str
    top_k: int = 5


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.post("/api/stt")
async def api_stt(audio: UploadFile = File(...)):
    data = await audio.read()
    if not data:
        raise HTTPException(400, "Empty audio")
    try:
        return {"text": transcribe(data, audio.filename or "speech.webm")}
    except RuntimeError as e:
        raise HTTPException(500, str(e))
    except Exception as e:
        raise HTTPException(502, f"STT failed: {e}")


@app.post("/api/ask")
def api_ask(body: Ask):
    if not body.query.strip():
        raise HTTPException(400, "Empty query")
    try:
        hits = _search(body.query, body.top_k)
    except Exception as e:
        raise HTTPException(502, f"Search failed: {e}")
    out = {"query": body.query, "hits": hits, "answer": None, "answer_error": None}
    try:
        out["answer"] = answer(body.query, hits)
    except Exception as e:  # search results are still useful without an answer
        out["answer_error"] = str(e)
    return out


@app.post("/api/tts")
def api_tts(body: Speak):
    if not body.text.strip():
        raise HTTPException(400, "Empty text")
    try:
        audio = synthesize(body.text)
    except RuntimeError as e:
        raise HTTPException(500, str(e))
    except Exception as e:
        raise HTTPException(502, f"TTS failed: {e}")
    return Response(audio, media_type="audio/wav")
