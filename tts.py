"""Text-to-speech with Orpheus (English) on Groq.

The API accepts at most 200 characters per request, so long text is split into
sentence-sized chunks and the returned WAV files are joined into one.
"""

import io
import os
import re
import wave

from groq_client import get_client

TTS_MODEL = "canopylabs/orpheus-v1-english"
TTS_VOICE = "troy"  # override with TTS_VOICE in .env (e.g. autumn, diana, hannah, austin, daniel)
CHUNK = 190
MAX_CHARS = 700


def _chunks(text: str) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text)
    out, cur = [], ""
    for s in sentences:
        while len(s) > CHUNK:  # very long sentence: cut at a space
            cut = s.rfind(" ", 0, CHUNK)
            cut = cut if cut > 0 else CHUNK
            if cur:
                out.append(cur)
                cur = ""
            out.append(s[:cut])
            s = s[cut:].strip()
        if cur and len(cur) + 1 + len(s) > CHUNK:
            out.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        out.append(cur)
    return out


def _join_wavs(parts: list[bytes]) -> bytes:
    if len(parts) == 1:
        return parts[0]
    buf = io.BytesIO()
    with wave.open(buf, "wb") as dst:
        for i, p in enumerate(parts):
            with wave.open(io.BytesIO(p), "rb") as src:
                if i == 0:
                    dst.setparams(src.getparams())
                dst.writeframes(src.readframes(src.getnframes()))
    return buf.getvalue()


def synthesize(text: str) -> bytes:
    """Return WAV bytes for the given English text."""
    client = get_client()
    text = " ".join(text.split())[:MAX_CHARS]
    if not text:
        raise ValueError("Empty text")
    parts = []
    for chunk in _chunks(text):
        resp = client.audio.speech.create(
            model=os.environ.get("TTS_MODEL", TTS_MODEL),
            voice=os.environ.get("TTS_VOICE", TTS_VOICE),
            input=chunk,
            response_format="wav",
        )
        parts.append(resp.read())
    return _join_wavs(parts)


if __name__ == "__main__":
    import sys

    out = synthesize(" ".join(sys.argv[1:]) or "Hello from Andhra Pradesh.")
    open("tts_out.wav", "wb").write(out)
    print(f"wrote tts_out.wav ({len(out)} bytes)")
