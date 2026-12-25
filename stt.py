"""Speech-to-text with whisper-large-v3 on Groq."""

import os

from groq_client import get_client

STT_MODEL = "whisper-large-v3"  # override with STT_MODEL in .env (e.g. whisper-large-v3-turbo)


def transcribe(audio: bytes, filename: str = "speech.webm") -> str:
    """Transcribe audio bytes (flac/mp3/mp4/m4a/ogg/wav/webm) to text."""
    client = get_client()
    out = client.audio.transcriptions.create(
        file=(filename, audio),
        model=os.environ.get("STT_MODEL", STT_MODEL),
        response_format="json",
        language="en",
        temperature=0.0,
    )
    return out.text.strip()


if __name__ == "__main__":
    import sys
    from pathlib import Path

    p = Path(sys.argv[1])
    print(transcribe(p.read_bytes(), p.name))
