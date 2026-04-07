from functools import lru_cache
from pathlib import Path
import tempfile

import whisper


@lru_cache(maxsize=1)
def load_model():
    return whisper.load_model("base")


def speech_to_text(audio_bytes: bytes) -> str:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp_file:
        temp_file.write(audio_bytes)
        audio_path = Path(temp_file.name)

    try:
        result = load_model().transcribe(str(audio_path))
        return result["text"].strip()
    finally:
        audio_path.unlink(missing_ok=True)
