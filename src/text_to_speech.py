import tempfile

from gtts import gTTS


def text_to_speech(text: str, lang: str) -> str:
    tts = gTTS(text=text, lang=lang)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as temp_file:
        output_path = temp_file.name

    tts.save(output_path)
    return output_path
