from datetime import datetime
from pathlib import Path
import sys

import pandas as pd
import streamlit as st
from streamlit_mic_recorder import mic_recorder

PROJECT_ROOT = Path(__file__).resolve().parent.parent
HISTORY_DIR = PROJECT_ROOT / "history"
HISTORY_PATH = HISTORY_DIR / "translations.csv"
CSV_COLUMNS = [
    "ID",
    "Timestamp",
    "Input Type",
    "Output Type",
    "Input Text",
    "Output Text",
    "Language",
]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.speech_to_text import speech_to_text
from src.text_to_speech import text_to_speech
from src.translate import translate


st.set_page_config(
    page_title="Multilingual Translator",
    page_icon="M",
    layout="wide",
)

st.title("Multilingual Neural Machine Translation")
st.caption("Text | Speech | Multilingual Translation")


def ensure_history_file() -> None:
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    if not HISTORY_PATH.exists():
        pd.DataFrame(columns=CSV_COLUMNS).to_csv(
            HISTORY_PATH,
            index=False,
            encoding="utf-8-sig",
        )


def load_history() -> pd.DataFrame:
    ensure_history_file()
    return pd.read_csv(HISTORY_PATH, encoding="utf-8-sig")


def save_history(df: pd.DataFrame) -> None:
    df.to_csv(HISTORY_PATH, index=False, encoding="utf-8-sig")


ensure_history_file()

input_type = st.radio("Input Type", ["Text", "Speech"])
output_type = st.radio("Output Type", ["Text", "Speech"])

language = st.selectbox(
    "Target Language",
    ["Hindi", "Tamil", "Bengali", "Marathi"],
)

lang_codes = {
    "Hindi": "hi_IN",
    "Tamil": "ta_IN",
    "Bengali": "bn_IN",
    "Marathi": "mr_IN",
}

tts_codes = {
    "Hindi": "hi",
    "Tamil": "ta",
    "Bengali": "bn",
    "Marathi": "mr",
}

col1, col2 = st.columns(2)
text = ""

with col1:
    st.subheader("Input")

    if input_type == "Text":
        text = st.text_area("Enter English text")
    else:
        audio = mic_recorder(
            start_prompt="Start Recording",
            stop_prompt="Stop Recording",
            just_once=True,
        )

        if audio:
            audio_bytes = audio["bytes"]
            with st.spinner("Transcribing speech..."):
                text = speech_to_text(audio_bytes)
            st.success(f"Recognized speech: {text}")

with col2:
    st.subheader("Output")

    if st.button("Translate", type="primary"):
        if not text.strip():
            st.warning("No input detected.")
        else:
            with st.spinner("Translating..."):
                translated = translate(text, lang_codes[language])

            st.success(translated)

            if output_type == "Speech":
                with st.spinner("Generating speech..."):
                    audio_file = text_to_speech(translated, tts_codes[language])
                st.audio(audio_file)

            history_df = load_history()
            new_row = pd.DataFrame(
                [
                    {
                        "ID": len(history_df) + 1,
                        "Timestamp": datetime.now(),
                        "Input Type": input_type,
                        "Output Type": output_type,
                        "Input Text": text,
                        "Output Text": translated,
                        "Language": language,
                    }
                ]
            )
            save_history(pd.concat([history_df, new_row], ignore_index=True))

st.divider()
st.subheader("Translation History")

history_df = load_history()
history_col1, history_col2 = st.columns(2)

if not history_df.empty:
    st.dataframe(history_df, width="stretch")

    with history_col1:
        st.download_button(
            "Download History",
            history_df.to_csv(index=False).encode("utf-8-sig"),
            "translation_history.csv",
            "text/csv",
        )

    with history_col2:
        if st.button("Clear History"):
            save_history(pd.DataFrame(columns=CSV_COLUMNS))
            st.success("History cleared.")
            st.rerun()
else:
    st.info("No translations yet.")
