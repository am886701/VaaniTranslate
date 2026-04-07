from functools import lru_cache
from pathlib import Path

import torch
from transformers import MBart50TokenizerFast, MBartForConditionalGeneration

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOCAL_MODEL_PATH = PROJECT_ROOT / "models" / "mbart_multilingual_model"
REMOTE_MODEL_ID = "facebook/mbart-large-50-many-to-many-mmt"


def get_model_source():
    if (LOCAL_MODEL_PATH / "model.safetensors").exists():
        return LOCAL_MODEL_PATH
    return REMOTE_MODEL_ID


@lru_cache(maxsize=1)
def load_model():
    model_source = get_model_source()
    tokenizer = MBart50TokenizerFast.from_pretrained(model_source)
    model = MBartForConditionalGeneration.from_pretrained(model_source)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()

    return tokenizer, model, device


def preprocess_input(text: str) -> str:
    text = text.strip()

    if not text:
        return text

    text = text[0].upper() + text[1:]

    if not text.endswith("."):
        text += "."

    return text


def translate(text: str, target_lang: str) -> str:
    tokenizer, model, device = load_model()
    text = preprocess_input(text)

    tokenizer.src_lang = "en_XX"

    encoded = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=128,
    ).to(device)

    with torch.inference_mode():
        generated_tokens = model.generate(
            **encoded,
            forced_bos_token_id=tokenizer.lang_code_to_id[target_lang],
            num_beams=5,
            max_length=128,
        )

    result = tokenizer.batch_decode(
        generated_tokens,
        skip_special_tokens=True,
    )

    return result[0]
