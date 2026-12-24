"""Compare the sounds in each word with its dictionary pronunciation."""
import io
import json
import re

import cmudict
import streamlit as st
import torch
from faster_whisper.audio import decode_audio
from huggingface_hub import hf_hub_download
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

MODEL = "facebook/wav2vec2-lv-60-espeak-cv-ft"
PASS_MARK = 0.45  # tune this using teachers' judgements

ARPA = dict(zip(
    "AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY P R "
    "S SH T TH UH UW V W Y Z ZH".split(),
    "ɑ æ ʌ ɔ aʊ aɪ b tʃ d ð ɛ ɜ eɪ f g h ɪ i dʒ k l m n ŋ oʊ ɔɪ p r "
    "s ʃ t θ ʊ u v w j z ʒ".split()))

# Treated as the same sound, so that accent is not marked as an error
SAME = [("oʊ", "o"), ("əʊ", "o"), ("eɪ", "e"), ("ɚ", "ə"), ("ɝ", "ə"), ("ɜ", "ə"),
        ("ʌ", "ə"), ("ɐ", "ə"), ("ᵻ", "i"), ("ɪ", "i"), ("ʊ", "u"), ("ɒ", "ɑ"),
        ("ɔ", "ɑ"), ("ɾ", "t"), ("ʈ", "t"), ("ɖ", "d"), ("θ", "t"), ("ð", "d"),
        ("ɹ", "r"), ("ɻ", "r"), ("w", "v"), ("ʋ", "v"), ("ɡ", "g")]


def canon(ipa):
    ipa = re.sub("[ːˈˌʰ\u032a ]", "", ipa)
    for a, b in SAME:
        ipa = ipa.replace(a, b)
    return ipa


def similarity(a, b):
    """1.0 means identical; based on edit distance."""
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(prev + (x != y), row[j] + 1, row[j-1] + 1)
    return max(0.0, 1 - row[-1] / max(len(a), len(b), 1))


@st.cache_resource
def load():
    with open(hf_hub_download(MODEL, "vocab.json"), encoding="utf-8") as f:
        vocab = {i: t for t, i in json.load(f).items()}
    return (Wav2Vec2FeatureExtractor.from_pretrained(MODEL),
            Wav2Vec2ForCTC.from_pretrained(MODEL).eval(), vocab,
            cmudict.dict())


def check_sounds(data, words):
    """Adds 'sound' (0-100) to words and flags poorly pronounced ones."""
    extractor, model, vocab, dictionary = load()
    audio = decode_audio(io.BytesIO(data), sampling_rate=16000)
    inputs = extractor(audio, sampling_rate=16000, return_tensors="pt")
    with torch.no_grad():
        ids = model(inputs.input_values).logits[0].argmax(-1).tolist()
    per_second = len(ids) / (len(audio) / 16000)

    for w in words:
        key = re.sub(r"[^a-z']", "", w["word"].lower().replace("’", "'"))
        if w["status"] not in ("correct", "unclear") or key not in dictionary:
            continue
        first = max(0, int((w["start"] - 0.04) * per_second))
        last = int((w["end"] + 0.04) * per_second) + 1
        heard, previous = "", None
        for i in ids[first:last]:
            if i != previous and not vocab[i].startswith("<"):
                heard += vocab[i]
            previous = i
        best = max(
            similarity(canon("".join(ARPA[p.rstrip("012")] for p in option)), canon(heard))
            for option in dictionary[key])
        w["sound"] = round(100 * best)
        w["status"] = "correct" if best >= PASS_MARK or len(key) <= 3 else "unclear"
        w["heard"] += f" /{heard}/"
