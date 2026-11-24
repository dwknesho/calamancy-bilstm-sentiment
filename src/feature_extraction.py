# Loads the pretrained fastText vectors (cc.tl.300.bin, Tagalog).
import os

import fasttext
import fasttext.util
import numpy as np

_MODEL_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "fasttext")


# loads the fastText model of a language, downloading it the first time
def load_fasttext_model(lang: str = "tl"):
    bin_path = os.path.join(_MODEL_CACHE_DIR, f"cc.{lang}.300.bin")
    if not os.path.exists(bin_path):
        cwd = os.getcwd()
        os.makedirs(_MODEL_CACHE_DIR, exist_ok=True)
        os.chdir(_MODEL_CACHE_DIR)
        try:
            fasttext.util.download_model(lang, if_exists="ignore")
        finally:
            os.chdir(cwd)
    return fasttext.load_model(bin_path)


# fastText vector of one word
def get_word_vector(model, word: str) -> np.ndarray:
    return model.get_word_vector(word)


# fastText vectors of all tokens of a review
def get_review_vectors(model, tokens: list) -> np.ndarray:
    return np.array([get_word_vector(model, tok) for tok in tokens])