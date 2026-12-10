# Loads the train/val/test csv files and attaches the calamanCy tokens and tags (cached on disk).
import hashlib
import os
import pickle

import numpy as np
import pandas as pd

from tokenization import DEFAULT_TAGGER, tag_series

CACHE_VERSION = "v2"  # cache format version (v2 added morph + lemma)

ANNOTATIONS = ("tokens", "pos", "dep", "morph", "lemma")

MAX_LEN = 128  # longest FiReCS review is 57 tokens, so this never truncates


# file name of the cached tags
def cache_path(data_dir: str, split: str, tagger: str) -> str:
    return os.path.join(data_dir, f"{split}_tagged__{tagger}.pkl")


# fingerprint of the texts, used to notice an outdated cache
def _text_hash(texts, tagger: str) -> str:
    h = hashlib.sha256()
    h.update(f"{CACHE_VERSION}|{tagger}".encode("utf-8"))
    for t in texts:
        h.update(str(t).encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


# loads one split with its tags (from the cache, or by running calamanCy)
def load_split(data_dir: str, split: str, tagger: str = DEFAULT_TAGGER) -> pd.DataFrame:
    # read the csv of this split
    df = pd.read_csv(os.path.join(data_dir, f"{split}.csv"))
    df["label"] = df["label"].astype(int)
    texts = df["clean_review"].astype(str).tolist()
    # fingerprint of the texts, to check that the cached tags still match them
    digest = _text_hash(texts, tagger)
    path = cache_path(data_dir, split, tagger)

    # use the cached tags if they match the current texts
    if os.path.exists(path):
        with open(path, "rb") as f:
            cached = pickle.load(f)
        if cached.get("hash") == digest and len(cached.get("tokens", [])) == len(df):
            for key in ANNOTATIONS:
                df[key] = cached[key]
            return df
        print(f"  cache for {split} [{tagger}] is stale -- re-tagging")

    print(f"  tagging {split} with {tagger} ({len(df)} reviews)...")
    # no valid cache: run calamanCy on every review and save the result
    tagged = tag_series(texts, tagger=tagger)
    with open(path, "wb") as f:
        pickle.dump({"hash": digest, **tagged}, f)
    for key in ANNOTATIONS:
        df[key] = tagged[key]
    return df


# loads train, val and test
def load_all_splits(data_dir: str, tagger: str = DEFAULT_TAGGER) -> dict:
    return {s: load_split(data_dir, s, tagger) for s in ("train", "val", "test")}


# cuts a sequence at the maximum length
def truncate(seq, max_len: int = MAX_LEN):
    return seq[:max_len] if len(seq) > max_len else seq


# one-hot POS and dependency features for every token of every review
def build_feature_arrays(df, pos_set, dep_set, max_len: int = MAX_LEN, morph_set=None):
    from features import encode_morph, encode_token_features

    morphs = df["morph"] if morph_set is not None else [None] * len(df)
    out = []
    for pos, dep, morph in zip(df["pos"], df["dep"], morphs):
        feats = encode_token_features(truncate(pos, max_len), truncate(dep, max_len), pos_set, dep_set)
        if morph_set is not None:
            feats = np.concatenate([feats, encode_morph(truncate(morph, max_len), morph_set)], axis=1)
        out.append(np.asarray(feats, dtype=np.float32))
    return out
