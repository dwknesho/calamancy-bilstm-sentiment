# Turns POS and dependency tags into one-hot vectors (the extra input of the calamanCy model).
import json

import numpy as np

UNK_TAG = "<UNK_TAG>"


# gives each tag an index (index 0 is for unknown tags)
def build_tagset(tag_lists) -> dict[str, int]:
    unique = set()
    for tags in tag_lists:
        unique.update(tags)
    ordered = [UNK_TAG] + sorted(unique)
    return {tag: i for i, tag in enumerate(ordered)}


# one-hot encodes a sequence of tags
def encode_tags(tags: list[str], tagset: dict[str, int]) -> np.ndarray:
    # one row per token, one column per tag
    out = np.zeros((len(tags), len(tagset)), dtype=np.float32)
    unk = tagset[UNK_TAG]
    for i, tag in enumerate(tags):
        out[i, tagset.get(tag, unk)] = 1.0
    return out


# POS one-hot and dependency one-hot side by side for each token
def encode_token_features(
    pos_tags: list[str], dep_tags: list[str], pos_set: dict[str, int], dep_set: dict[str, int]
) -> np.ndarray:
    assert len(pos_tags) == len(dep_tags), "POS/dep tag sequences must align"
    return np.concatenate(
        [encode_tags(pos_tags, pos_set), encode_tags(dep_tags, dep_set)], axis=1
    )


# list of all morphology attribute=value pairs seen (unused option)
def build_morph_set(morph_lists) -> dict[str, int]:
    pairs = set()
    for morphs in morph_lists:
        for m in morphs:
            pairs.update(kv for kv in m.split("|") if kv)
    return {kv: i for i, kv in enumerate(sorted(pairs))}


# multi-hot encodes the morphology of each token (unused option)
def encode_morph(morphs: list[str], morph_set: dict[str, int]) -> np.ndarray:
    out = np.zeros((len(morphs), len(morph_set)), dtype=np.float32)
    for i, m in enumerate(morphs):
        for kv in m.split("|"):
            if kv in morph_set:
                out[i, morph_set[kv]] = 1.0
    return out


# saves the POS and dependency tag lists
def save_tagsets(pos_set: dict, dep_set: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"pos": pos_set, "dep": dep_set}, f, ensure_ascii=False, indent=2)


# loads the POS and dependency tag lists
def load_tagsets(path: str) -> tuple[dict, dict]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["pos"], data["dep"]
