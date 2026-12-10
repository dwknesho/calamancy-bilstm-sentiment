# Live demo: type a review and see what the baseline and the calamanCy model predict.
# Run save_demo_models.py once first. Options: --text, --examples, --selftest, --no-tags, --seed.
import quiet  # noqa: F401  (must be imported before torch/calamancy)
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

from data_prep import MAX_LEN, load_split, truncate
from evaluate import CLASS_NAMES
from feature_extraction import load_fasttext_model
from features import encode_token_features, load_tagsets
from model import BiLSTMClassifier
from preprocessing import clean_text
from run_experiment import _ROOT, CHOSEN_REG, DATA_DIR, artifacts_dir
from save_demo_models import checkpoint_path
from tokenization import DEFAULT_TAGGER, tag_series
from vocab import UNK_TOKEN, load_vocab

BASELINE, PROPOSED = "baseline", "proposed-projection"
SHOWN = {BASELINE: "Baseline", PROPOSED: "calamanCy"}

# Test-set rows of the 9 reviews in Table 5 of Cosme and De Leon (2024), with the label their fine-tuned
# XLM-RoBERTa predicted (as reported in that table).
TABLE5_ROWS = [(64, "Positive"), (2704, "Neutral"), (735, "Negative"), (149, "Neutral"), (386, "Positive"),
               (1034, "Negative"), (18, "Negative"), (1925, "Neutral"), (1083, "Positive")]


# loads both models and classifies reviews
class Demo:
    # loads the vocabulary, tag lists, both models and (optionally) fastText
    def __init__(self, seed: int, with_fasttext: bool, tagger: str = DEFAULT_TAGGER):
        self.tagger = tagger
        art = artifacts_dir(tagger)
        self.vocab = dict(load_vocab(os.path.join(art, "vocab.json")))
        embedding = np.load(os.path.join(art, "embedding_matrix.npy"))
        self.pos_set, self.dep_set = load_tagsets(os.path.join(art, "tagsets.json"))
        feature_dim = len(self.pos_set) + len(self.dep_set)

        # load both models from the saved weights
        self.models = {}
        for label in (BASELINE, PROPOSED):
            path = checkpoint_path(label, seed, tagger)
            if not os.path.exists(path):
                raise SystemExit(f"Missing {path}\nRun first:  python src/save_demo_models.py --seed {seed}")
            model = BiLSTMClassifier(
                embedding, hidden_size=128, dropout=CHOSEN_REG["dropout"], freeze_embeddings=True,
                extra_feature_dim=feature_dim if label == PROPOSED else 0, fusion="projection",
                input_dropout=CHOSEN_REG["input_dropout"])
            model.load_state_dict(torch.load(path, map_location="cpu"))
            self.models[label] = model.eval()

        # fastText is only needed to give new words a vector (--selftest does not use it)
        self.fasttext = None
        if with_fasttext:
            print("Loading fastText (about a minute, once)...", flush=True)
            self.fasttext = load_fasttext_model("tl")
        print(f"Ready. Models: seed {seed} of the 30 final runs.\n", flush=True)

    # --- text -> model input ---
    # cleans a review like the training data (the demo also lowercases it)
    @staticmethod
    def prepare(text: str, demo: bool = True) -> str:
        if demo:
            text = text.lower()
        text = clean_text(text)
        return " ".join(text.split()) if demo else text

    # gives words the models have not seen a vector from fastText
    def add_new_words(self, tokens: list[str]) -> list[str]:
        new = list(dict.fromkeys(t for t in tokens if t not in self.vocab))
        if not new or self.fasttext is None:
            return new if self.fasttext is not None else []
        rows = torch.tensor(np.stack([self.fasttext.get_word_vector(w) for w in new]), dtype=torch.float32)
        for w in new:
            self.vocab[w] = len(self.vocab)
        for model in self.models.values():
            weight = torch.cat([model.embedding.weight.data, rows], dim=0)
            model.embedding = torch.nn.Embedding.from_pretrained(weight, freeze=True, padding_idx=0)
        return new

    # runs both models on a tagged review and returns their probabilities
    @torch.no_grad()
    def classify_tagged(self, tokens, pos, dep) -> dict:
        tokens, pos, dep = truncate(tokens), truncate(pos), truncate(dep)
        # token ids and one-hot tag features of the review, built as in training
        unk = self.vocab[UNK_TOKEN]
        ids = torch.tensor([[self.vocab.get(t, unk) for t in tokens]], dtype=torch.long)
        lengths = torch.tensor([len(tokens)], dtype=torch.long)
        feats = torch.from_numpy(encode_token_features(pos, dep, self.pos_set, self.dep_set)).unsqueeze(0)
        return {label: torch.softmax(model(ids, lengths, extra_features=feats if label == PROPOSED else None), dim=1)[0].tolist()
                for label, model in self.models.items()}

    # cleans, tags and classifies one review
    def classify(self, review: str, demo: bool = True) -> dict | None:
        cleaned = self.prepare(review, demo)
        tagged = tag_series([cleaned], self.tagger, progress_every=0)
        tokens, pos, dep = tagged["tokens"][0], tagged["pos"][0], tagged["dep"][0]
        if not tokens:
            return None
        # words the models have not seen get a fastText vector first
        new_words = self.add_new_words(truncate(tokens))
        return {"cleaned": cleaned, "tokens": tokens, "pos": pos, "dep": dep, "new_words": new_words,
                "probs": self.classify_tagged(tokens, pos, dep)}


# prints the tags and the probabilities
def show(result: dict | None, show_tags: bool, human: str | None = None, xlmr: str | None = None) -> None:
    if result is None:
        print("  (nothing left after cleaning, please type some words)\n")
        return
    print(f"\n  cleaned text: {result['cleaned']}")
    if human:
        print(f"  human label : {human}")
    if show_tags:
        print(f"\n  {'#':>3}  {'token':<16}{'POS':<8}dependency")
        for i, (t, p, d) in enumerate(zip(result["tokens"], result["pos"], result["dep"]), start=1):
            print(f"  {i:>3}  {t:<16}{p:<8}{d}")
    print(f"\n  {'':<11}" + "".join(f"{c:>10}" for c in CLASS_NAMES) + "   prediction")
    for label in (BASELINE, PROPOSED):
        probs = result["probs"][label]
        pred = CLASS_NAMES[int(np.argmax(probs))]
        mark = ""
        if human:
            mark = "  (correct)" if pred == human else "  (wrong)"
        print(f"  {SHOWN[label]:<11}" + "".join(f"{p:>10.4f}" for p in probs) + f"   {pred}{mark}")
    if xlmr:
        print(f"  XLM-RoBERTa (Cosme and De Leon, 2024, Table 5): {xlmr}")
    if result["new_words"]:
        print(f"  new words, vectors taken from fastText: {', '.join(result['new_words'])}")
    print()


# runs the 9 reviews of Table 5 in Cosme and De Leon (2024)
def run_examples(demo: Demo, show_tags: bool) -> None:
    test = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
    print("The 9 test reviews analyzed in Table 5 of Cosme and De Leon (2024).")
    for k, (row, xlmr) in enumerate(TABLE5_ROWS, start=1):
        print(f"\n{'=' * 78}\nExample {k} of {len(TABLE5_ROWS)} (test row {row}): {test.at[row, 'review']}")
        show(demo.classify(str(test.at[row, "review"])), show_tags,
             human=CLASS_NAMES[int(test.at[row, "label"])], xlmr=xlmr)


# checks that the demo gives the same results as the saved evaluation
def run_selftest(demo: Demo, seed: int) -> None:
    test = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
    n = len(test)
    print(f"SELFTEST: {n:,} raw test reviews through the live path vs the saved seed {seed} predictions\n")
    # 1. clean the raw reviews exactly like the dataset
    cleaned = [demo.prepare(str(t), demo=False) for t in test["review"]]
    print(f"cleaning: {sum(a != b for a, b in zip(cleaned, test['clean_review'].astype(str)))} of {n:,} differ from clean_review")

    # 2. tag them with calamanCy and compare with the tags used in training
    tagged = tag_series(cleaned, demo.tagger)
    cached = load_split(DATA_DIR, "test", demo.tagger)
    same_tags = sum(tagged["tokens"][i] == list(cached["tokens"].iloc[i]) and tagged["pos"][i] == list(cached["pos"].iloc[i])
                    and tagged["dep"][i] == list(cached["dep"].iloc[i]) for i in range(n))
    print(f"tagging : {same_tags:,} of {n:,} reviews get the same tokens, POS and dependency tags as in training")

    # 3. compare the labels and probabilities with the saved predictions
    ok = True
    for label in (BASELINE, PROPOSED):
        path = os.path.join(_ROOT, "results", "final_predictions", demo.tagger, label, f"seed_{seed}", "predictions.csv")
        if not os.path.exists(path):
            print(f"\n{SHOWN[label]}: no saved predictions at {path}")
            ok = False
            continue
        saved = pd.read_csv(path)
        probs = np.array([demo.classify_tagged(tagged["tokens"][i], tagged["pos"][i], tagged["dep"][i])[label] for i in range(n)])
        pred = [CLASS_NAMES[j] for j in probs.argmax(axis=1)]
        same_label = sum(a == b for a, b in zip(pred, saved["pred_label"]))
        diff = np.abs(probs - saved[["p_negative", "p_neutral", "p_positive"]].to_numpy()).max()
        good = same_label == n and diff < 1e-4
        ok &= good
        print(f"\n{SHOWN[label]}: same predicted label for {same_label:,} of {n:,} reviews | largest probability difference {diff:.2e} "
              f"| {'MATCH' if good else 'DIFFERENT'}")
    print("\n" + ("Self-test passed: the live demo reproduces the evaluated models." if ok and same_tags == n else
                  "!!! Self-test did not fully pass, see the lines above."))


# reads the options and starts the demo
def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--text", default=None, help="classify this review and exit")
    p.add_argument("--examples", action="store_true", help="the 9 reviews of Table 5 in Cosme and De Leon (2024)")
    p.add_argument("--selftest", action="store_true", help="compare with the saved seed 1000-1002 predictions")
    p.add_argument("--no-tags", action="store_true", help="hide the token / POS / dependency table")
    args = p.parse_args()

    demo = Demo(args.seed, with_fasttext=not args.selftest)
    if args.selftest:
        run_selftest(demo, args.seed)
    elif args.examples:
        run_examples(demo, not args.no_tags)
    elif args.text is not None:
        show(demo.classify(args.text), not args.no_tags)
    else:
        print("Type a Taglish review and press Enter. An empty line quits.")
        print("(Input is lowercased and cleaned like the training data. Each model predicts Negative, Neutral or Positive.)\n")
        while True:
            try:
                text = input("Review> ")
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not text.strip() or text.strip().lower() in ("quit", "exit"):
                break
            show(demo.classify(text), not args.no_tags)


if __name__ == "__main__":
    main()
