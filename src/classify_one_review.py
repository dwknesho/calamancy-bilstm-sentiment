"""
Regenerates the softmax tables in Ch4-C.e ("Classification output").

Trains the baseline and proposed models ONCE under the FROZEN final settings
(CHOSEN_REG: lr 0.0005, dropout 0.3, no input dropout, no weight decay;
projection fusion; tagger tl_calamancy_md-0.2.0), then runs inference on one
or more reviews from the test set.

WHICH TABLES THIS PRODUCES
    --seed 1000   the first softmax table reported in Ch4-C.e
    --seed 1005   the second softmax table (the cross-seed check)
Both seeds are members of the 30 final-round seeds (1000-1029) used for the
test-set results in Ch4-D, so these sample outputs come from models that are
part of the reported evaluation, not from separate ad hoc runs.

REPRODUCIBILITY
    Training is deterministic on CPU for a given seed, so no checkpoints are
    stored: re-running this script regenerates the published numbers exactly.
    As proof, the script recomputes each model's full test-set metrics and
    compares them against the stored results/final/<tagger>/<model>/seed_<n>/
    metrics.json from the 30-run sweep, printing MATCHES or differs before any
    per-review output. Verified matching for both seeds:
        seed 1000 -> baseline macro F1 0.7927, proposed 0.7854
        seed 1005 -> baseline macro F1 0.8005, proposed 0.8072

    Results are written to results/classification_output_seed<N>.json, one
    file per seed, so runs never overwrite each other.

    python src/classify_one_review.py --seed 1000          # 3 reviews, one per class
    python src/classify_one_review.py --seed 1005
    python src/classify_one_review.py --review "..."        # a different review
"""
import quiet  # noqa: F401  (must be imported before torch/calamancy)
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from dataset import ReviewDataset, collate_fn
from evaluate import evaluate_model
from model import BiLSTMClassifier
from run_experiment import CHOSEN_REG, DATA_DIR, build_datasets
from tokenization import DEFAULT_TAGGER
from train import set_seed, train_model

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLASS_NAMES = ["Negative", "Neutral", "Positive"]

# One review per class, already used throughout Ch4-C (tagging/feature-rep
# walkthrough used the Positive one). The Negative and Neutral reviews were
# chosen by a fixed rule BEFORE any classification was run: test-set rows,
# 15-25 tokens (comparable length to the Positive review), no profanity,
# middle-by-length of the candidates -- not selected by model outcome.
DEFAULT_REVIEWS = [
    "no uy anu to basura haha umiinit sya pero parang umiinit lang parang "
    "laruan lang haha waste of money haha",  # Negative, test.csv row 1704
    "slightly good manipis lang pati padding niya sana magustuhan ng anak "
    "ko thank you seller at sa mag asawang nagdeliver sakin",  # Neutral, row 1611
    "very satisfy kahit medyo nagtagal ang delivery ok naman walang damage "
    "maayos ang pagka pack salamat seller sa rider at shopee",  # Positive, row 971
]


def strip_features(ds):
    return ReviewDataset(ds.sequences, ds.labels, None)


def train_one(name, data, embedding_matrix, feature_dim, fusion, seed):
    train_ds, val_ds, test_ds = data
    set_seed(seed)
    model = BiLSTMClassifier(
        embedding_matrix, hidden_size=128, dropout=CHOSEN_REG["dropout"],
        freeze_embeddings=True, extra_feature_dim=feature_dim, fusion=fusion,
        input_dropout=CHOSEN_REG["input_dropout"],
    )
    print(f"\n=== training {name} (seed {seed}) ===")
    best_state, history = train_model(
        model, train_ds, val_ds, seed=seed, monitor="val_loss", verbose=False,
        lr=CHOSEN_REG["lr"], weight_decay=CHOSEN_REG["weight_decay"],
    )
    model.load_state_dict(best_state)
    print(f"  {len(history)} epochs run, best val_loss="
          f"{min(h['val_loss'] for h in history):.4f}")
    return model, test_ds


def compare_to_stored(name, model, test_ds, tagger, seed):
    """Sanity check: recomputed test metrics vs the stored final-round result."""
    metrics = evaluate_model(model, test_ds)
    path = os.path.join(_ROOT, "results", "final", tagger, name, f"seed_{seed}", "metrics.json")
    if os.path.exists(path):
        stored = json.load(open(path, encoding="utf-8"))
        same = stored["confusion_matrix"] == metrics["confusion_matrix"]
        print(f"  test macro_f1 = {metrics['macro_f1']:.4f}  (stored: {stored['macro_f1']:.4f})"
              f"  -> {'MATCHES stored run' if same else 'differs from stored run'}")
    else:
        print(f"  test macro_f1 = {metrics['macro_f1']:.4f}  (no stored run at {path} to compare)")
    return metrics


def classify(model, ds, row_idx):
    seq, feat, label = ds[row_idx]
    batch = collate_fn([(seq, feat, label)])
    token_ids, lengths, feats, labels = batch
    model.eval()
    with torch.no_grad():
        logits = model(token_ids, lengths, extra_features=feats)
        probs = F.softmax(logits, dim=1).squeeze(0).numpy()
    return probs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--review", action="append", default=None,
                   help="repeatable; defaults to one Negative/Neutral/Positive review")
    p.add_argument("--tagger", default=DEFAULT_TAGGER)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--fusion", default="projection")
    args = p.parse_args()
    reviews = args.review if args.review else DEFAULT_REVIEWS

    test_csv = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
    lookups = []
    for rev in reviews:
        hit = test_csv[test_csv["clean_review"].astype(str) == rev]
        if not len(hit):
            raise SystemExit(f"Review not found in data/processed/test.csv: {rev!r}")
        row_idx = hit.index[0]
        true_label = int(hit.iloc[0]["label"])
        lookups.append((rev, row_idx, true_label))
        print(f"Review found at test.csv row {row_idx}, true label = "
              f"{CLASS_NAMES[true_label]} ({true_label})")

    print("\n=== Building datasets (tokenizing + tagging if not already cached) ===")
    prop_train, prop_val, prop_test, embedding_matrix, feature_dim = build_datasets(
        True, args.tagger
    )
    base_data = (strip_features(prop_train), strip_features(prop_val), strip_features(prop_test))
    prop_data = (prop_train, prop_val, prop_test)

    base_model, base_test = train_one("baseline", base_data, embedding_matrix, 0,
                                      "concat", args.seed)
    base_metrics = compare_to_stored("baseline", base_model, base_test, args.tagger, args.seed)

    prop_model, prop_test_ds = train_one("proposed-" + args.fusion, prop_data,
                                         embedding_matrix, feature_dim, args.fusion, args.seed)
    prop_metrics = compare_to_stored("proposed-" + args.fusion, prop_model, prop_test_ds,
                                     args.tagger, args.seed)

    all_out = []
    for rev, row_idx, true_label in lookups:
        print("\n" + "=" * 70)
        print(f'Review: "{rev}"')
        print(f"True label: {CLASS_NAMES[true_label]}")
        print("=" * 70)

        results = {}
        for key, name, model, ds in [("baseline", "Baseline", base_model, base_test),
                                      ("proposed", "Proposed", prop_model, prop_test_ds)]:
            probs = classify(model, ds, row_idx)
            pred = int(np.argmax(probs))
            correct = "CORRECT" if pred == true_label else "WRONG"
            print(f"\n{name}:")
            for i, cname in enumerate(CLASS_NAMES):
                marker = " <-- predicted" if i == pred else ""
                print(f"  P({cname:<8}) = {probs[i]:.4f}{marker}")
            print(f"  Predicted: {CLASS_NAMES[pred]}   True: {CLASS_NAMES[true_label]}   "
                  f"[{correct}]")
            results[key] = {
                "probs": {c: float(v) for c, v in zip(CLASS_NAMES, probs)},
                "predicted": CLASS_NAMES[pred], "correct": pred == true_label,
            }
        all_out.append({
            "review": rev, "true_label": CLASS_NAMES[true_label], "row": int(row_idx),
            "baseline": results["baseline"], "proposed": results["proposed"],
        })

    out = {
        "seed": args.seed, "tagger": args.tagger, "fusion": args.fusion,
        "baseline_test_macro_f1": base_metrics["macro_f1"],
        "proposed_test_macro_f1": prop_metrics["macro_f1"],
        "reviews": all_out,
    }
    out_path = os.path.join(_ROOT, "results", f"classification_output_seed{args.seed}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
