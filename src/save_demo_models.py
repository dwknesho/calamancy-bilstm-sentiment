# Trains both models on one final seed and saves their weights for predict.py,
# after checking that they match the stored results.
import quiet  # noqa: F401  (must be imported before torch/calamancy)
import argparse
import json
import os

import torch

from evaluate import evaluate_model
from model import BiLSTMClassifier
from run_experiment import CHOSEN_REG, artifacts_dir, build_datasets, results_dir
from run_sweep import FINAL_N, FINAL_SEED_START, strip_features
from tokenization import DEFAULT_TAGGER
from train import set_seed, train_model

MODELS = (("baseline", "baseline"), ("proposed", "proposed-projection"))  # (model name, results folder)


# where the weights of a demo model are saved
def checkpoint_path(label: str, seed: int, tagger: str = DEFAULT_TAGGER) -> str:
    return os.path.join(artifacts_dir(tagger), f"demo_{label}_seed{seed}.pt")


# retrains both models, checks them against the stored results and saves the weights
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=FINAL_SEED_START,
                   help="one of the final seeds 1000-1029 (default 1000, the first final run)")
    args = p.parse_args()
    if not FINAL_SEED_START <= args.seed < FINAL_SEED_START + FINAL_N:
        print(f"!!! seed {args.seed} refused: only the final seeds {FINAL_SEED_START}-{FINAL_SEED_START + FINAL_N - 1} "
              f"have stored results to check the retrained models against.")
        return

    # same data and settings as the final runs
    train_ds, val_ds, test_ds, embedding_matrix, feature_dim = build_datasets(True, DEFAULT_TAGGER)
    data = {"proposed": (train_ds, val_ds, test_ds),
            "baseline": tuple(strip_features(d) for d in (train_ds, val_ds, test_ds))}

    # for each model: train, compare with the stored result, save the weights
    all_match = True
    for name, label in MODELS:
        tr, va, te = data[name]
        set_seed(args.seed)
        model = BiLSTMClassifier(
            embedding_matrix, hidden_size=128, dropout=CHOSEN_REG["dropout"], freeze_embeddings=True,
            extra_feature_dim=feature_dim if name == "proposed" else 0, fusion="projection",
            input_dropout=CHOSEN_REG["input_dropout"])
        print(f"\n=== training {label}, seed {args.seed} ===")
        best_state, _ = train_model(model, tr, va, seed=args.seed, lr=CHOSEN_REG["lr"],
                                    weight_decay=CHOSEN_REG["weight_decay"])
        model.load_state_dict(best_state)
        retrained = evaluate_model(model, te)

        stored_path = os.path.join(results_dir(DEFAULT_TAGGER, CHOSEN_REG, "test"), label,
                                   f"seed_{args.seed}", "metrics.json")
        with open(stored_path, encoding="utf-8") as f:
            stored = json.load(f)
        print(f"\n--- {label}: retrained now vs stored final result (seed {args.seed}) ---")
        for key in ("accuracy", "macro_f1", "weighted_f1"):
            same = abs(retrained[key] - stored[key]) < 1e-6
            all_match &= same
            print(f"  {key:12s} {retrained[key]:.10f} vs {stored[key]:.10f}  {'MATCH' if same else 'DIFFERENT'}")
        same = retrained["confusion_matrix"] == stored["confusion_matrix"]
        all_match &= same
        print(f"  confusion matrix {'identical' if same else 'DIFFERENT'}")

        path = checkpoint_path(label, args.seed)
        torch.save(model.state_dict(), path)
        print(f"  saved weights to {path}")

    print("\n" + ("All retrained models reproduce the stored final results." if all_match else
                  "!!! A retrained model does NOT match the stored result. Do not use these weights."))
    print(f"Next: python src/predict.py --seed {args.seed}")


if __name__ == "__main__":
    main()
