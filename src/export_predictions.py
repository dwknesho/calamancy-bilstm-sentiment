"""
Exports per-review test-set predictions (baseline and proposed) for one final-round
seed, for the test-case documentation. Retrains with the frozen settings exactly as
run_sweep.py does, but writes to results/test_cases/ -- results/final/ is never touched.
Checks that the retrained models reproduce the stored final metrics for that seed.

    python src/export_predictions.py              # seed 1000
    python src/export_predictions.py --seed 1005
"""
import quiet  # noqa: F401  (must be imported before torch/calamancy)
import argparse
import json
import os

import pandas as pd

from dataset import ReviewDataset
from evaluate import CLASS_NAMES, evaluate_model, predict
from model import BiLSTMClassifier
from run_experiment import CHOSEN_REG, DATA_DIR, build_datasets, metrics_filename, model_label, results_dir
from tokenization import DEFAULT_TAGGER
from train import set_seed, train_model

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(_ROOT, "results", "test_cases")
FUSION = "projection"


def train_frozen(datasets, embedding_matrix, feature_dim, seed):
    train_ds, val_ds, _ = datasets
    set_seed(seed)
    model = BiLSTMClassifier(
        embedding_matrix, hidden_size=128, dropout=CHOSEN_REG["dropout"],
        freeze_embeddings=True, extra_feature_dim=feature_dim, fusion=FUSION,
        input_dropout=CHOSEN_REG["input_dropout"],
    )
    best_state, _ = train_model(
        model, train_ds, val_ds, seed=seed, monitor="val_loss", verbose=False,
        lr=CHOSEN_REG["lr"], weight_decay=CHOSEN_REG["weight_decay"],
    )
    model.load_state_dict(best_state)
    return model


def check_against_stored(name, label, metrics, seed):
    path = os.path.join(results_dir(DEFAULT_TAGGER, CHOSEN_REG, "test"), label,
                        f"seed_{seed}", metrics_filename("test"))
    if not os.path.exists(path):
        print(f"  {name}: no stored final result for seed {seed} to compare against")
        return
    with open(path, encoding="utf-8") as f:
        stored = json.load(f)
    same = stored["confusion_matrix"] == metrics["confusion_matrix"]
    print(f"  {name}: macro_f1 {metrics['macro_f1']:.4f} vs stored {stored['macro_f1']:.4f} -> "
          f"{'MATCHES the stored final run' if same else 'DOES NOT match the stored final run'}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=1000)
    args = p.parse_args()

    prop = build_datasets(True, DEFAULT_TAGGER)
    prop_train, prop_val, prop_test, embedding_matrix, feature_dim = prop
    base = tuple(ReviewDataset(d.sequences, d.labels, None) for d in (prop_train, prop_val, prop_test))

    test_df = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
    test_df["label"] = test_df["label"].astype(int)
    out = pd.DataFrame({
        "review": test_df["review"],
        "clean_review": test_df["clean_review"],
        "expected": [CLASS_NAMES[y] for y in test_df["label"]],
    })

    runs = [("baseline", base, 0), ("proposed", (prop_train, prop_val, prop_test), feature_dim)]
    print(f"\n=== Training both models with the frozen settings, seed {args.seed} ===")
    for name, data, fd in runs:
        model = train_frozen(data, embedding_matrix, fd, args.seed)
        y_true, y_pred = predict(model, data[2])
        assert list(y_true) == test_df["label"].tolist(), "test order mismatch"
        out[f"{name}_predicted"] = [CLASS_NAMES[y] for y in y_pred]
        out[f"{name}_result"] = ["Pass" if t == p_ else "Fail" for t, p_ in zip(y_true, y_pred)]
        check_against_stored(name, model_label(name, FUSION), evaluate_model(model, data[2]), args.seed)

    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"test_predictions_seed{args.seed}.csv")
    out.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"\nSaved {len(out)} per-review predictions to {path}")


if __name__ == "__main__":
    main()
