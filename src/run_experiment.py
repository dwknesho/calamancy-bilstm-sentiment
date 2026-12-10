# Settings and helpers shared by the runs (folders, training settings, datasets), and a single training run.
import quiet  # noqa: F401  (must be imported before torch/calamancy)
import argparse
import json
import os

import numpy as np
import torch

from data_prep import MAX_LEN, build_feature_arrays, load_all_splits, truncate
from dataset import ReviewDataset
from evaluate import evaluate_model, save_metrics
from feature_extraction import load_fasttext_model
from features import build_morph_set, build_tagset, save_tagsets
from model import FUSIONS, BiLSTMClassifier
from tokenization import DEFAULT_TAGGER
from train import set_seed, time_pilot, train_model
from vocab import build_embedding_matrix, build_vocab, encode_tokens, save_vocab

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(_ROOT, "data", "processed")
MODEL_DIR = os.path.join(_ROOT, "models")
# Design choices are scored on validation, here. Final runs go to results/final/.
RESULTS_DIR = os.path.join(_ROOT, "results", "development")
FINAL_DIR = os.path.join(_ROOT, "results", "final")

# C0 defaults -- folder names are built relative to this.
DEFAULT_REG = {"dropout": 0.3, "input_dropout": 0.0, "weight_decay": 0.0, "lr": 0.001}
# Phase 3 winner; used when no flag overrides it.
CHOSEN_REG = {**DEFAULT_REG, "lr": 0.0005}


# folder name of a training setting (empty for the defaults)
def reg_name(reg: dict) -> str:
    return "_".join(f"{k}{reg[k]:g}" for k in DEFAULT_REG if reg[k] != DEFAULT_REG[k])


# readable name of a training setting
def reg_label(reg: dict) -> str:
    if reg == CHOSEN_REG:
        return f"{reg_name(reg)} (chosen in Phase 3)"
    return reg_name(reg) or "default settings (C0)"


# stops test-set runs that do not use the chosen settings
def final_settings_error(reg: dict) -> str | None:
    if reg != CHOSEN_REG:
        return (f"!!! TEST split refused: training settings {reg_label(reg)} are not the frozen "
                f"settings {reg_label(CHOSEN_REG)}.\n    Test-set runs may only use the design "
                f"chosen on validation (drop the --dropout/--input-dropout/--weight-decay/--lr flags).")
    return None


# where the results are saved (final for test, development for validation)
def results_dir(tagger: str, reg: dict | None = None, split: str = "val") -> str:
    if split == "test":
        return os.path.join(FINAL_DIR, tagger)
    name = reg_name(reg) if reg else ""
    base = os.path.join(RESULTS_DIR, tagger)
    return os.path.join(base, "regularization", name) if name else base


# adds the training setting options to the command line
def add_reg_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--dropout", type=float, default=CHOSEN_REG["dropout"],
                   help="dropout before the dense layer")
    p.add_argument("--input-dropout", type=float, default=CHOSEN_REG["input_dropout"],
                   help="locked (variational) dropout on each token's fused input")
    p.add_argument("--weight-decay", type=float, default=CHOSEN_REG["weight_decay"],
                   help="> 0 switches the optimizer to AdamW with this decay")
    p.add_argument("--lr", type=float, default=CHOSEN_REG["lr"],
                   help="learning rate (0.0005 chosen on validation in Phase 3; 0.001 is the C0 default)")


# reads the training settings from the options
def reg_from_args(args) -> dict:
    return {"dropout": args.dropout, "input_dropout": args.input_dropout,
            "weight_decay": args.weight_decay, "lr": args.lr}


# folder for the vocabulary, embeddings and tag lists
def artifacts_dir(tagger: str) -> str:
    return os.path.join(MODEL_DIR, tagger)


# Which calamanCy outputs the proposed model receives.
FEATURE_SETS = ("pos_dep", "pos_dep_morph")


# results folder name of a model
def model_label(model: str, fusion: str, features: str = "pos_dep") -> str:
    label = model if model == "baseline" or fusion == "concat" else f"{model}-{fusion}"
    if model == "proposed" and features == "pos_dep_morph":
        label += "-morph"
    return label


# name of the metrics file (test or validation)
def metrics_filename(split: str) -> str:
    return "metrics_val.json" if split == "val" else "metrics.json"


# loads the data, builds vocabulary, embeddings and tag features, returns the three datasets
def build_datasets(use_features: bool, tagger: str = DEFAULT_TAGGER, features: str = "pos_dep"):
    print(f"=== Loading splits (tagger: {tagger}) ===")
    splits = load_all_splits(DATA_DIR, tagger)
    art = artifacts_dir(tagger)
    os.makedirs(art, exist_ok=True)

    print("=== Building vocab + embedding matrix ===")
    # vocabulary and fastText embedding matrix, built from the words of all three splits
    all_tokens = [t for df in splits.values() for t in df["tokens"]]
    vocab = build_vocab(all_tokens)
    ft_model = load_fasttext_model("tl")
    embedding_matrix = build_embedding_matrix(vocab, ft_model)
    save_vocab(vocab, os.path.join(art, "vocab.json"))
    np.save(os.path.join(art, "embedding_matrix.npy"), embedding_matrix)
    print(f"  vocab size: {len(vocab)}")

    # tag features (calamanCy model only): one-hot POS and dependency tag of every token
    feature_dim = 0
    if use_features:
        print("=== Building POS/dependency one-hot features ===")
        pos_set = build_tagset(t for df in splits.values() for t in df["pos"])
        dep_set = build_tagset(t for df in splits.values() for t in df["dep"])
        save_tagsets(pos_set, dep_set, os.path.join(art, "tagsets.json"))
        morph_set = None
        if features == "pos_dep_morph":
            morph_set = build_morph_set(m for df in splits.values() for m in df["morph"])
            with open(os.path.join(art, "morphset.json"), "w", encoding="utf-8") as f:
                json.dump(morph_set, f, ensure_ascii=False, indent=2)
        feature_dim = len(pos_set) + len(dep_set) + (len(morph_set) if morph_set else 0)
        print(f"  POS tags: {len(pos_set)}  dep labels: {len(dep_set)}  "
              f"morphology pairs: {len(morph_set) if morph_set else 0}  fused width: {feature_dim}")
        feats = {
            name: build_feature_arrays(df, pos_set, dep_set, morph_set=morph_set)
            for name, df in splits.items()
        }
    else:
        feats = {name: None for name in splits}

    # turn each split into token ids (+ tag features) and labels
    datasets = {}
    for name, df in splits.items():
        seqs = [truncate(encode_tokens(t, vocab)) for t in df["tokens"]]
        datasets[name] = ReviewDataset(seqs, df["label"].tolist(), feats[name])

    return datasets["train"], datasets["val"], datasets["test"], embedding_matrix, feature_dim


# trains and evaluates one model for one seed
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["baseline", "proposed"], default="baseline")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--pilot", action="store_true", help="2-epoch timing pilot only")
    p.add_argument("--monitor", choices=["val_loss", "val_f1"], default="val_loss",
                   help="early-stopping criterion")
    p.add_argument("--tagger", default=DEFAULT_TAGGER,
                   help="calamanCy pipeline for tokens + tags (applies to BOTH models)")
    p.add_argument("--fusion", choices=FUSIONS, default="projection",
                   help="how the proposed model fuses calamanCy tags with FastText")
    p.add_argument("--split", choices=["val", "test"], default="val",
                   help="val for development (default); test only for the final evaluation")
    p.add_argument("--features", choices=FEATURE_SETS, default="pos_dep",
                   help="calamanCy features for the proposed model")
    p.add_argument("--save-checkpoint", action="store_true",
                   help="save model weights (~20MB); off by default so 30-run sweeps stay small")
    add_reg_args(p)
    args = p.parse_args()
    reg = reg_from_args(args)
    if args.split == "test" and final_settings_error(reg):
        print(final_settings_error(reg))
        return

    # only the proposed (calamanCy) model gets the tag features
    use_features = args.model == "proposed"
    train_ds, val_ds, test_ds, embedding_matrix, feature_dim = build_datasets(
        use_features, args.tagger, args.features)

    # build the model with the chosen seed
    set_seed(args.seed)
    model = BiLSTMClassifier(
        embedding_matrix, hidden_size=128, dropout=reg["dropout"],
        freeze_embeddings=True, extra_feature_dim=feature_dim, fusion=args.fusion,
        input_dropout=reg["input_dropout"],
    )
    label = model_label(args.model, args.fusion, args.features)
    trainable = sum(q.numel() for q in model.parameters() if q.requires_grad)
    print(f"=== Model: {label} | LSTM input width: {model.lstm.input_size} "
          f"| trainable params: {trainable:,} | seed: {args.seed} | tagger: {args.tagger} ===")
    print(f"=== Training settings: {reg_label(reg)} ===")

    if args.pilot:
        time_pilot(model, train_ds, val_ds)
        return

    # train with early stopping, then go back to the best epoch
    best_state, history = train_model(
        model, train_ds, val_ds, seed=args.seed, monitor=args.monitor,
        lr=reg["lr"], weight_decay=reg["weight_decay"],
    )
    model.load_state_dict(best_state)

    out_dir = os.path.join(results_dir(args.tagger, reg, args.split), label, f"seed_{args.seed}")
    os.makedirs(out_dir, exist_ok=True)

    if args.save_checkpoint:
        torch.save(model.state_dict(), os.path.join(artifacts_dir(args.tagger), f"{label}_seed{args.seed}.pt"))

    split_label = "validation" if args.split == "val" else "held-out TEST"
    print(f"=== Evaluating on {split_label} set ===")
    # evaluate on the validation set (development) or the test set (final)
    metrics = evaluate_model(model, val_ds if args.split == "val" else test_ds)
    # store the settings next to the results
    metrics["config"] = {
        "model": args.model, "fusion": model.fusion, "split": args.split,
        "seed": args.seed, "monitor": args.monitor, "tagger": args.tagger,
        "feature_dim": feature_dim, "features": args.features, "max_len": MAX_LEN,
        "hidden_size": 128, **reg, "batch_size": 32,
        "epochs_run": len(history), "trainable_params": trainable,
    }
    metrics["history"] = history
    # save the metrics, the confusion matrix image and the training history
    suffix = "_val" if args.split == "val" else ""
    save_metrics(
        metrics, out_dir,
        title=f"{label} — {split_label} set (seed {args.seed})\n{args.tagger}",
        filename=metrics_filename(args.split), plot_name=f"confusion_matrix{suffix}.png",
    )

    with open(os.path.join(out_dir, "history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()
