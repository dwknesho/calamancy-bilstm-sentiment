# Reruns the final seeds and scores each trained model on the training, validation and test sets.
# The seeds and settings are the same as the final runs, so the test scores must match the stored results.
import quiet  # noqa: F401  (must be imported before torch/calamancy)
import argparse
import json
import os
import statistics
import time

from evaluate import CLASS_NAMES, evaluate_model
from model import BiLSTMClassifier
from run_experiment import _ROOT, CHOSEN_REG, FINAL_DIR, build_datasets, model_label
from run_sweep import FINAL_N, FINAL_SEED_START, strip_features
from tokenization import DEFAULT_TAGGER
from train import set_seed, train_model

OUT_DIR = os.path.join(_ROOT, "results", "split_eval", DEFAULT_TAGGER)
SPLITS = ("train", "val", "test")
LABELS = {"baseline": "baseline", "proposed": model_label("proposed", "projection")}
SHOWN = {"baseline": "Baseline", "proposed": "calamanCy-enhanced"}


# trains one model on one seed like the final run, then scores the best epoch on all three splits
def run_one(model_name, datasets, embedding_matrix, feature_dim, seed):
    set_seed(seed)
    model = BiLSTMClassifier(
        embedding_matrix, hidden_size=128, dropout=CHOSEN_REG["dropout"],
        freeze_embeddings=True, extra_feature_dim=feature_dim, fusion="projection",
        input_dropout=CHOSEN_REG["input_dropout"],
    )
    best_state, history = train_model(
        model, datasets[0], datasets[1], seed=seed, monitor="val_loss", verbose=False,
        lr=CHOSEN_REG["lr"], weight_decay=CHOSEN_REG["weight_decay"],
    )
    model.load_state_dict(best_state)

    # evaluate_model switches dropout off, so the training set is scored the same way as the test set
    result = {name: evaluate_model(model, ds) for name, ds in zip(SPLITS, datasets)}
    result["best_epoch"] = min(history, key=lambda e: e["val_loss"])["epoch"]
    result["epochs_run"] = len(history)
    return result


# the test score must be the same as the one stored by the final run
def check_against_stored(label, seed, result):
    path = os.path.join(FINAL_DIR, DEFAULT_TAGGER, label, f"seed_{seed}", "metrics.json")
    with open(path, encoding="utf-8") as f:
        stored = json.load(f)
    return stored["confusion_matrix"] == result["test"]["confusion_matrix"]


# one value of the report: mean +/- SD, or only the average
def cell(values, show_sd):
    mean = statistics.mean(values)
    if not show_sd:
        return f"{mean:.4f}"
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return f"{mean:.4f} +/- {sd:.4f}"


# classification report and confusion matrix of one model on one split, over all runs
def print_report(runs, model_name, split, title):
    show_sd = split != "test"  # the testing reports show the average only
    what = "mean +/- SD" if show_sd else "average"
    metrics = [r[split] for r in runs]
    print()
    print("=" * 74)
    print(f"{title} RESULTS: {SHOWN[model_name]} Bi-LSTM | {what} over {len(runs)} runs "
          f"({metrics[0]['n_test']:,} reviews)")
    print("=" * 74)
    print(f"{'Class/Metric':<17}{'Precision':>19}{'Recall':>19}{'F1-score':>19}")
    rows = [(c, c) for c in CLASS_NAMES] + [("macro avg", "Macro average"), ("weighted avg", "Weighted average")]
    for key, name in rows:
        values = [[m["per_class"][key][k] for m in metrics] for k in ("precision", "recall", "f1-score")]
        print(f"{name:<17}" + "".join(f"{cell(v, show_sd):>19}" for v in values))
    print(f"{'Accuracy':<17}{'':>38}{cell([m['accuracy'] for m in metrics], show_sd):>19}")

    # confusion matrix averaged over the runs, as a share of each true class
    cm = [[statistics.mean(m["confusion_matrix"][i][j] for m in metrics) for j in range(3)] for i in range(3)]
    print()
    print("Confusion matrix, row % (rows = true label, columns = predicted label)")
    print(f"{'':<17}" + "".join(f"{c:>12}" for c in CLASS_NAMES) + f"{'reviews':>10}")
    for c, row in zip(CLASS_NAMES, cm):
        print(f"{c:<17}" + "".join(f"{100 * v / sum(row):>11.1f}%" for v in row) + f"{sum(row):>10,.0f}")


# prints the training and testing reports of both models
def print_tables(results, seeds):
    for split, title in (("train", "TRAINING"), ("test", "TESTING")):
        for model_name in LABELS:
            print_report([results[model_name][s] for s in seeds], model_name, split, title)


# runs every seed for both models (or loads the saved ones), then prints the tables
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+",
                   default=list(range(FINAL_SEED_START, FINAL_SEED_START + FINAL_N)))
    p.add_argument("--resume", action="store_true", help="reuse runs that are already saved")
    p.add_argument("--out", default=OUT_DIR, help="folder for the results of this script")
    args = p.parse_args()
    # never write into the stored results
    if os.path.realpath(args.out).startswith(os.path.realpath(FINAL_DIR)):
        print("!!! --out is inside results/final, which is never overwritten.")
        return

    train_ds, val_ds, test_ds, embedding_matrix, feature_dim = build_datasets(True, DEFAULT_TAGGER)
    prop_data = (train_ds, val_ds, test_ds)
    data = {"proposed": prop_data, "baseline": tuple(strip_features(d) for d in prop_data)}

    results = {name: {} for name in LABELS}
    total, k, mismatches = len(args.seeds) * len(LABELS), 0, []
    for seed in args.seeds:
        for model_name, label in LABELS.items():
            k += 1
            folder = os.path.join(args.out, label, f"seed_{seed}")
            path = os.path.join(folder, "metrics_splits.json")
            if args.resume and os.path.exists(path):
                with open(path, encoding="utf-8") as f:
                    result = json.load(f)
                print(f"run {k}/{total}: {label} seed {seed} loaded from disk", flush=True)
            else:
                t0 = time.time()
                result = run_one(model_name, data[model_name], embedding_matrix,
                                 feature_dim if model_name == "proposed" else 0, seed)
                os.makedirs(folder, exist_ok=True)
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(result, f, indent=2)
                print(f"run {k}/{total}: {label} seed {seed} | macro F1 train {result['train']['macro_f1']:.4f} "
                      f"val {result['val']['macro_f1']:.4f} test {result['test']['macro_f1']:.4f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
            if not check_against_stored(label, seed, result):
                mismatches.append((label, seed))
            results[model_name][seed] = result

    print_tables(results, args.seeds)
    if mismatches:
        print(f"\n!!! Test results differ from results/final for: {mismatches}")
    else:
        print(f"\nCheck passed: the test confusion matrix of all {total} runs is identical to results/final.")


if __name__ == "__main__":
    main()
