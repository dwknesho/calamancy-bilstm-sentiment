# Lists the test reviews that both models get wrong in the same way, from the saved predictions.
import argparse
import os
import sys

import pandas as pd

from evaluate import CLASS_NAMES
from run_experiment import _ROOT
from tokenization import DEFAULT_TAGGER

BASELINE = "baseline"
PROPOSED = "proposed-projection"


# reads the saved predictions of every seed for both models
def load_predictions(root: str) -> dict:
    found = {}
    for model in (BASELINE, PROPOSED):
        found[model] = {}
        model_dir = os.path.join(root, model)
        if not os.path.isdir(model_dir):
            continue
        for name in sorted(os.listdir(model_dir)):
            path = os.path.join(model_dir, name, "predictions.csv")
            if name.startswith("seed_") and os.path.exists(path):
                found[model][int(name.split("_")[1])] = pd.read_csv(path)
    shared = sorted(set(found[BASELINE]) & set(found[PROPOSED]))
    if not shared:
        raise SystemExit(f"No seeds with predictions.csv for both models under {root}")
    return {m: {s: found[m][s] for s in shared} for m in found}, shared


# checks that every run covers the same reviews in the same order
def check_same_rows(preds: dict, seeds: list) -> pd.DataFrame:
    base = preds[BASELINE][seeds[0]][["test_row_index", "review", "clean_review", "true_label"]]
    for model in preds:
        for seed in seeds:
            other = preds[model][seed][["test_row_index", "review", "clean_review", "true_label"]]
            if not base.equals(other):
                raise SystemExit(f"{model} seed {seed}: rows or true labels differ from the others")
    return base.reset_index(drop=True)


# formats a list of seeds for the csv
def seed_text(seeds) -> str:
    return " ".join(str(s) for s in seeds) if seeds else "-"


# finds reviews both models misclassify into the same cell, and reviews where only one model is wrong
def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser()
    p.add_argument("--tagger", default=DEFAULT_TAGGER)
    p.add_argument("--root", default=None,
                   help="predictions folder (default: results/final_predictions/<tagger>)")
    p.add_argument("--min-seeds", type=int, default=2,
                   help="a review counts when it happens in at least this many seeds, per model")
    args = p.parse_args()
    root = args.root or os.path.join(_ROOT, "results", "final_predictions", args.tagger)

    preds, seeds = load_predictions(root)
    base = check_same_rows(preds, seeds)
    n = len(base)
    print(f"{n} test reviews, seeds {seeds} for both models, threshold: >= {args.min_seeds} seeds")

    true = base["true_label"]
    # wrong[model][seed] / pred[model][seed] are aligned with base's rows.
    pred = {m: {s: preds[m][s]["pred_label"] for s in seeds} for m in preds}
    wrong = {m: {s: pred[m][s] != true for s in seeds} for m in preds}

    # ---- 1. same wrong cell, both models, >= min seeds each ----
    rows, counts, per_cell = [], {}, {}
    for t in CLASS_NAMES:
        for q in CLASS_NAMES:
            if t == q:
                continue
            cell = f"{t} -> {q}"
            in_cell = {m: {s: (true == t) & (pred[m][s] == q) for s in seeds} for m in preds}
            n_base = sum(in_cell[BASELINE][s].astype(int) for s in seeds)
            n_prop = sum(in_cell[PROPOSED][s].astype(int) for s in seeds)
            hit = base.index[(n_base >= args.min_seeds) & (n_prop >= args.min_seeds)]
            counts[cell] = len(hit)
            per_cell[cell] = []
            for i in hit:
                row = {"cell": cell, "test_row_index": base.at[i, "test_row_index"],
                       "review": base.at[i, "review"], "clean_review": base.at[i, "clean_review"],
                       "true_label": t, "pred_label": q,
                       "baseline_seeds": seed_text([s for s in seeds if in_cell[BASELINE][s][i]]),
                       "proposed_seeds": seed_text([s for s in seeds if in_cell[PROPOSED][s][i]])}
                rows.append(row)
                per_cell[cell].append(row)
    errors = pd.DataFrame(rows, columns=["cell", "test_row_index", "review", "clean_review",
                                         "true_label", "pred_label", "baseline_seeds", "proposed_seeds"])
    out1 = os.path.join(root, "errors_by_cell.csv")
    errors.to_csv(out1, index=False, encoding="utf-8")

    # ---- 2. one model right, the other wrong, >= min seeds ----
    rows2 = []
    right_count = {m: sum((~wrong[m][s]).astype(int) for s in seeds) for m in preds}
    wrong_count = {m: sum(wrong[m][s].astype(int) for s in seeds) for m in preds}
    directions = (("proposed right, baseline wrong", PROPOSED, BASELINE),
                  ("baseline right, proposed wrong", BASELINE, PROPOSED))
    disagreement_counts = {}
    for name, good, bad in directions:
        hit = base.index[(right_count[good] >= args.min_seeds) & (wrong_count[bad] >= args.min_seeds)]
        disagreement_counts[name] = len(hit)
        for i in hit:
            bad_seeds = [s for s in seeds if wrong[bad][s][i]]
            rows2.append({"direction": name, "test_row_index": base.at[i, "test_row_index"],
                          "review": base.at[i, "review"], "clean_review": base.at[i, "clean_review"],
                          "true_label": base.at[i, "true_label"],
                          "wrong_model_predictions": " ".join(
                              f"{s}:{pred[bad][s][i]}" for s in bad_seeds),
                          "right_model_seeds_correct": seed_text(
                              [s for s in seeds if not wrong[good][s][i]]),
                          "wrong_model_seeds_wrong": seed_text(bad_seeds)})
    disagreements = pd.DataFrame(rows2, columns=[
        "direction", "test_row_index", "review", "clean_review", "true_label",
        "wrong_model_predictions", "right_model_seeds_correct", "wrong_model_seeds_wrong"])
    out2 = os.path.join(root, "model_disagreements.csv")
    disagreements.to_csv(out2, index=False, encoding="utf-8")

    # ---- print ----
    print(f"\nReviews BOTH models misclassify into the same cell in >= {args.min_seeds} of {len(seeds)} seeds:")
    print(f"  {'cell (true -> predicted)':<28}{'reviews':>8}")
    for cell, c in counts.items():
        print(f"  {cell:<28}{c:>8}")
    print(f"  {'total':<28}{sum(counts.values()):>8}")
    for cell, items in per_cell.items():
        print(f"\n[{cell}]  {len(items)} reviews; first 5:")
        for r in items[:5]:
            print(f"  row {r['test_row_index']:>4} | baseline seeds {r['baseline_seeds']} | "
                  f"proposed seeds {r['proposed_seeds']} | {r['review']}")

    print(f"\nOne model right, the other wrong, in >= {args.min_seeds} of {len(seeds)} seeds:")
    for name, c in disagreement_counts.items():
        print(f"  {name:<34}{c:>6}")
    for name, _, _ in directions:
        items = disagreements[disagreements["direction"] == name].head(5)
        print(f"\n[{name}] first 5:")
        for _, r in items.iterrows():
            print(f"  row {r['test_row_index']:>4} | true {r['true_label']} | wrong: "
                  f"{r['wrong_model_predictions']} | {r['review']}")

    print(f"\nSaved {out1}\nSaved {out2}")


if __name__ == "__main__":
    main()
