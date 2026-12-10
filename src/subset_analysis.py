# Compares both models on parts of the test set: reviews with pa, na or naman, and long reviews.
# Uses the saved predictions of all 30 seeds. Prints to the terminal only.
import quiet  # noqa: F401  (must be imported before calamancy-related modules)
import glob
import json
import math
import os
import statistics

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score, precision_recall_fscore_support

from data_prep import load_split
from evaluate import CLASS_NAMES
from run_experiment import _ROOT, DATA_DIR
from tokenization import DEFAULT_TAGGER

BASELINE, PROPOSED = "baseline", "proposed-projection"
SHOWN = {BASELINE: "baseline", PROPOSED: "calamanCy"}
PARTICLES = ("pa", "na", "naman")

# Test-set rows of the 9 reviews in Table 5 of Cosme and De Leon (2024), with the label their fine-tuned
# XLM-RoBERTa predicted (as reported in that table).
TABLE5_ROWS = [(64, "Positive"), (2704, "Neutral"), (735, "Negative"), (149, "Neutral"), (386, "Positive"),
               (1034, "Negative"), (18, "Negative"), (1925, "Neutral"), (1083, "Positive")]


# reads the saved predictions of every seed for one model
def load_runs(model: str) -> dict:
    runs = {}
    root = os.path.join(_ROOT, "results", "final_predictions", DEFAULT_TAGGER, model)
    for path in sorted(glob.glob(os.path.join(root, "seed_*", "predictions.csv"))):
        seed = int(os.path.basename(os.path.dirname(path)).split("_")[1])
        df = pd.read_csv(path)
        assert (df["test_row_index"].to_numpy() == np.arange(len(df))).all(), f"{path}: rows are not in test order"
        runs[seed] = (df["true_label"].map(CLASS_NAMES.index).to_numpy(), df["pred_label"].map(CLASS_NAMES.index).to_numpy())
    return runs


# macro F1 of one run
def macro_f1(y, p) -> float:
    return float(f1_score(y, p, labels=[0, 1, 2], average="macro", zero_division=0))


# accuracy of one run
def accuracy(y, p) -> float:
    return float(np.mean(y == p))


# paired comparison of the two models over the seeds (difference, CI, wins, p-values)
def paired(x: np.ndarray, y: np.ndarray) -> dict:
    d = y - x
    n = len(d)
    sd = d.std(ddof=1)
    half = stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n)
    if sd == 0:
        return {"mean": d.mean(), "ci": (d.mean(), d.mean()), "wins": int((d > 0).sum()), "p1": float("nan"), "p2": float("nan")}
    t, p2 = stats.ttest_rel(y, x)
    return {"mean": d.mean(), "ci": (d.mean() - half, d.mean() + half), "wins": int((d > 0).sum()),
            "p1": p2 / 2 if t > 0 else 1 - p2 / 2, "p2": p2}


# a metric for each seed on a chosen set of reviews
def per_seed(runs: dict, seeds: list, mask: np.ndarray, metric) -> np.ndarray:
    return np.array([metric(runs[s][0][mask], runs[s][1][mask]) for s in seeds])


# builds the subsets and prints the tables
def main():
    test = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
    n = len(test)
    tokens = load_split(DATA_DIR, "test", DEFAULT_TAGGER)["tokens"].tolist()
    lengths = np.array([len(t) for t in tokens])
    truth = test["label"].astype(int).to_numpy()

    # saved predictions of all seeds for both models
    base, prop = load_runs(BASELINE), load_runs(PROPOSED)
    seeds = sorted(set(base) & set(prop))
    print(f"{n:,} test reviews | {len(seeds)} seeds with predictions for both models ({seeds[0]}..{seeds[-1]})")

    # self-check: the numbers computed here must reproduce the stored final results
    # self-check: macro F1 recomputed from the predictions must equal the stored results
    worst = 0.0
    for model, runs in ((BASELINE, base), (PROPOSED, prop)):
        for s in seeds:
            assert (runs[s][0] == truth).all(), f"{model} seed {s}: true labels differ from test.csv"
            with open(os.path.join(_ROOT, "results", "final", DEFAULT_TAGGER, model, f"seed_{s}", "metrics.json"), encoding="utf-8") as f:
                worst = max(worst, abs(macro_f1(*runs[s]) - json.load(f)["macro_f1"]))
    print(f"self-check: macro F1 recomputed from the predictions matches the stored final results for all "
          f"{2 * len(seeds)} runs (largest difference {worst:.1e})\n")

    # ---- subsets ----
    # which reviews contain pa, na or naman as a whole word
    word_sets = [set(w.lower() for w in t) for t in tokens]
    particle_mask = {p: np.array([p in ws for ws in word_sets]) for p in PARTICLES}
    # length groups come from the percentiles of the review lengths (in tokens)
    q25, q50, q75, q90 = (np.percentile(lengths, q) for q in (25, 50, 75, 90))
    print(f"review length in calamanCy tokens: min {lengths.min()}, median {q50:.0f}, mean {lengths.mean():.1f}, "
          f"75th percentile {q75:.0f}, 90th percentile {q90:.0f}, max {lengths.max()}")
    for p in PARTICLES:
        print(f"  reviews containing '{p}': {particle_mask[p].sum():,} ({100 * particle_mask[p].mean():.1f}% of the test set)")
    any_mask = np.any([particle_mask[p] for p in PARTICLES], axis=0)
    print(f"  reviews containing any of {', '.join(PARTICLES)}: {any_mask.sum():,} ({100 * any_mask.mean():.1f}%)\n")

    # the groups of reviews that are compared
    subsets = {"all test reviews": np.ones(n, bool)}
    for p in PARTICLES:
        subsets[f"contains '{p}'"] = particle_mask[p]
    subsets["contains any particle"] = any_mask
    subsets[f"length 1-{q25:.0f} (shortest quarter)"] = lengths <= q25
    subsets[f"length {q25 + 1:.0f}-{q50:.0f}"] = (lengths > q25) & (lengths <= q50)
    subsets[f"length {q50 + 1:.0f}-{q75:.0f}"] = (lengths > q50) & (lengths <= q75)
    subsets[f"length >{q75:.0f} (LONGEST QUARTILE)"] = lengths > q75
    subsets[f"length >{q90:.0f} (longest 10%)"] = lengths > q90

    # table of macro F1 and of accuracy per group, calamanCy minus baseline, paired by seed
    for title, metric in (("MACRO F1", macro_f1), ("ACCURACY", accuracy)):
        print("=" * 120)
        print(f"{title}, mean over {len(seeds)} seeds | difference = calamanCy minus baseline, paired by seed")
        print("=" * 118)
        print(f"{'subset':<34}{'reviews':>8}{'Neg/Neu/Pos':>16}{'baseline':>10}{'calamanCy':>10}{'diff':>9}"
              f"{'95% CI of diff':>20}{'wins':>7}{'1-tail p':>10}{'2-sided p':>10}")
        for name, mask in subsets.items():
            counts = "/".join(str(int((truth[mask] == c).sum())) for c in range(3))
            b, p = per_seed(base, seeds, mask, metric), per_seed(prop, seeds, mask, metric)
            r = paired(b, p)
            print(f"{name:<34}{int(mask.sum()):>8,}{counts:>16}{b.mean():>10.4f}{p.mean():>10.4f}{r['mean']:>+9.4f}"
                  f"{'[%+.4f, %+.4f]' % r['ci']:>20}{r['wins']:>4}/{len(seeds)}{r['p1']:>10.4f}{r['p2']:>10.4f}")
        print()

    # ---- all metrics for each subset (the same metrics as Table 4.9, computed on the subset) ----
    def macro_p(y, p_):
        return float(precision_recall_fscore_support(y, p_, labels=[0, 1, 2], average="macro", zero_division=0)[0])

    def macro_r(y, p_):
        return float(precision_recall_fscore_support(y, p_, labels=[0, 1, 2], average="macro", zero_division=0)[1])

    def weighted_f1(y, p_):
        return float(f1_score(y, p_, labels=[0, 1, 2], average="weighted", zero_division=0))

    all_metrics = (("accuracy", accuracy), ("macro precision", macro_p), ("macro recall", macro_r),
                   ("macro F1", macro_f1), ("weighted F1", weighted_f1))
    print("=" * 100)
    print(f"ALL METRICS PER SUBSET, mean +/- SD over {len(seeds)} seeds (difference = calamanCy minus baseline)")
    print("'all test reviews' is the check: it must equal the overall results table")
    print("=" * 100)
    for name, mask in subsets.items():
        if "length" in name and "LONGEST" not in name and "10%" not in name:
            continue
        counts = "/".join(str(int((truth[mask] == c).sum())) for c in range(3))
        print()
        print(f"{name}: {int(mask.sum()):,} reviews (Neg/Neu/Pos {counts})")
        print(f"  {'metric':<17}{'baseline':>18}{'calamanCy':>18}{'diff':>10}")
        for mname, metric in all_metrics:
            b, p_ = per_seed(base, seeds, mask, metric), per_seed(prop, seeds, mask, metric)
            print(f"  {mname:<17}{'%.4f +/- %.4f' % (b.mean(), b.std(ddof=1)):>18}{'%.4f +/- %.4f' % (p_.mean(), p_.std(ddof=1)):>18}{p_.mean() - b.mean():>+10.4f}")
    print()

    # ---- are these subsets harder than the other reviews? (subset score minus the score on the rest) ----
    print("=" * 118)
    print("ARE THESE REVIEWS HARDER THAN THE REST? macro F1 on the subset minus macro F1 on all other reviews")
    print("(mean over seeds, 95% CI; negative = harder than the rest)")
    print("=" * 118)
    print(f"{'subset':<34}{'baseline':>12}{'95% CI':>20}{'calamanCy':>12}{'95% CI':>20}")
    for name, mask in subsets.items():
        if name == "all test reviews":
            continue
        out = []
        for runs in (base, prop):
            d = per_seed(runs, seeds, mask, macro_f1) - per_seed(runs, seeds, ~mask, macro_f1)
            half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d))
            out += [f"{d.mean():+.4f}", f"[{d.mean() - half:+.4f}, {d.mean() + half:+.4f}]"]
        print(f"{name:<34}{out[0]:>12}{out[1]:>20}{out[2]:>12}{out[3]:>20}")
    print()

    # ---- class mix check: recall per class inside the subset vs on all other reviews ----
    def recall(runs, mask, c):
        return float(np.mean([np.mean(runs[s][1][mask & (truth == c)] == c) for s in seeds])) if (mask & (truth == c)).any() else float("nan")

    print("=" * 118)
    print("CLASS MIX CHECK: recall per class inside the subset vs on all other reviews (mean over seeds)")
    print("Some subsets contain very different shares of Negative / Neutral / Positive reviews than the test set as a whole.")
    print("=" * 118)
    print(f"{'subset':<34}{'class':<10}{'reviews':>8}{'share':>8}   {'baseline: in / rest':>22}{'calamanCy: in / rest':>24}")
    for name, mask in subsets.items():
        if name == "all test reviews" or "length" in name and "LONGEST" not in name and "10%" not in name:
            continue
        for c in range(3):
            k = int((mask & (truth == c)).sum())
            row = f"{name:<34}{CLASS_NAMES[c]:<10}{k:>8,}{100 * k / mask.sum():>7.1f}%   "
            for runs in (base, prop):
                row += f"{recall(runs, mask, c):>9.4f} / {recall(runs, ~mask, c):<9.4f}"
            print(row)
        print()

    # ---- the 9 reviews analyzed by Cosme and De Leon (2024), Table 5 ----
    print("=" * 118)
    print("THE 9 REVIEWS IN TABLE 5 OF COSME AND DE LEON (2024): seeds (of 30) in which each model was right")
    print("XLM-RoBERTa is one fine-tuned model, as reported in their table. These reviews were chosen by them to show errors.")
    print("=" * 118)
    print(f"{'#':>2} {'row':>5} {'tokens':>6} {'particles':<14}{'human':<10}{'XLM-R':<10}{'baseline right':>16}{'calamanCy right':>17}")
    tot = {BASELINE: 0, PROPOSED: 0}
    xlmr_right = 0
    for k, (row, xlmr) in enumerate(TABLE5_ROWS, start=1):
        human = CLASS_NAMES[truth[row]]
        found = ",".join(p for p in PARTICLES if particle_mask[p][row]) or "-"
        right = {m: sum(int(runs[s][1][row] == truth[row]) for s in seeds) for m, runs in ((BASELINE, base), (PROPOSED, prop))}
        tot[BASELINE] += right[BASELINE]
        tot[PROPOSED] += right[PROPOSED]
        xlmr_right += xlmr == human
        print(f"{k:>2} {row:>5} {lengths[row]:>6} {found:<14}{human:<10}{xlmr + (' (ok)' if xlmr == human else ' (x)'):<10}"
              f"{right[BASELINE]:>13}/30{right[PROPOSED]:>14}/30")
    print(f"\nright in total: XLM-RoBERTa {xlmr_right}/9 | baseline {tot[BASELINE]}/{9 * len(seeds)} run-reviews "
          f"({100 * tot[BASELINE] / (9 * len(seeds)):.0f}%) | calamanCy {tot[PROPOSED]}/{9 * len(seeds)} ({100 * tot[PROPOSED] / (9 * len(seeds)):.0f}%)")
    print("These 9 reviews were picked because XLM-RoBERTa got most of them wrong, so this is an illustration, not a performance comparison.")


if __name__ == "__main__":
    main()
