# Reads the 30 saved final runs of each model and prints the confusion matrices, metrics and t-tests.
# Also saves the figures (PNG) and a per-run macro F1 table (CSV). Trains nothing.
import argparse
import csv
import glob
import itertools
import json
import math
import os
import statistics

import matplotlib

matplotlib.use("Agg")  # headless backend
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats as spstats

from run_experiment import CHOSEN_REG, results_dir
from tokenization import DEFAULT_TAGGER

CLASS_NAMES = ["Negative", "Neutral", "Positive"]
DEFAULT_MODELS = ["baseline", "proposed-projection"]
OVERALL_KEYS = ["accuracy", "macro_averaged_accuracy", "macro_precision", "macro_recall",
                "macro_f1", "weighted_precision", "weighted_recall", "weighted_f1"]
BENCHMARK_F1 = 0.84  # Cosme & De Leon (2024), weighted F1, test-set only

# Metrics compared in the paired t-tests (proposed vs baseline).
HYPOTHESIS1_KEYS = [("accuracy", "Accuracy"), ("macro_precision", "Macro Precision"),
                    ("macro_recall", "Macro Recall"), ("macro_f1", "Macro F1")]


# reads the saved metrics.json of every seed for one model
def load_runs(tagger: str, label: str, split: str):
    filename = "metrics.json" if split == "test" else "metrics_val.json"
    pattern = os.path.join(results_dir(tagger, CHOSEN_REG, split), label, "seed_*", filename)
    files = sorted(glob.glob(pattern))
    runs = []
    for path in files:
        with open(path, encoding="utf-8") as f:
            runs.append(json.load(f))
    return runs


# confusion matrix averaged over the runs (rows = true label, columns = predicted)
def mean_confusion_matrix(runs) -> np.ndarray:
    return np.array([r["confusion_matrix"] for r in runs], dtype=float).mean(axis=0)


# TP, FP, FN, TN and precision/recall/F1 of each class, taken from the confusion matrix
def per_class_breakdown(cm: np.ndarray) -> list[dict]:
    total = cm.sum()
    rows = []
    for i, name in enumerate(CLASS_NAMES):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = total - tp - fn - fp
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        rows.append({"class": name, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                     "precision": precision, "recall": recall, "f1": f1})
    return rows


# mean and SD of each overall metric across the runs
def overall_stats(runs) -> dict:
    return {k: (statistics.mean(r[k] for r in runs),
                statistics.stdev(r[k] for r in runs) if len(runs) > 1 else 0.0)
            for k in OVERALL_KEYS}


# maps seed -> score, so two models can be paired by seed
def by_seed(runs, key: str) -> dict:
    return {r["config"]["seed"]: r[key] for r in runs}


# Shapiro-Wilk normality test (gives nan if it cannot be computed)
def shapiro_wilk(values) -> tuple[float, float]:
    if len(values) < 3 or len(set(values)) < 2:
        return float("nan"), float("nan")
    w, p = spstats.shapiro(values)
    return float(w), float(p)


# 95% confidence interval of a mean (t-distribution)
def mean_ci95(values) -> tuple[float, float]:
    n = len(values)
    mean_v = statistics.mean(values)
    half = (spstats.t.ppf(0.975, n - 1) * statistics.stdev(values) / math.sqrt(n)) if n > 1 else 0.0
    return mean_v - half, mean_v + half


# paired t-test of model A vs model B, matched by seed, with CI and number of wins
def paired_comparison(label_a: str, runs_a, label_b: str, runs_b, key: str = "macro_f1") -> dict:
    a_by_seed, b_by_seed = by_seed(runs_a, key), by_seed(runs_b, key)
    seeds = sorted(set(a_by_seed) & set(b_by_seed))
    a = [a_by_seed[s] for s in seeds]
    b = [b_by_seed[s] for s in seeds]
    diffs = [x - y for x, y in zip(a, b)]
    n = len(diffs)
    mean_d = statistics.mean(diffs)
    wins = sum(1 for d in diffs if d > 0)
    t, p_two = spstats.ttest_rel(a, b)
    p_one = p_two / 2 if t > 0 else 1 - p_two / 2
    half = (spstats.t.ppf(0.975, n - 1) * statistics.stdev(diffs) / math.sqrt(n)) if n > 1 else 0.0
    return {"label_a": label_a, "label_b": label_b, "key": key, "seeds": seeds, "n": n,
            "mean_diff": mean_d, "ci": (mean_d - half, mean_d + half), "wins": wins,
            "t": t, "p_two": p_two, "p_one": p_one, "shapiro": shapiro_wilk(diffs)}


# Holm-Bonferroni correction for several p-values (rank and threshold of each)
def holm_bonferroni(named_pvalues: list[tuple[str, float]], alpha: float = 0.05) -> list[dict]:
    n = len(named_pvalues)
    order = sorted(range(n), key=lambda i: named_pvalues[i][1])
    rows = [None] * n
    stopped = False
    for rank, i in enumerate(order):
        name, p = named_pvalues[i]
        threshold = alpha / (n - rank)
        reject = (not stopped) and (p < threshold)
        stopped = stopped or not reject
        rows[i] = {"name": name, "p": p, "rank": rank + 1, "threshold": threshold, "reject": reject}
    return rows


# one-sample t-test of a model's scores against the 0.84 benchmark
def one_sample_vs_benchmark(label: str, runs, key: str = "weighted_f1") -> dict:
    values = [r[key] for r in runs]
    n = len(values)
    mean_v = statistics.mean(values)
    t, p_two = spstats.ttest_1samp(values, BENCHMARK_F1)
    p_one = p_two / 2 if t > 0 else 1 - p_two / 2
    return {"label": label, "key": key, "n": n, "mean": mean_v,
            "diff": mean_v - BENCHMARK_F1, "t": t, "p_two": p_two, "p_one": p_one,
            "ci": mean_ci95(values), "shapiro": shapiro_wilk(values)}


# per-class precision, recall and F1 averaged over the runs, with SD
def per_class_mean_of_runs(runs) -> list[dict]:
    out = []
    for name in CLASS_NAMES:
        row = {"class": name, "support": runs[0]["per_class"][name]["support"]}
        for metric, key in (("precision", "precision"), ("recall", "recall"), ("f1", "f1-score")):
            vals = [r["per_class"][name][key] for r in runs]
            row[metric] = statistics.mean(vals)
            row[metric + "_sd"] = statistics.stdev(vals) if len(vals) > 1 else 0.0
        out.append(row)
    return out


# prints the per-class report using the mean over the runs
def print_classification_report(label: str, runs) -> None:
    rows = per_class_mean_of_runs(runs)
    stats = overall_stats(runs)
    n_test = runs[0]["n_test"]
    print(f"\nclassification report -- {label}, mean over {len(runs)} runs")
    print(f"{'':14s}{'precision':>11}{'recall':>9}{'f1-score':>10}{'support':>9}")
    for r in rows:
        print(f"{r['class']:14s}{r['precision']:11.4f}{r['recall']:9.4f}{r['f1']:10.4f}{r['support']:9.0f}")
    print()
    print(f"{'accuracy':14s}{'':11s}{'':9s}{stats['accuracy'][0]:10.4f}{n_test:9d}")
    print(f"{'macro avg':14s}{stats['macro_precision'][0]:11.4f}{stats['macro_recall'][0]:9.4f}"
          f"{stats['macro_f1'][0]:10.4f}{n_test:9d}")
    print(f"{'weighted avg':14s}{stats['weighted_precision'][0]:11.4f}{stats['weighted_recall'][0]:9.4f}"
          f"{stats['weighted_f1'][0]:10.4f}{n_test:9d}")
    print(f"\nper-class standard deviation over {len(runs)} runs")
    print(f"{'':14s}{'precision':>11}{'recall':>9}{'f1-score':>10}")
    for r in rows:
        print(f"{r['class']:14s}{r['precision_sd']:11.4f}{r['recall_sd']:9.4f}{r['f1_sd']:10.4f}")


# bar chart of F1 per class for each model
def plot_per_class_f1(all_runs: dict, out_path: str) -> None:
    labels = list(all_runs)
    x = np.arange(len(CLASS_NAMES))
    width = 0.8 / len(labels)
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for i, label in enumerate(labels):
        rows = per_class_mean_of_runs(all_runs[label])
        means = [r["f1"] for r in rows]
        errs = [r["f1_sd"] for r in rows]
        pos = x + (i - (len(labels) - 1) / 2) * width
        bars = ax.bar(pos, means, width, yerr=errs, capsize=3, label=label)
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(CLASS_NAMES)
    ax.set_ylabel("F1-score")
    ax.set_title("F1-score per class (mean of 30 runs, error bars = SD)")
    ax.set_ylim(0, 1.0)
    ax.legend()
    fig.tight_layout(); fig.savefig(out_path, dpi=200); plt.close(fig)


# bar chart of weighted F1 per model, with the 0.84 benchmark line
def plot_weighted_f1_vs_benchmark(all_runs: dict, out_path: str) -> None:
    labels = list(all_runs)
    means = [statistics.mean(r["weighted_f1"] for r in all_runs[l]) for l in labels]
    sds = [statistics.stdev(r["weighted_f1"] for r in all_runs[l]) for l in labels]
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    bars = ax.bar(labels, means, yerr=sds, capsize=4, color="#4C72B0")
    ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=9)
    ax.axhline(BENCHMARK_F1, linestyle="--", color="crimson",
               label=f"Cosme & De Leon (2024) weighted F1 = {BENCHMARK_F1}")
    ax.set_ylabel("Weighted F1-score")
    ax.set_title("Overall weighted F1 (mean of 30 runs, error bars = SD)")
    ax.set_ylim(0, 1.0)
    ax.legend(fontsize=8)
    plt.setp(ax.get_xticklabels(), rotation=10, ha="right")
    fig.tight_layout(); fig.savefig(out_path, dpi=200); plt.close(fig)


# macro F1 of every run, one line per model
def plot_runs_line(all_runs: dict, out_path: str) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for label, runs in all_runs.items():
        pairs = sorted((r["config"]["seed"], r["macro_f1"]) for r in runs)
        ax.plot(range(1, len(pairs) + 1), [v for _, v in pairs], marker="o", markersize=3.5, label=label)
    ax.set_xlabel("Run number (seeds 1000-1029)")
    ax.set_ylabel("Macro F1-score")
    ax.set_title("Macro F1 per independent run")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out_path, dpi=200); plt.close(fig)


# boxplot of macro F1 across the runs
def plot_runs_box(all_runs: dict, out_path: str) -> None:
    labels = list(all_runs)
    data = [[r["macro_f1"] for r in all_runs[l]] for l in labels]
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    ax.boxplot(data, tick_labels=labels, showmeans=True)
    ax.set_ylabel("Macro F1-score")
    ax.set_title("Distribution of macro F1 across 30 runs")
    ax.grid(alpha=0.3, axis="y")
    plt.setp(ax.get_xticklabels(), rotation=10, ha="right")
    fig.tight_layout(); fig.savefig(out_path, dpi=200); plt.close(fig)


# saves the macro F1 of every run as a CSV, with mean and SD at the end
def save_per_run_table(all_runs: dict, out_path: str) -> None:
    labels = list(all_runs)
    by_label = {l: {r["config"]["seed"]: r["macro_f1"] for r in all_runs[l]} for l in labels}
    seeds = sorted(set().union(*(set(v) for v in by_label.values())))
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["run", "seed"] + labels)
        for i, s in enumerate(seeds, start=1):
            writer.writerow([i, s] + [f"{by_label[l][s]:.4f}" if s in by_label[l] else "" for l in labels])
        writer.writerow(["mean", ""] + [f"{statistics.mean(by_label[l].values()):.4f}" for l in labels])
        writer.writerow(["sd", ""] + [f"{statistics.stdev(by_label[l].values()):.4f}" for l in labels])


# draws one confusion matrix heatmap (counts or row percentages)
def plot_matrix(cm: np.ndarray, title: str, out_path: str, as_percent: bool) -> None:
    data = cm / cm.sum(axis=1, keepdims=True) * 100 if as_percent else cm
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(data, cmap="Blues")
    ax.set_xticks(range(3)); ax.set_xticklabels(CLASS_NAMES)
    ax.set_yticks(range(3)); ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title)
    vmax = data.max()
    for i in range(3):
        for j in range(3):
            text = f"{data[i, j]:.1f}%" if as_percent else f"{data[i, j]:.1f}"
            ax.text(j, i, text, ha="center", va="center",
                    color="white" if data[i, j] > vmax / 2 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


# draws the confusion matrices of the models next to each other
def plot_side_by_side(matrices: dict, out_path: str, as_percent: bool) -> None:
    n = len(matrices)
    fig, axes = plt.subplots(1, n, figsize=(4.6 * n, 4.6))
    axes = [axes] if n == 1 else list(axes)
    for ax, (label, cm) in zip(axes, matrices.items()):
        data = cm / cm.sum(axis=1, keepdims=True) * 100 if as_percent else cm
        im = ax.imshow(data, cmap="Blues")
        ax.set_xticks(range(3)); ax.set_xticklabels(CLASS_NAMES)
        ax.set_yticks(range(3)); ax.set_yticklabels(CLASS_NAMES)
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
        ax.set_title(label)
        vmax = data.max()
        for i in range(3):
            for j in range(3):
                text = f"{data[i, j]:.1f}%" if as_percent else f"{data[i, j]:.1f}"
                ax.text(j, i, text, ha="center", va="center",
                        color="white" if data[i, j] > vmax / 2 else "black")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


# loads the runs, prints the results, saves the figures and runs the statistical tests
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tagger", default=DEFAULT_TAGGER)
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS,
                   help="results-folder names, e.g. baseline proposed-projection proposed-projection-morph")
    p.add_argument("--out", default=None, help="output folder (default: results/.../analysis/)")
    args = p.parse_args()

    # figures and the per-run table are saved in an analysis folder next to the results
    out_dir = args.out or os.path.join(results_dir(args.tagger, CHOSEN_REG, args.split), "analysis")
    os.makedirs(out_dir, exist_ok=True)

    split_label = "VALIDATION" if args.split == "val" else "TEST"
    matrices = {}
    all_runs = {}

    # for each model: load its runs, print the confusion matrix and the metrics, draw the matrices
    for label in args.models:
        runs = load_runs(args.tagger, label, args.split)
        if not runs:
            print(f"!!! no saved runs for '{label}' under {args.tagger}/{args.split} -- skipping")
            continue
        all_runs[label] = runs

        n = len(runs)
        cm = mean_confusion_matrix(runs)
        rows = per_class_breakdown(cm)
        stats = overall_stats(runs)
        matrices[label] = cm

        print(f"\n{'=' * 72}\n{label}  ({n} runs)\n{'=' * 72}")
        print(f"mean confusion matrix (avg reviews per run; rows=true, cols=pred; {CLASS_NAMES}):")
        for i, name in enumerate(CLASS_NAMES):
            print(f"  {name:9s} " + "  ".join(f"{v:7.1f}" for v in cm[i]))

        print(f"\n{'class':10s}{'TP':>8}{'FP':>8}{'FN':>8}{'TN':>8}{'precision':>11}{'recall':>9}{'F1':>8}")
        for r in rows:
            print(f"{r['class']:10s}{r['tp']:8.1f}{r['fp']:8.1f}{r['fn']:8.1f}{r['tn']:8.1f}"
                  f"{r['precision']:11.4f}{r['recall']:9.4f}{r['f1']:8.4f}")

        print(f"\noverall (mean +/- sd over {n} runs):")
        for k, (mean, sd) in stats.items():
            print(f"  {k:24s} {mean:.4f} +/- {sd:.4f}")

        print_classification_report(label, runs)

        plot_matrix(cm, f"{label} -- mean confusion matrix ({n} runs)",
                   os.path.join(out_dir, f"{label}_confusion_counts.png"), as_percent=False)
        plot_matrix(cm, f"{label} -- mean confusion matrix (row %)",
                   os.path.join(out_dir, f"{label}_confusion_pct.png"), as_percent=True)

    # side-by-side confusion matrices of the two models
    if len(matrices) > 1:
        plot_side_by_side(matrices, os.path.join(out_dir, "confusion_comparison_pct.png"), as_percent=True)
        plot_side_by_side(matrices, os.path.join(out_dir, "confusion_comparison_counts.png"), as_percent=False)

    # comparison figures and the per-run table
    if all_runs:
        plot_per_class_f1(all_runs, os.path.join(out_dir, "f1_per_class.png"))
        plot_weighted_f1_vs_benchmark(all_runs, os.path.join(out_dir, "weighted_f1_overall.png"))
        plot_runs_line(all_runs, os.path.join(out_dir, "macro_f1_per_run.png"))
        plot_runs_box(all_runs, os.path.join(out_dir, "macro_f1_boxplot.png"))
        save_per_run_table(all_runs, os.path.join(out_dir, "per_run_macro_f1.csv"))

    # -- statistical comparisons (paired t-tests between every pair of models loaded) --
    # When "baseline" is one of the two, it is always the SECOND argument (the
    # subtrahend), so mean_diff = proposed - baseline and the one-tailed test
    # tests Ha: "the calamanCy-enhanced model outperforms the baseline".
    # Pairs not involving baseline have no hypothesis-mandated direction; the
    # one-tailed p shown for those is purely descriptive (label order as given).
    # paired t-tests between the models
    if len(all_runs) > 1:
        print(f"\n{'=' * 72}\nSTATISTICAL COMPARISONS\n{'=' * 72}")
        for x, y in itertools.combinations(all_runs.items(), 2):
            (la, ra), (lb, rb) = (y, x) if x[0] == "baseline" else (x, y)
            primary = {"baseline", "proposed-projection"} == {la, lb}

            # the main comparison (calamanCy vs baseline): four metrics, one-tailed, with Holm correction
            if primary:
                # All four metrics, one-tailed, Holm-Bonferroni corrected across the family
                # since four tests are run under one hypothesis.
                tests = [paired_comparison(la, ra, lb, rb, key) for key, _ in HYPOTHESIS1_KEYS]
                hb = holm_bonferroni([(disp, t["p_one"]) for (key, disp), t in zip(HYPOTHESIS1_KEYS, tests)])

                print(f"\nHypothesis 1 -- paired t-test ({la} - {lb}), {split_label}, "
                      f"one-tailed, Holm-Bonferroni corrected across 4 metrics:")
                for (key, disp), t, hbr in zip(HYPOTHESIS1_KEYS, tests, hb):
                    verdict = "Reject H0" if hbr["reject"] else "Fail to reject H0"
                    ci_text = f"[{t['ci'][0]:+.4f}, {t['ci'][1]:+.4f}]"
                    sw, sp = t["shapiro"]
                    print(f"  {disp:<16} mean diff {t['mean_diff']:+.4f} | wins {t['wins']}/{t['n']} "
                          f"| t={t['t']:.3f} | one-tailed p={t['p_one']:.4f} | rank {hbr['rank']} "
                          f"| threshold {hbr['threshold']:.4f} | {verdict}")
                    print(f"  {'':<16} 95% CI of diff {ci_text} | Shapiro-Wilk of the "
                          f"{t['n']} differences: W={sw:.4f}, p={sp:.4f}")
                continue

            tag = "secondary -- no hypothesis-mandated direction"
            c = paired_comparison(la, ra, lb, rb, "macro_f1")
            cw = paired_comparison(la, ra, lb, rb, "weighted_f1")
            print(f"\nPaired comparison ({la} - {lb}), {split_label} macro F1 [{tag}]:")
            print(f"  n = {c['n']} matched seeds | mean diff = {c['mean_diff']:+.4f} "
                  f"| {la} wins {c['wins']}/{c['n']}")
            print(f"  95% CI of the difference: [{c['ci'][0]:+.4f}, {c['ci'][1]:+.4f}]")
            print(f"  paired t-test: t={c['t']:.3f}, two-sided p={c['p_two']:.4f}, "
                  f"one-tailed p ({la} > {lb})={c['p_one']:.4f}")
            print(f"  (secondary) weighted F1 mean diff = {cw['mean_diff']:+.4f}, "
                  f"two-sided p={cw['p_two']:.4f}")

    # -- one-sample t-test vs the Cosme & De Leon (2024) benchmark (test set only) --
    # one-sample t-test against the 0.84 benchmark (test split only)
    if args.split == "test":
        print(f"\nOne-sample t-test vs Cosme & De Leon (2024) benchmark, weighted F1 = {BENCHMARK_F1}:")
        print("  one-tailed direction tested: mean > 0.84 (does the model outperform the benchmark?)")
        for label, runs in all_runs.items():
            o = one_sample_vs_benchmark(label, runs)
            ci_text = f"[{o['ci'][0]:.4f}, {o['ci'][1]:.4f}]"
            sw, sp = o["shapiro"]
            print(f"  {label:<28} n={o['n']:>2}  mean={o['mean']:.4f}  "
                  f"diff={o['diff']:+.4f}  t={o['t']:.3f}  two-sided p={o['p_two']:.4g}  "
                  f"one-tailed p={o['p_one']:.4g}")
            print(f"  {'':<28} 95% CI of mean weighted F1 {ci_text} | Shapiro-Wilk of the "
                  f"{o['n']} scores: W={sw:.4f}, p={sp:.4f}")
    else:
        print("\n(Benchmark test skipped on validation -- it is a test-set number.)")

    print(f"\nSaved figures and the per-run table to {out_dir}/")


if __name__ == "__main__":
    main()
