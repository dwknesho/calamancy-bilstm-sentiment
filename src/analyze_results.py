"""
Aggregates the 30 saved per-seed test-set runs of each model into the
confusion matrix, per-class true/false positives and negatives, overall
metrics, and the paired/one-sample t-tests used in Chapter IV. Reads the
already-saved metrics.json files -- trains nothing.
"""
import argparse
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

# Ch3-A Hypothesis 1's metric scope: Accuracy, Precision, Recall, and F1-Score.
HYPOTHESIS1_KEYS = [("accuracy", "Accuracy"), ("macro_precision", "Macro Precision"),
                    ("macro_recall", "Macro Recall"), ("macro_f1", "Macro F1")]


def load_runs(tagger: str, label: str, split: str):
    filename = "metrics.json" if split == "test" else "metrics_val.json"
    pattern = os.path.join(results_dir(tagger, CHOSEN_REG, split), label, "seed_*", filename)
    files = sorted(glob.glob(pattern))
    runs = []
    for path in files:
        with open(path, encoding="utf-8") as f:
            runs.append(json.load(f))
    return runs


def mean_confusion_matrix(runs) -> np.ndarray:
    """(3, 3) counts, averaged over runs. Rows = true label, columns = predicted."""
    return np.array([r["confusion_matrix"] for r in runs], dtype=float).mean(axis=0)


def per_class_breakdown(cm: np.ndarray) -> list[dict]:
    """One-vs-rest TP/FP/FN/TN and precision/recall/F1 for each class, from the matrix."""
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


def overall_stats(runs) -> dict:
    return {k: (statistics.mean(r[k] for r in runs),
                statistics.stdev(r[k] for r in runs) if len(runs) > 1 else 0.0)
            for k in OVERALL_KEYS}


def by_seed(runs, key: str) -> dict:
    return {r["config"]["seed"]: r[key] for r in runs}


def paired_comparison(label_a: str, runs_a, label_b: str, runs_b, key: str = "macro_f1") -> dict:
    """Paired t-test between two models, matched by seed (not list order)."""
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
            "t": t, "p_two": p_two, "p_one": p_one}


def holm_bonferroni(named_pvalues: list[tuple[str, float]], alpha: float = 0.05) -> list[dict]:
    """Holm-Bonferroni step-down correction for one family of tests. Returns one row
    per input, in the ORIGINAL order, each with its rank (smallest p first), the
    adjusted threshold at that rank, and the verdict. Once one test fails its
    threshold, every test with a larger p also fails, regardless of its own
    threshold -- that's what makes this a step-down procedure, not independent
    per-test Bonferroni."""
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


def one_sample_vs_benchmark(label: str, runs, key: str = "weighted_f1") -> dict:
    """Ch3-F.4: one-sample t-test against the 0.84 benchmark. One-tailed direction
    tests mean > 0.84 ("outperforms"), per SOP3/Objective 3 -- see the note on
    hypothesis 2's wording in docs section 10."""
    values = [r[key] for r in runs]
    n = len(values)
    mean_v = statistics.mean(values)
    t, p_two = spstats.ttest_1samp(values, BENCHMARK_F1)
    p_one = p_two / 2 if t > 0 else 1 - p_two / 2
    return {"label": label, "key": key, "n": n, "mean": mean_v,
            "diff": mean_v - BENCHMARK_F1, "t": t, "p_two": p_two, "p_one": p_one}


def per_class_mean_of_runs(runs) -> list[dict]:
    """Per-class precision/recall/F1 averaged over runs (the same quantity the
    t-tests operate on), with sd. Differs slightly from deriving them from the
    mean confusion matrix."""
    out = []
    for name in CLASS_NAMES:
        row = {"class": name, "support": runs[0]["per_class"][name]["support"]}
        for metric, key in (("precision", "precision"), ("recall", "recall"), ("f1", "f1-score")):
            vals = [r["per_class"][name][key] for r in runs]
            row[metric] = statistics.mean(vals)
            row[metric + "_sd"] = statistics.stdev(vals) if len(vals) > 1 else 0.0
        out.append(row)
    return out


def print_classification_report(label: str, runs) -> None:
    """sklearn-style report using the mean of the per-run values."""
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


def plot_per_class_f1(all_runs: dict, out_path: str) -> None:
    """Grouped bar chart: F1 per class, one bar group per model."""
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


def plot_weighted_f1_vs_benchmark(all_runs: dict, out_path: str) -> None:
    """Bar chart of overall WEIGHTED F1 per model, with the benchmark as a reference
    line. Weighted, not macro, since that is what the 0.84 benchmark is and what
    Table 4.10's one-sample t-test actually compares against -- plotting macro F1
    bars next to a weighted-F1 line would silently mix the two metrics."""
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


def plot_runs_line(all_runs: dict, out_path: str) -> None:
    """Macro F1 per individual run, model by model."""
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


def plot_runs_box(all_runs: dict, out_path: str) -> None:
    """Spread of macro F1 across runs, model by model."""
    labels = list(all_runs)
    data = [[r["macro_f1"] for r in all_runs[l]] for l in labels]
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    ax.boxplot(data, tick_labels=labels, showmeans=True)
    ax.set_ylabel("Macro F1-score")
    ax.set_title("Distribution of macro F1 across 30 runs")
    ax.grid(alpha=0.3, axis="y")
    plt.setp(ax.get_xticklabels(), rotation=10, ha="right")
    fig.tight_layout(); fig.savefig(out_path, dpi=200); plt.close(fig)


def save_per_run_table(all_runs: dict, out_path: str) -> None:
    """Per-run macro F1 for every model, for the appendix."""
    labels = list(all_runs)
    by_label = {l: {r["config"]["seed"]: r["macro_f1"] for r in all_runs[l]} for l in labels}
    seeds = sorted(set().union(*(set(v) for v in by_label.values())))
    lines = ["| Run | Seed | " + " | ".join(labels) + " |",
             "|---|---|" + "---|" * len(labels)]
    for i, s in enumerate(seeds, start=1):
        cells = [f"{by_label[l][s]:.4f}" if s in by_label[l] else "-" for l in labels]
        lines.append(f"| {i} | {s} | " + " | ".join(cells) + " |")
    means = [statistics.mean(by_label[l].values()) for l in labels]
    sds = [statistics.stdev(by_label[l].values()) for l in labels]
    lines.append("| **Mean** | | " + " | ".join(f"**{m:.4f}**" for m in means) + " |")
    lines.append("| **SD** | | " + " | ".join(f"**{s:.4f}**" for s in sds) + " |")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tagger", default=DEFAULT_TAGGER)
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS,
                   help="results-folder names, e.g. baseline proposed-projection proposed-projection-morph")
    p.add_argument("--out", default=None, help="output folder (default: results/.../analysis/)")
    args = p.parse_args()

    out_dir = args.out or os.path.join(results_dir(args.tagger, CHOSEN_REG, args.split), "analysis")
    os.makedirs(out_dir, exist_ok=True)

    split_label = "VALIDATION" if args.split == "val" else "TEST"
    md = [f"# Results analysis -- {split_label} set, {args.tagger}\n"]
    matrices = {}
    all_runs = {}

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

        md.append(f"## {label} ({n} runs)\n")
        md.append("**Mean confusion matrix** (rows = true label, columns = predicted)\n")
        md.append("| True \\\\ Predicted | " + " | ".join(CLASS_NAMES) + " |")
        md.append("|---|" + "---|" * len(CLASS_NAMES))
        for i, name in enumerate(CLASS_NAMES):
            md.append(f"| {name} | " + " | ".join(f"{v:.1f}" for v in cm[i]) + " |")
        md.append("\n**Per-class counts, from the mean confusion matrix above**\n")
        md.append("| Class | TP | FP | FN | TN |")
        md.append("|---|---|---|---|---|")
        for r in rows:
            md.append(f"| {r['class']} | {r['tp']:.1f} | {r['fp']:.1f} | {r['fn']:.1f} | {r['tn']:.1f} |")
        md.append("\n**Per-class precision / recall / F1** (mean ± sd of the per-run values)\n")
        md.append("| Class | Precision | Recall | F1 | Support |")
        md.append("|---|---|---|---|---|")
        for r in per_class_mean_of_runs(runs):
            md.append(f"| {r['class']} | {r['precision']:.4f} ± {r['precision_sd']:.4f} "
                      f"| {r['recall']:.4f} ± {r['recall_sd']:.4f} "
                      f"| {r['f1']:.4f} ± {r['f1_sd']:.4f} | {r['support']:.0f} |")
        md.append("\n**Overall metrics** (mean ± sd)\n")
        md.append("| Metric | Mean | SD |")
        md.append("|---|---|---|")
        for k, (mean, sd) in stats.items():
            md.append(f"| {k} | {mean:.4f} | {sd:.4f} |")
        md.append("")

    if len(matrices) > 1:
        plot_side_by_side(matrices, os.path.join(out_dir, "confusion_comparison_pct.png"), as_percent=True)
        plot_side_by_side(matrices, os.path.join(out_dir, "confusion_comparison_counts.png"), as_percent=False)

    if all_runs:
        plot_per_class_f1(all_runs, os.path.join(out_dir, "f1_per_class.png"))
        plot_weighted_f1_vs_benchmark(all_runs, os.path.join(out_dir, "weighted_f1_overall.png"))
        plot_runs_line(all_runs, os.path.join(out_dir, "macro_f1_per_run.png"))
        plot_runs_box(all_runs, os.path.join(out_dir, "macro_f1_boxplot.png"))
        save_per_run_table(all_runs, os.path.join(out_dir, "per_run_macro_f1.md"))

    # -- statistical comparisons (paired t-tests between every pair of models loaded) --
    # When "baseline" is one of the two, it is always the SECOND argument (the
    # subtrahend), so mean_diff = proposed - baseline and the one-tailed test
    # matches Ch3-F.3's Ha ("calamanCy-enhanced model outperforms the baseline").
    # Pairs not involving baseline have no hypothesis-mandated direction; the
    # one-tailed p shown for those is purely descriptive (label order as given).
    if len(all_runs) > 1:
        print(f"\n{'=' * 72}\nSTATISTICAL COMPARISONS\n{'=' * 72}")
        md.append("## Statistical comparisons\n")
        for x, y in itertools.combinations(all_runs.items(), 2):
            (la, ra), (lb, rb) = (y, x) if x[0] == "baseline" else (x, y)
            primary = {"baseline", "proposed-projection"} == {la, lb}

            if primary:
                # Ch3-A Hypothesis 1: all four metrics, one-tailed, Holm-Bonferroni corrected
                # across the family since four tests are run under one hypothesis.
                tests = [paired_comparison(la, ra, lb, rb, key) for key, _ in HYPOTHESIS1_KEYS]
                hb = holm_bonferroni([(disp, t["p_one"]) for (key, disp), t in zip(HYPOTHESIS1_KEYS, tests)])

                print(f"\nHypothesis 1 -- paired t-test ({la} - {lb}), {split_label}, "
                      f"one-tailed, Holm-Bonferroni corrected across 4 metrics:")
                md.append(f"**Hypothesis 1: {la} vs {lb}** (Ch3-F.3, Ha: calamanCy model "
                          f"outperforms baseline; Holm-Bonferroni corrected across 4 metrics)\n")
                md.append("| Metric | Mean diff | Wins | t | one-tailed p | Holm rank | threshold | Verdict |")
                md.append("|---|---|---|---|---|---|---|---|")
                for (key, disp), t, hbr in zip(HYPOTHESIS1_KEYS, tests, hb):
                    verdict = "Reject H0" if hbr["reject"] else "Fail to reject H0"
                    print(f"  {disp:<16} mean diff {t['mean_diff']:+.4f} | wins {t['wins']}/{t['n']} "
                          f"| t={t['t']:.3f} | one-tailed p={t['p_one']:.4f} | rank {hbr['rank']} "
                          f"| threshold {hbr['threshold']:.4f} | {verdict}")
                    md.append(f"| {disp} | {t['mean_diff']:+.4f} | {t['wins']}/{t['n']} | {t['t']:.3f} "
                              f"| {t['p_one']:.4f} | {hbr['rank']} | {hbr['threshold']:.4f} | {verdict} |")
                md.append("")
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

            md.append(f"**{la} vs {lb}** ({tag}, n = {c['n']} matched seeds)\n")
            md.append("| Metric | Mean diff | 95% CI | Wins | t | two-sided p | one-tailed p |")
            md.append("|---|---|---|---|---|---|---|")
            md.append(f"| macro F1 | {c['mean_diff']:+.4f} | [{c['ci'][0]:+.4f}, {c['ci'][1]:+.4f}] "
                      f"| {c['wins']}/{c['n']} | {c['t']:.3f} | {c['p_two']:.4f} | {c['p_one']:.4f} |")
            md.append(f"| weighted F1 | {cw['mean_diff']:+.4f} | [{cw['ci'][0]:+.4f}, {cw['ci'][1]:+.4f}] "
                      f"| {cw['wins']}/{cw['n']} | {cw['t']:.3f} | {cw['p_two']:.4f} | {cw['p_one']:.4f} |")
            md.append("")

    # -- one-sample t-test vs the Cosme & De Leon (2024) benchmark (test set only) --
    if args.split == "test":
        print(f"\nOne-sample t-test vs Cosme & De Leon (2024) benchmark, weighted F1 = {BENCHMARK_F1} (Ch3-F.4):")
        print("  one-tailed direction tested: mean > 0.84 (SOP3/Objective 3 'outperforms';")
        print("  hypothesis 2's own wording says 'comparable to', which a one-sample t-test")
        print("  cannot test directly -- see docs section 10.)")
        md.append(f"## One-sample t-test vs benchmark (weighted F1 = {BENCHMARK_F1})\n")
        md.append("One-tailed direction tested: mean > 0.84, per SOP3/Objective 3 (\"outperforms\"). "
                  "Hypothesis 2 as worded (\"comparable to\") is not a one-sample-t-test claim; "
                  "see docs section 10.\n")
        md.append("| Model | n | Mean weighted F1 | Diff vs benchmark | t | two-sided p | one-tailed p (>0.84) |")
        md.append("|---|---|---|---|---|---|---|")
        for label, runs in all_runs.items():
            o = one_sample_vs_benchmark(label, runs)
            print(f"  {label:<28} n={o['n']:>2}  mean={o['mean']:.4f}  "
                  f"diff={o['diff']:+.4f}  t={o['t']:.3f}  two-sided p={o['p_two']:.4g}  "
                  f"one-tailed p={o['p_one']:.4g}")
            md.append(f"| {label} | {o['n']} | {o['mean']:.4f} | {o['diff']:+.4f} "
                      f"| {o['t']:.3f} | {o['p_two']:.4g} | {o['p_one']:.4g} |")
        md.append("")
    else:
        print("\n(Benchmark test skipped on validation -- it is a test-set number.)")

    md_path = os.path.join(out_dir, "summary.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    print(f"\nSaved tables to {md_path}")
    print(f"Saved confusion matrix images to {out_dir}/")


if __name__ == "__main__":
    main()
