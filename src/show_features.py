"""
Regenerates the figures in Ch4-C.d ("Feature Representation").

  figure a  -- fastText embedding excerpt (first few tokens, first few values)
  figure b  -- the complete 52-d POS+dependency one-hot vector for one token
  full      -- the fastText embedding matrix, with the review and its label

WHICH FIGURES THESE PRODUCE
    --figure full --png   the fastText embedding snippet figure in Ch4-C.d
                          (defaults: --style doc, 7 values/line, 20 lines,
                          i.e. the first 140 of the review's 6,300 values)
    --figure b --png      the complete 52-dimensional tag vector figure
                          for the token "very" of the sample review
    PNGs are written to results/figures/.

Vectors are read from the SAME saved artifacts the models use
(models/<tagger>/vocab.json + embedding_matrix.npy), so what is shown is
exactly what the Bi-LSTM receives, and the output is deterministic -- these
are lookups into a frozen embedding table, not sampled values.

    python src/show_features.py                        # all three, to the terminal
    python src/show_features.py --png                  # save all three as PNGs
    python src/show_features.py --figure full --png    # document-friendly card

Matrix layouts (--style):
    doc     portrait card: review + label on top, narrow value snippet  [default]
    block   one labelled block of 300 values per token
    stream  one continuous flattened stream of values
    table   wide landscape table: Review | Label | values
"""
import quiet  # noqa: F401  (must be imported before calamancy)
import argparse
import json
import os
import textwrap

import numpy as np

from features import encode_token_features
from tokenization import DEFAULT_TAGGER, tag_series

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(_ROOT, "models")
FIGURE_DIR = os.path.join(_ROOT, "results", "figures")
DATA_DIR = os.path.join(_ROOT, "data", "processed")

MAX_PIXELS = 60000  # matplotlib hard-stops near 2^16 px per side
DOC_WIDTH = 76      # fits a Google Docs / Word page at ~9pt monospace
CLASS_NAMES = {0: "Negative", 1: "Neutral", 2: "Positive"}

DEFAULT_REVIEW = (
    "very satisfy kahit medyo nagtagal ang delivery ok naman walang damage "
    "maayos ang pagka pack salamat seller sa rider at shopee"
)


def load_artifacts(tagger):
    """vocab + embedding matrix + tagsets, as built by run_sweep/run_experiment."""
    d = os.path.join(MODEL_DIR, tagger)
    needed = ["vocab.json", "embedding_matrix.npy", "tagsets.json"]
    missing = [f for f in needed if not os.path.exists(os.path.join(d, f))]
    if missing:
        raise SystemExit(
            f"Missing {missing} in {d}.\n"
            f"Run `python src/run_experiment.py --model proposed --pilot` once to build them."
        )
    with open(os.path.join(d, "vocab.json"), encoding="utf-8") as f:
        vocab = json.load(f)
    emb = np.load(os.path.join(d, "embedding_matrix.npy"))
    with open(os.path.join(d, "tagsets.json"), encoding="utf-8") as f:
        ts = json.load(f)
    return vocab, emb, ts["pos"], ts["dep"]


def lookup_label(review):
    """Finds this review in the processed splits -> (label, split)."""
    import pandas as pd
    for split in ("test", "val", "train"):
        path = os.path.join(DATA_DIR, f"{split}.csv")
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        hit = df[df["clean_review"].astype(str) == review]
        if len(hit):
            return CLASS_NAMES.get(int(hit.iloc[0]["label"]), "?"), split
    return None, None


def band(label, width):
    """A '--- label ---' bar of exactly `width` characters."""
    inner = f" {label} "
    if len(inner) >= width:
        return "-" * width
    left = (width - len(inner)) // 2
    return "-" * left + inner + "-" * (width - len(inner) - left)


def save_png(lines, path, fontsize, dpi):
    """Renders monospace text lines to a PNG sized to fit them."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_lines = max(1, len(lines))
    n_cols = max(1, max(len(ln) for ln in lines))
    fig_w = n_cols * fontsize * 0.60 / 72 + 0.4
    fig_h = n_lines * fontsize * 1.30 / 72 + 0.3

    dpi = min(dpi, int(MAX_PIXELS / max(fig_w, fig_h)))
    if dpi < 40:
        raise SystemExit(
            f"Output is too large to render as one image ({n_lines} lines x {n_cols} cols).\n"
            f"Lower --max-lines or --per-line."
        )

    fig = plt.figure(figsize=(fig_w, fig_h), dpi=dpi)
    fig.text(0.01, 0.99, "\n".join(lines), family="monospace", fontsize=fontsize,
             va="top", ha="left", linespacing=1.3)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"saved {path}   ({n_lines} lines x {n_cols} cols, dpi {dpi})")


def emit(name, lines, args, review=None, tagger=None):
    """Terminal: just the figure. PNG: prepend review/tagger so it stands alone."""
    if args.png:
        width = max(max((len(ln) for ln in lines), default=90), 90)
        head = textwrap.wrap(f'Review: "{review}"', width=width) if review else []
        if tagger:
            head.append(f"Tagger: {tagger}")
        if head:
            head.append("")
        save_png(head + lines, os.path.join(args.outdir, f"{name}.png"),
                 args.fontsize, args.dpi)
    else:
        print("\n".join(lines))
        print()


def figure_a_lines(tokens, vectors, n_tokens, n_values, decimals):
    out = [f"Figure A -- fastText embedding vectors, first {n_tokens} tokens of the "
           f"sample review ({vectors.shape[1]} dimensions each; first {n_values} values shown)",
           ""]
    width = max(len(t) for t in tokens[:n_tokens]) + 2
    for tok, vec in zip(tokens[:n_tokens], vectors[:n_tokens]):
        vals = ", ".join(f"{v:>{decimals + 4}.{decimals}f}" for v in vec[:n_values])
        out.append(f'  {(chr(34) + tok + chr(34)):<{width}} [ {vals}, ... ]')
    return out


def figure_b_lines(tokens, pos, dep, feats, pos_set, dep_set, idx):
    P = len(pos_set)
    vec = feats[idx].astype(int)
    pos_str = " ".join(str(v) for v in vec[:P])
    dep_str = " ".join(str(v) for v in vec[P:])
    return [
        f'Figure B -- Complete {len(vec)}-dimensional tag vector for the token '
        f'"{tokens[idx]}" (POS = {pos[idx]}, dependency = {dep[idx]})',
        "",
        f"[{pos_str} | {dep_str}]",
        " " + band(f"POS, {P} dims", len(pos_str))
        + "   " + band(f"dependency, {len(vec) - P} dims", len(dep_str)),
        "",
        f"  POS  index {pos_set[pos[idx]]:>2}  = {pos[idx]}",
        f"  dep  index {dep_set[dep[idx]]:>2}  = {dep[idx]}  "
        f"(position {P + dep_set[dep[idx]]} in the combined vector)",
        f"  nonzero: {np.count_nonzero(vec)} of {len(vec)} dimensions",
    ]


def value_lines(vectors, per_line, decimals, max_lines, aligned=True):
    """The flattened value stream, wrapped, optionally truncated.
    Returns (lines, n_shown, n_total)."""
    flat = vectors.flatten()
    total = len(flat)
    shown = min(total, per_line * max_lines) if max_lines else total

    fmt = (lambda v: f"{v:>{decimals + 4}.{decimals}f}") if aligned \
        else (lambda v: f"{v:.{decimals}f}")

    lines = []
    for start in range(0, shown, per_line):
        chunk = flat[start:start + per_line]
        body = ", ".join(fmt(v) for v in chunk)
        prefix = " [[" if start == 0 else "   "
        suffix = "]]" if start + per_line >= total else ","
        lines.append(prefix + body + suffix)
    return lines, shown, total


def doc_lines(review, label, split, tagger, vectors, per_line, decimals, max_lines,
              width=DOC_WIDTH):
    """Portrait card: metadata on top, narrow value snippet below."""
    n, d = vectors.shape
    rule = "=" * width
    out = [rule]

    rev = textwrap.wrap(review, width=width - 11) or [""]
    out.append(f"{'Review':<7}:  {rev[0]}")
    out.extend(f"{'':<7}   {r}" for r in rev[1:])

    lab = label or "--"
    if split:
        lab += f"   ({split} split)"
    out.append(f"{'Label':<7}:  {lab}")
    out.append(f"{'Tagger':<7}:  {tagger}")
    out.append(f"{'Matrix':<7}:  {n} tokens x {d} dimensions = {n * d:,} values")
    out += [rule, ""]

    vals, shown, total = value_lines(vectors, per_line, decimals, max_lines)
    heading = (f"fastText embedding matrix (snippet: first {shown:,} of {total:,} values)"
               if shown < total else "fastText embedding matrix")
    out.append(heading)
    out += vals
    if shown < total:
        out.append(f"   ... ({total - shown:,} more values omitted)")
    return out


def matrix_lines(tokens, vectors, style, per_line, decimals, max_lines):
    """block / stream layouts."""
    n, d = vectors.shape
    body = []
    if style == "stream":
        body, shown, total = value_lines(vectors, per_line, decimals, max_lines, aligned=False)
        if shown < total:
            body.append(f"... ({total - shown:,} more values omitted)")
    else:
        for i, (tok, vec) in enumerate(zip(tokens, vectors), start=1):
            body.append(f'[{i}] "{tok}"')
            for start in range(0, d, per_line):
                chunk = vec[start:start + per_line]
                body.append("    " + "  ".join(f"{v:>{decimals + 4}.{decimals}f}"
                                               for v in chunk))
            body.append("")
            if max_lines and len(body) >= max_lines:
                body.append(f"... (truncated; {n} tokens x {d} dimensions "
                            f"= {n * d:,} values in total)")
                break
    return [f"fastText embedding matrix -- {n} tokens x {d} dimensions", ""] + body


def table_lines(review, label, split, vectors, per_line, decimals, max_lines, review_width):
    """Wide landscape table: Review | Label | values."""
    n, d = vectors.shape
    nums, shown, total = value_lines(vectors, per_line, decimals, max_lines, aligned=False)
    if shown < total:
        nums.append(f"... ({total - shown:,} more values omitted)")
    rev = textwrap.wrap(review, width=review_width) or [""]
    lab = [label or "--"]

    w_rev = max(review_width, len("Review"))
    w_lab = max(len("Label"), len(lab[0]))
    head_right = (f"fastText embedding ({n} tokens x {d} dimensions"
                  + (", snippet)" if shown < total else ")"))
    header = f"{'Review':<{w_rev}}  {'Label':<{w_lab}}  {head_right}"
    width = max(len(header), w_rev + 2 + w_lab + 2 + max(len(x) for x in nums))

    out = [header, "-" * width]
    for i in range(max(len(rev), len(lab), len(nums))):
        r = rev[i] if i < len(rev) else ""
        l = lab[i] if i < len(lab) else ""
        v = nums[i] if i < len(nums) else ""
        out.append(f"{r:<{w_rev}}  {l:<{w_lab}}  {v}".rstrip())
    out.append("-" * width)
    if split:
        out.append(f"Review taken from the {split} split.")
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--review", default=DEFAULT_REVIEW, help="cleaned review text")
    p.add_argument("--tagger", default=DEFAULT_TAGGER)
    p.add_argument("--figure", choices=["a", "b", "full", "all"], default="all")
    p.add_argument("--token", type=int, default=1, help="1-based token number for Figure B")
    p.add_argument("--tokens", type=int, default=3, help="tokens shown in Figure A")
    p.add_argument("--values", type=int, default=8, help="values per token in Figure A")
    p.add_argument("--style", choices=["doc", "block", "stream", "table"], default="doc",
                   help="matrix layout (see module docstring)")
    p.add_argument("--per-line", type=int, default=None,
                   help="values per line (default: 7 for doc, 10 otherwise)")
    p.add_argument("--max-lines", type=int, default=None,
                   help="cap the value block at N lines (default: 20 for doc, uncapped otherwise)")
    p.add_argument("--decimals", type=int, default=4)
    p.add_argument("--review-width", type=int, default=28,
                   help="width of the Review column in --style table")
    p.add_argument("--label", default=None, help="override the looked-up label")
    p.add_argument("--png", action="store_true", help="save as PNG instead of printing")
    p.add_argument("--outdir", default=FIGURE_DIR, help="where PNGs are written")
    p.add_argument("--fontsize", type=int, default=9)
    p.add_argument("--dpi", type=int, default=200)
    args = p.parse_args()

    per_line = args.per_line if args.per_line is not None else (7 if args.style == "doc" else 10)
    max_lines = args.max_lines if args.max_lines is not None else (20 if args.style == "doc" else 0)

    vocab, emb, pos_set, dep_set = load_artifacts(args.tagger)
    tagged = tag_series([args.review], tagger=args.tagger, progress_every=0)
    tokens, pos, dep = tagged["tokens"][0], tagged["pos"][0], tagged["dep"][0]
    feats = encode_token_features(pos, dep, pos_set, dep_set)

    unknown = [t for t in tokens if t not in vocab]
    if unknown:
        print(f"!!! WARNING: {len(unknown)} token(s) are not in the saved vocabulary and will "
              f"show as all-zero <UNK> rows: {unknown}\n"
              f"    Use a review from the dataset, or rebuild the vocab, before putting "
              f"these numbers in the manuscript.\n")

    vectors = np.stack([emb[vocab.get(t, 1)] for t in tokens])

    if not args.png:
        print(f"Review: {args.review}")
        print(f"Tagger: {args.tagger}   tokens: {len(tokens)}   "
              f"embedding dim: {vectors.shape[1]}")
        print("=" * 100 + "\n")

    meta = {"review": args.review, "tagger": args.tagger}

    if args.figure in ("a", "all"):
        emit("figure_a", figure_a_lines(tokens, vectors, min(args.tokens, len(tokens)),
                                        args.values, args.decimals), args, **meta)
    if args.figure in ("b", "all"):
        i = args.token - 1
        if not 0 <= i < len(tokens):
            raise SystemExit(f"--token must be between 1 and {len(tokens)}")
        emit("figure_b", figure_b_lines(tokens, pos, dep, feats, pos_set, dep_set, i),
             args, **meta)

    if args.figure in ("full", "all"):
        label, split = (args.label, None) if args.label else lookup_label(args.review)
        if args.style == "doc":
            # the card already carries the review, label and tagger
            emit("embedding_matrix",
                 doc_lines(args.review, label, split, args.tagger, vectors,
                           per_line, args.decimals, max_lines), args)
        elif args.style == "table":
            emit("embedding_matrix",
                 table_lines(args.review, label, split, vectors, per_line,
                             args.decimals, max_lines, args.review_width),
                 args, tagger=args.tagger)
        else:
            emit("embedding_matrix",
                 matrix_lines(tokens, vectors, args.style, per_line,
                              args.decimals, max_lines), args, **meta)


if __name__ == "__main__":
    main()
