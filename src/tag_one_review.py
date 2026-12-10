"""
Regenerates the tagging output shown in Ch4-C.c ("Tagging output").

Tags a single review with tokens/POS/dependency labels using the same
calamanCy pipeline the models are trained on (tl_calamancy_md-0.2.0, via
tokenization.tag_series), and prints it as plain terminal text.

WHICH FIGURE THIS PRODUCES
    Running with no arguments reproduces the figure in Ch4-C.c: the 21-token
    gloss of the Positive sample review traced through Section C. Tagging is
    deterministic for a given tagger version, so the output is stable.

    python src/tag_one_review.py                      # the published figure
    python src/tag_one_review.py --style table        # same data, row per token
    python src/tag_one_review.py --review "your cleaned text here"
    python src/tag_one_review.py --tagger tl_calamancy_md-0.1.0   # compare taggers
"""
import quiet  # noqa: F401  (must be imported before calamancy)
import argparse

from tokenization import DEFAULT_TAGGER, tag_series

DEFAULT_REVIEW = (
    "very satisfy kahit medyo nagtagal ang delivery ok naman walang damage "
    "maayos ang pagka pack salamat seller sa rider at shopee"
)


def print_gloss(tokens, pos, dep, width: int = 0) -> None:
    """Interlinear-style output: token / POS / dependency stacked per column.
    width=0 (default) means no wrapping -- everything on one line no matter
    how long. Pass width>0 to wrap at that many characters instead."""
    if width <= 0:
        groups = [[(t, p, d, max(len(t), len(p), len(d))) for t, p, d in zip(tokens, pos, dep)]]
    else:
        groups, cur, cur_width = [], [], 0
        for t, p, d in zip(tokens, pos, dep):
            col_w = max(len(t), len(p), len(d))
            if cur and cur_width + col_w + 1 > width:
                groups.append(cur)
                cur, cur_width = [], 0
            cur.append((t, p, d, col_w))
            cur_width += col_w + 1
        if cur:
            groups.append(cur)

    label_w = 7  # fits "Token: ", "POS:   ", "Dep:   "
    for group in groups:
        tok_line = " ".join(t.ljust(w) for t, _, _, w in group)
        pos_line = " ".join(p.ljust(w) for _, p, _, w in group)
        dep_line = " ".join(d.ljust(w) for _, _, d, w in group)
        print("Token: ".ljust(label_w) + tok_line.rstrip())
        print("POS:".ljust(label_w) + pos_line.rstrip())
        print("Dep:".ljust(label_w) + dep_line.rstrip())
        print()


def print_table(tokens, pos, dep) -> None:
    print(f"{'#':<3} {'Token':<15} {'POS':<8} {'Dependency':<12}")
    print("-" * 42)
    for i, (t, p_, d) in enumerate(zip(tokens, pos, dep), start=1):
        print(f"{i:<3} {t:<15} {p_:<8} {d:<12}")
    print("-" * 42)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--review", default=DEFAULT_REVIEW, help="cleaned review text to tag")
    p.add_argument("--tagger", default=DEFAULT_TAGGER)
    p.add_argument("--style", choices=["gloss", "table"], default="gloss")
    p.add_argument("--width", type=int, default=0,
                    help="wrap width for --style gloss; 0 (default) = no wrapping, one line")
    args = p.parse_args()

    result = tag_series([args.review], tagger=args.tagger, progress_every=0)
    tokens, pos, dep = result["tokens"][0], result["pos"][0], result["dep"][0]

    print(f"\nReview: {args.review}")
    print(f"Tagger: {args.tagger}\n")
    if args.style == "gloss":
        print_gloss(tokens, pos, dep, width=args.width)
    else:
        print_table(tokens, pos, dep)
    print(f"n_tokens = {len(tokens)}\n")


if __name__ == "__main__":
    main()
