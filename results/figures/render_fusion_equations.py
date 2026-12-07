"""
One-off script: renders the projection-fusion equations (Ch3-C.4.1.3 revision)
as a single typeset image, using matplotlib's mathtext engine (no LaTeX
install required). Not part of the project pipeline -- run directly, output
goes next to this script.

    python render_fusion_equations.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Each tuple: (equation in mathtext, optional plain-text note below it)
LINES = [
    r"$v_{tag}(t_i) \;=\; v_{pos}(t_i) \oplus v_{dep}(t_i), "
    r"\qquad v_{tag}(t_i) \in \{0,1\}^{P+D}$",
    "",
    r"$z(t_i) \;=\; \mathbf{W}_{tag} \cdot v_{tag}(t_i) + b_{tag}, "
    r"\qquad z(t_i) \in \mathbb{R}^{d_{tag}}$",
    "",
    r"$\mathbf{W}_{tag} \in \mathbb{R}^{d_{tag} \times (P+D)}, \quad "
    r"b_{tag} \in \mathbb{R}^{d_{tag}}, \quad d_{tag} = 32$",
    "",
    r"$\hat{s}(t_i) \;=\; \mathrm{LayerNorm}_{sem}(v_{sem}(t_i)), "
    r"\qquad \hat{z}(t_i) \;=\; \mathrm{LayerNorm}_{tag}(z(t_i))$",
    "",
    r"$x_i \;=\; \hat{s}(t_i) \oplus \hat{z}(t_i)$",
    "",
    r"$x_i \in \mathbb{R}^{300+d_{tag}} \;=\; \mathbb{R}^{332}$",
]

FONTSIZE = 20
LINE_HEIGHT = 0.62  # inches per line (incl. blank spacer lines)
WIDTH = 9.5


def main():
    n = len(LINES)
    height = n * LINE_HEIGHT + 0.3
    fig = plt.figure(figsize=(WIDTH, height), dpi=220)

    for i, line in enumerate(LINES):
        y = 1 - (i + 0.5) / n
        if line:
            fig.text(0.03, y, line, fontsize=FONTSIZE, ha="left", va="center")

    fig.patch.set_facecolor("white")
    out = "fusion_equations.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white", pad_inches=0.25)
    plt.close(fig)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
