"""One-off: renders the corrected Accuracy formula (Ch3-F.1.a replacement)
as a typeset image, matching the stacked-summation style already used for
Macro Precision/Recall/F1 in the manuscript."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EQUATION = r"$\mathrm{Accuracy} \;=\; \frac{\sum_{i=1}^{l} tp_i}{N}$"

fig = plt.figure(figsize=(5.5, 2.2), dpi=220)
fig.text(0.5, 0.5, EQUATION, fontsize=28, ha="center", va="center")
fig.patch.set_facecolor("white")
fig.savefig("accuracy_formula.png", bbox_inches="tight", facecolor="white", pad_inches=0.3)
plt.close(fig)
print("saved accuracy_formula.png")
