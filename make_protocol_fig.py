"""Protocol block diagram (Fig. 1)."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({"font.family": "serif", "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(7.16, 2.1)); ax.set_xlim(0, 100); ax.set_ylim(0, 30); ax.axis("off")
def box(x, w, txt, fc="#e8eef7"):
    ax.add_patch(FancyBboxPatch((x, 11), w, 11, boxstyle="round,pad=0.3", fc=fc, ec="k", lw=.8))
    ax.text(x + w / 2, 16.5, txt, ha="center", va="center", fontsize=6.3, linespacing=1.25)
arrow = lambda x1, x2: ax.add_patch(FancyArrowPatch((x1, 16.5), (x2, 16.5), arrowstyle="-|>", mutation_scale=7, lw=.8))
W = 12.5; xs = [1, 16.5, 32, 47.5, 63, 78.5]
box(xs[0], W, "Secret $|\\psi\\rangle$\nor dummy\n$I/2$")
box(xs[1], W, "Encode in\ncode $\\mathcal{C}$\n($n$ qubits)")
box(xs[2], W, "Key pad\n$P_t \\in$\n$\\{I,X,Y,Z\\}^n$", "#fde9d9")
box(xs[3], W, "Noisy\nchannel\n$\\mathcal{N}^{\\otimes n}$", "#eeeeee")
box(xs[4], W, "Remove pad\n$P_t^\\dagger$", "#fde9d9")
box(xs[5], W, "Syndrome,\ncorrect,\ndecode $\\hat{\\psi}$")
for i in range(5): arrow(xs[i] + W + .5, xs[i + 1] - .5)
ax.text(8, 26, "Alice", ha="center", fontweight="bold", fontsize=8); ax.text(85, 26, "Bob", ha="center", fontweight="bold", fontsize=8)
ax.annotate("", xy=(46, 15.8), xytext=(46, 6), arrowprops=dict(arrowstyle="-|>", lw=.9, color="firebrick"))
ax.text(46, 3, "Eve observes the padded block here\n(key-averaged state $= I/2^n$ for secret and dummy slots alike)", ha="center", va="center", color="firebrick", fontsize=6.5)
plt.savefig("../figures/fig_protocol.pdf", bbox_inches="tight"); plt.savefig("../figures/fig_protocol.png", dpi=300, bbox_inches="tight")
