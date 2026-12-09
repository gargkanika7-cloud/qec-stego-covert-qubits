"""DFS vs QEC vs concatenated under collective dephasing + independent depolarizing noise; pad-design comparison."""
import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from collective import *

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5, "axes.linewidth": 0.9,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.titlesize": 8, "pdf.fonttype": 42})
FIG, TAB = "../figures/", "../tables/"
ud, dfs, st, sh = Code("unencoded"), DFS2(), Code("steane7"), Code("shor9")
def sci(x):
    if x < 1e-13: return r"$<\!10^{-13}$"
    m, e = f"{x:.1e}".split("e"); return rf"${m}\times10^{{{int(e)}}}$"
R = {}

# ---------- (1) pure collective dephasing: infidelity vs sigma (p=0) and with independent noise p=1e-3
sig = np.array([0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0, 1.5])
def line(p):
    d_eff = dfs_effective_channel(p)[0] if p > 0 else None
    return {
        "unencoded": [1 - fidelity_collective(ud, s, p) for s in sig],
        "DFS, logical pad": [1 - fidelity_collective(dfs, s, p, "logical") for s in sig],
        "DFS, physical pad": [1 - fidelity_collective(dfs, s, p, "physical") for s in sig],
        "Steane, logical pad": [1 - fidelity_collective(st, s, p, "logical") for s in sig],
        "Steane, physical pad": [1 - fidelity_collective(st, s, p, "physical") for s in sig],
        "DFS+Steane": [1 - avg_fidelity(st, d_eff, "twirled") if p > 0 else 0.0 for s in sig]}
L0, L1 = line(0.0), line(1e-3)
R["sigma"] = sig.tolist(); R["line_p0"] = L0; R["line_p1e-3"] = L1
sty = {"unencoded": ("k", "o", "-"), "DFS, logical pad": ("tab:green", "s", "-"), "DFS, physical pad": ("tab:green", "s", "--"),
       "Steane, logical pad": ("tab:blue", "^", "-"), "Steane, physical pad": ("tab:blue", "^", "--"), "DFS+Steane": ("tab:red", "D", "-")}
fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.7), sharey=True)
for a, Ld, t in zip(ax, [L0, L1], [r"(a) collective dephasing only ($p=0$)", r"(b) plus independent depolarizing ($p=10^{-3}$)"]):
    for k, v in Ld.items():
        if all(x == 0 for x in v): continue
        v = np.maximum(v, 1e-9); c, m, ls = sty[k]; a.plot(sig, v, color=c, marker=m, ls=ls, ms=3.5, lw=1.7, label=k)
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel(r"collective dephasing spread $\sigma$ (rad)"); a.set_title(t); a.grid(alpha=.3, lw=.4)
ax[0].set_ylabel(r"infidelity $1-\bar F$"); ax[0].set_ylim(1e-9, 1)
ax[0].text(0.03, 0.05, "DFS with logical pad: exactly 0", transform=ax[0].transAxes, fontsize=6.5, color="tab:green")
ax[1].legend(loc="lower right", fontsize=5.8); plt.tight_layout()
plt.savefig(FIG + "fig_dfs_sigma.pdf"); plt.savefig(FIG + "fig_dfs_sigma.png", dpi=300); plt.close()

with open(TAB + "dfs_pad.tex", "w") as f:
    f.write("\\begin{tabular}{lccc}\n\\toprule\nScheme (key bits / secret qubit) & $\\sigma=0.1$ & $\\sigma=0.4$ & $\\sigma=1.0$\\\\\n\\midrule\n")
    idx = [list(sig).index(s) for s in (0.1, 0.4, 1.0)]
    for k, bits in [("unencoded", 2), ("DFS, logical pad", 2), ("DFS, physical pad", 4), ("Steane, logical pad", 2), ("Steane, physical pad", 14)]:
        f.write(f"{k.replace('DFS', 'DFS').replace('unencoded', 'Unencoded')} ({bits}) & " + " & ".join(sci(L0[k][i]) for i in idx) + "\\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")

# ---------- (2) phase diagram: best scheme over (sigma, p)
sg = np.array([0.01, 0.03, 0.1, 0.2, 0.4, 0.7, 1.0]); pp = np.array([1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1])
names = ["unencoded", "DFS", "Steane", "DFS+Steane"]
inf = np.zeros((len(names), len(pp), len(sg)))
for j, p in enumerate(pp):
    d_eff = dfs_effective_channel(p)[0]; dst = 1 - avg_fidelity(st, d_eff, "twirled")
    for i, s in enumerate(sg):
        inf[0, j, i] = 1 - fidelity_collective(ud, s, p)
        inf[1, j, i] = 1 - fidelity_collective(dfs, s, p, "logical")
        inf[2, j, i] = min(1 - fidelity_collective(st, s, p, "logical"), 1 - fidelity_collective(st, s, p, "physical"))
        inf[3, j, i] = dst
best = inf.argmin(axis=0)
R["phase"] = dict(sigma=sg.tolist(), p=pp.tolist(), names=names, infidelity=inf.tolist(), best=best.tolist())
cmap = ListedColormap(["#bbbbbb", "#7fc97f", "#7fa6d9", "#f08080"])
fig, ax = plt.subplots(figsize=(3.5, 3.0))
ax.imshow(best, origin="lower", cmap=cmap, vmin=0, vmax=3, aspect="auto")
ax.set_xticks(range(len(sg))); ax.set_xticklabels([f"{s:g}" for s in sg], fontsize=6.5)
ax.set_yticks(range(len(pp))); ax.set_yticklabels([f"{p:.0e}" for p in pp], fontsize=6.5)
ax.set_xlabel(r"collective dephasing spread $\sigma$ (rad)"); ax.set_ylabel(r"independent depolarizing $p$")
ax.legend(handles=[Patch(color=c, label=n) for c, n in zip(cmap.colors, names)], fontsize=6, loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=2)
plt.tight_layout(); plt.savefig(FIG + "fig_dfs_phase.pdf", bbox_inches="tight"); plt.savefig(FIG + "fig_dfs_phase.png", dpi=300, bbox_inches="tight"); plt.close()
print("best-scheme grid (rows p ascending, cols sigma ascending):"); 
for j, p in enumerate(pp): print(f"p={p:.0e}", [names[b] for b in best[j]])

# ---------- (3) pad design under amplitude damping: none vs logical (2 key bits) vs physical (2n key bits)
with open(TAB + "pad_design.tex", "w") as f:
    f.write("\\begin{tabular}{llccc}\n\\toprule\nCode & Pad (key bits) & $\\gamma=0.05$ & $\\gamma=0.1$ & $\\gamma=0.2$\\\\\n\\midrule\n")
    pd = {}
    for c in (st, sh):
        rows = [("no pad (0)", lambda g: avg_fidelity(c, amplitude_damping(g), "raw")),
                ("logical pad (2)", lambda g: avg_fidelity(c, amplitude_damping(g), "padded", pad_keys=logical_pad_keys(c))),
                (f"physical pad ({2*c.n})", lambda g: avg_fidelity(c, amplitude_damping(g), "twirled"))]
        for name, fn in rows:
            vals = [1 - fn(g) for g in (0.05, 0.1, 0.2)]; pd[f"{c.name}|{name}"] = vals
            f.write(f"{'Steane' if c is st else 'Shor'} & {name} & " + " & ".join(sci(v) for v in vals) + "\\\\\n")
        f.write("\\midrule\n" if c is st else "")
    f.write("\\bottomrule\n\\end{tabular}\n")
R["pad_design"] = pd; print(json.dumps(pd, indent=1))
json.dump(R, open("results_dfs.json", "w"), indent=1, default=float)
