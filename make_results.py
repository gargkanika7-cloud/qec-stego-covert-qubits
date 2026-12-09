"""Generates the core figures, tables and numbers (ideal-channel experiments).  Run from code/:  python make_results.py"""
import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from qec_stego import *
from stealth import pad_channel, advantage

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.titlesize": 8, "pdf.fonttype": 42, "axes.linewidth": 0.9})
FIG, TAB = "../figures/", "../tables/"
NAMES = ["unencoded", "bitflip3", "steane7", "shor9"]
LABEL = {"unencoded": "unencoded", "bitflip3": "3-qubit", "steane7": "Steane", "shor9": "Shor"}
MARK = {"unencoded": "o", "bitflip3": "s", "steane7": "^", "shor9": "D"}
codes = {k: Code(k) for k in NAMES}; ud = codes["unencoded"]; R = {}

def sci(x):
    if x == 0: return "0"
    if abs(x) < 1e-13: return r"$<\!10^{-13}$"
    m, e = f"{x:.1e}".split("e"); return rf"${m}\times10^{{{int(e)}}}$"

# ---------------- validation
val = {}
val["unenc_depol"] = [(p, 1 - avg_fidelity(ud, depolarizing(p)), 2 * p / 3) for p in (0.05, 0.1, 0.2)]
bx = lambda p: [np.sqrt(1 - p) * I2, np.sqrt(p) * X]
val["bitflip3_X"] = [(p, 1 - avg_fidelity(codes["bitflip3"], bx(p)), (2 / 3) * (3 * p**2 - 2 * p**3)) for p in (0.05, 0.1, 0.2)]
val["keyavg"] = [(g, 1 - avg_fidelity(codes["bitflip3"], amplitude_damping(g), "padded"),
                  1 - avg_fidelity(codes["bitflip3"], amplitude_damping(g), "twirled"),
                  1 - avg_fidelity(codes["bitflip3"], amplitude_damping(g), "raw")) for g in (0.1, 0.3)]
val["trace_n3"] = stego_vs_cover_trace_distance(3); R["validation"] = val
with open(TAB + "validation.tex", "w") as f:
    f.write("\\begin{tabular}{llccc}\n\\toprule\nCheck & Setting & Simulated & Reference & $|\\Delta|$\\\\\n\\midrule\n")
    for p, s, t in val["unenc_depol"]: f.write(f"Unencoded, depol.\\ ($1-\\bar F$ vs $2p/3$) & $p={p}$ & {s:.5f} & {t:.5f} & {sci(abs(s-t))}\\\\\n")
    for p, s, t in val["bitflip3_X"]: f.write(f"3-qubit, $X$-noise (vs $\\tfrac23(3p^2-2p^3)$) & $p={p}$ & {s:.5f} & {t:.5f} & {sci(abs(s-t))}\\\\\n")
    for g, a, b, c in val["keyavg"]: f.write(f"3-qubit, AD: all 64 keys vs twirl & $\\gamma={g}$ & {a:.5f} & {b:.5f} & {sci(abs(a-b))}\\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")

# ---------------- sweeps
ps = np.logspace(-3, np.log10(0.3), 13)
sweep = lambda ch, mode: {k: [1 - avg_fidelity(c, ch(p), mode) for p in ps] for k, c in codes.items()}
dep, ad_raw, ad_key = sweep(depolarizing, "raw"), sweep(amplitude_damping, "raw"), sweep(amplitude_damping, "twirled")
R["sweep"] = dict(p=ps.tolist(), dep=dep, ad_raw=ad_raw, ad_key=ad_key)
fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.5), sharey=True)
for a, d, t in zip(ax, [dep, ad_raw, ad_key], ["(a) depolarizing", "(b) amplitude damping, no pad", "(c) amplitude damping, with pad"]):
    for k in NAMES: a.plot(ps, d[k], MARK[k] + "-", ms=3, lw=1.7, label=LABEL[k])
    a.set_xscale("log"); a.set_yscale("log"); a.set_title(t); a.set_xlabel(r"noise strength ($p$ or $\gamma$)"); a.grid(alpha=.3, lw=.4)
ax[0].set_ylabel(r"$1-\bar F$"); ax[0].legend(loc="lower right"); plt.tight_layout()
plt.savefig(FIG + "fig_fidelity.pdf"); plt.savefig(FIG + "fig_fidelity.png", dpi=300); plt.close()

levels = [0.001, 0.01, 0.05, 0.1]
rows = [("Depolarizing", depolarizing, "raw", "p"), ("AD, no pad", amplitude_damping, "raw", r"\gamma"), ("AD, key-avg.", amplitude_damping, "twirled", r"\gamma")]
with open(TAB + "infidelity.tex", "w") as f:
    f.write("\\begin{tabular}{llcccc}\n\\toprule\nChannel & Level & Unenc. & 3-qubit & Steane & Shor\\\\\n\\midrule\n")
    for ri, (name, ch, mode, sym) in enumerate(rows):
        for lv in levels:
            vals = [1 - avg_fidelity(codes[k], ch(lv), mode) for k in NAMES]; best = int(np.argmin(vals))
            cells = [("\\textbf{" + sci(v) + "}") if i == best else sci(v) for i, v in enumerate(vals)]
            f.write(f"{name} & ${sym}={lv}$ & " + " & ".join(cells) + "\\\\\n")
        if ri < len(rows) - 1: f.write("\\midrule\n")
    f.write("\\bottomrule\n\\end{tabular}\n")

def crossover(code, chan, mode, lo=1e-3, hi=0.3, it=14):
    f = lambda p: avg_fidelity(code, chan(p), mode) - avg_fidelity(ud, chan(p), "raw")
    if f(lo) <= 0: return None
    if f(hi) > 0: return hi
    for _ in range(it):
        mid = (lo + hi) / 2; lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    return lo
be = {k: dict(depol=crossover(codes[k], depolarizing, "raw"), ad_raw=crossover(codes[k], amplitude_damping, "raw"),
              ad_key=crossover(codes[k], amplitude_damping, "twirled")) for k in ["bitflip3", "steane7", "shor9"]}
R["break_even"] = be
with open(TAB + "breakeven.tex", "w") as f:
    f.write("\\begin{tabular}{lccc}\n\\toprule\nCode & Depolarizing $p^*$ & AD, no pad $\\gamma^*$ & AD, key-avg.\\ $\\gamma^*$\\\\\n\\midrule\n")
    cell = lambda v: "never" if v is None else f"{v:.3f}"
    for k in be: f.write(f"{LABEL[k]} & {cell(be[k]['depol'])} & {cell(be[k]['ad_raw'])} & {cell(be[k]['ad_key'])}\\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")

# ---------------- trade-off figure
fig, ax = plt.subplots(figsize=(3.4, 2.5))
for lvl, st in [(0.01, "o-"), (0.05, "s--")]:
    ax.plot([2 * codes[k].n for k in NAMES], [1 - avg_fidelity(codes[k], depolarizing(lvl)) for k in NAMES], st, ms=4, label=rf"depolarizing $p={lvl}$")
for k in NAMES:
    ax.annotate(LABEL[k], (2 * codes[k].n, 1 - avg_fidelity(codes[k], depolarizing(0.01))), textcoords="offset points", xytext=(3, 5), fontsize=6)
ax.set_yscale("log"); ax.set_xlabel("shared key bits per secret qubit ($2n$)"); ax.set_ylabel(r"$1-\bar F$")
ax.grid(alpha=.3, lw=.4); ax.legend(); plt.tight_layout(); plt.savefig(FIG + "fig_tradeoff.pdf"); plt.savefig(FIG + "fig_tradeoff.png", dpi=300); plt.close()

# ---------------- stealth leakage (synthetic pad-gate noise models)
gs = np.array([0.002, 0.005, 0.01, 0.02, 0.05, 0.1])
models = {"dep": lambda g: {P: depolarizing(g) for P in "XYZ"}, "ad": lambda g: {P: amplitude_damping(g) for P in "XYZ"},
          "ad_eq": lambda g: {P: amplitude_damping(g) for P in "IXYZ"}}
leak = {m: {k: [advantage(codes[k], pad_channel(models[m](g))) for g in gs] for k in NAMES} for m in ["dep", "ad"]}
leak["ad_eq"] = {k: advantage(codes[k], pad_channel(models["ad_eq"](0.01))) for k in NAMES}
slopes = {m: {k: float(np.polyfit(np.log(gs), np.log(leak[m][k]), 1)[0]) for k in NAMES} for m in ["dep", "ad"]}
R["leak"] = dict(g=gs.tolist(), **leak, slopes=slopes)
fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.6), sharey=True)
for a, m, t in zip(ax, ["dep", "ad"], ["(a) depolarizing error after $X,Y,Z$ pad gates ($I$ free)", "(b) amplitude damping after $X,Y,Z$ pad gates"]):
    for k in NAMES: a.plot(gs, leak[m][k], MARK[k] + "-", ms=3, lw=1.7, label=LABEL[k])
    a.plot(gs, leak[m]["steane7"][2] * (gs / gs[2]) ** 3, "k:", lw=.8, label=r"$\propto g^{3}$")
    a.plot(gs, leak[m]["unencoded"][2] * (gs / gs[2]), "k--", lw=.8, label=r"$\propto g^{1}$")
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("pad-gate error $g$"); a.set_title(t, fontsize=7); a.grid(alpha=.3, lw=.4)
ax[0].set_ylabel("eve's advantage"); ax[0].legend(loc="lower right", ncol=2); plt.tight_layout()
plt.savefig(FIG + "fig_leakage.pdf"); plt.savefig(FIG + "fig_leakage.png", dpi=300); plt.close()
with open(TAB + "leakage.tex", "w") as f:
    f.write("\\begin{tabular}{lcccc}\n\\toprule\nPad-gate noise model & Unenc. & 3-qubit & Steane & Shor\\\\\n\\midrule\n")
    f.write("Ideal pad gates & " + " & ".join([sci(1e-16)] * 4) + "\\\\\n")
    for m, nm in [("dep", "Depol.\\ after $X,Y,Z$ only"), ("ad", "Amp.\\ damp.\\ after $X,Y,Z$ only")]:
        f.write(f"{nm}, $g=0.01$ & " + " & ".join(sci(leak[m][k][2]) for k in NAMES) + "\\\\\n")
    f.write("Amp.\\ damp.\\ after all $P$ (incl.\\ $I$), $g=0.01$ & " + " & ".join(sci(leak['ad_eq'][k]) for k in NAMES) + "\\\\\n")
    f.write("\\midrule\nFitted log-log slope, depol. & " + " & ".join(f"{slopes['dep'][k]:.2f}" for k in NAMES) + "\\\\\n")
    f.write("Fitted log-log slope, amp.\\ damp. & " + " & ".join(f"{slopes['ad'][k]:.2f}" for k in NAMES) + "\\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")

json.dump(R, open("results.json", "w"), indent=1, default=float)
print(json.dumps({"break_even": be, "slopes": slopes, "validation_trace": val["trace_n3"]}, indent=1, default=float))
