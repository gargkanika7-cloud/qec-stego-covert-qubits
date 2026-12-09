"""Calibration-snapshot (fake-backend) experiments: memory delay, noisy encoder/decoder, calibrated pad-gate leakage,
and Monte-Carlo check of the key-averaging lemma on the Steane code."""
import json, warnings, numpy as np, matplotlib
warnings.filterwarnings("ignore"); matplotlib.use("Agg")
import matplotlib.pyplot as plt
from qiskit_ibm_runtime.fake_provider import FakeSherbrooke, FakeKyoto, FakeBrisbane
from qec_stego import *
from stealth import pad_channel, advantage

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.titlesize": 8, "pdf.fonttype": 42, "axes.linewidth": 0.9})
FIG, TAB = "../figures/", "../tables/"
NAMES = ["unencoded", "bitflip3", "steane7", "shor9"]
LABEL = {"unencoded": "unencoded", "bitflip3": "3-qubit", "steane7": "Steane", "shor9": "Shor"}
MARK = {"unencoded": "o", "bitflip3": "s", "steane7": "^", "shor9": "D"}
codes = {k: Code(k) for k in NAMES}
def sci(x):
    if x < 1e-13: return r"$<\!10^{-13}$"
    m, e = f"{x:.1e}".split("e"); return rf"${m}\times10^{{{int(e)}}}$"
R = {}

# ---------------------------------------------------------------- calibration snapshots
cal = {}
for B in (FakeSherbrooke, FakeKyoto, FakeBrisbane):
    b = B(); t = b.target; nq = t.num_qubits
    med = lambda v: float(np.nanmedian(v))
    T1 = med([t.qubit_properties[q].t1 for q in range(nq)]); T2 = med([t.qubit_properties[q].t2 for q in range(nq)])
    g = lambda op, f: med([getattr(t[op][(q,)], f) for q in range(nq) if (q,) in t[op] and t[op][(q,)] is not None])
    cal[b.name] = dict(T1=T1, T2=min(T2, 2 * T1), eps_x=g("x", "error"), eps_id=g("id", "error"), eps_sx=g("sx", "error"),
                       t_x=g("x", "duration"), eps_rz=g("rz", "error"), t_rz=g("rz", "duration"))
R["calibration"] = cal
with open(TAB + "backend.tex", "w") as f:
    f.write("\\begin{tabular}{lccccc}\n\\toprule\nSnapshot & $T_1$ ($\\mu$s) & $T_2$ ($\\mu$s) & $\\epsilon_{x}=\\epsilon_{id}$ & $t_{x}$ (ns) & $\\epsilon_{rz}$\\\\\n\\midrule\n")
    for n, c in cal.items():
        f.write(f"{n.replace('_', ' ')} & {c['T1']*1e6:.0f} & {c['T2']*1e6:.0f} & {sci(c['eps_x'])} & {c['t_x']*1e9:.0f} & {c['eps_rz']:.0f}\\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")
S = cal["fake_sherbrooke"]
print("calibration:", json.dumps(cal, indent=1))

# ---------------------------------------------------------------- (1) fidelity vs memory delay
taus = np.logspace(np.log10(0.5e-6), np.log10(100e-6), 13)
ch = lambda tau: thermal_relaxation(S["T1"], S["T2"], tau)
raw = {k: [1 - avg_fidelity(codes[k], ch(t), "raw") for t in taus] for k in NAMES}
key = {k: [1 - avg_fidelity(codes[k], ch(t), "twirled") for t in taus] for k in NAMES}
def cross(code, mode, lo=0.5e-6, hi=100e-6, it=14):
    f = lambda t: avg_fidelity(code, ch(t), mode) - avg_fidelity(codes["unencoded"], ch(t), "raw")
    if f(lo) <= 0: return None
    if f(hi) > 0: return hi
    for _ in range(it):
        mid = np.sqrt(lo * hi); lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    return lo
be = {k: {"raw": cross(codes[k], "raw"), "key": cross(codes[k], "twirled")} for k in ["bitflip3", "steane7", "shor9"]}
R["delay"] = dict(tau=taus.tolist(), raw=raw, key=key, break_even=be)
print("break-even delay (us):", {k: {m: (v * 1e6 if v else None) for m, v in d.items()} for k, d in be.items()})

fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.5), sharey=True)
for a, d, t in zip(ax, [raw, key], ["(a) thermal relaxation, no pad", "(b) thermal relaxation, key-averaged pad"]):
    for k in NAMES: a.plot(taus * 1e6, d[k], MARK[k] + "-", ms=3, lw=1.7, label=LABEL[k])
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel(r"storage time $\tau$ ($\mu$s)"); a.set_title(t); a.grid(alpha=.3, lw=.4)
ax[0].set_ylabel(r"$1-\bar F$"); ax[0].legend(loc="lower right"); plt.tight_layout()
plt.savefig(FIG + "fig_delay.pdf"); plt.savefig(FIG + "fig_delay.png", dpi=300); plt.close()

# ---------------------------------------------------------------- (2) noisy encoder / decoder
tau0 = 10e-6
qs = np.logspace(-4, np.log10(3e-2), 9)
enc = {k: [1 - avg_fidelity(codes[k], ch(tau0), "twirled", q_enc=q, q_dec=q) for q in qs] for k in NAMES}
def cross_q(code, lo=1e-5, hi=0.05, it=14):
    f = lambda q: avg_fidelity(code, ch(tau0), "twirled", q_enc=q, q_dec=q) - avg_fidelity(codes["unencoded"], ch(tau0), "raw", q_enc=q, q_dec=q)
    if f(lo) <= 0: return None
    if f(hi) > 0: return hi
    for _ in range(it):
        mid = np.sqrt(lo * hi); lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    return lo
beq = {k: cross_q(codes[k]) for k in ["steane7", "shor9"]}
R["encnoise"] = dict(tau0=tau0, q=qs.tolist(), infid=enc, break_even_q=beq)
print("break-even encoder/decoder noise q:", beq)
fig, ax = plt.subplots(figsize=(3.4, 2.5))
for k in NAMES: ax.plot(qs, enc[k], MARK[k] + "-", ms=3, lw=1.7, label=LABEL[k])
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel(r"encoder/decoder depolarizing noise $q$ (per qubit)")
ax.set_ylabel(r"$1-\bar F$"); ax.grid(alpha=.3, lw=.4); ax.legend(); plt.tight_layout()
plt.savefig(FIG + "fig_encnoise.pdf"); plt.savefig(FIG + "fig_encnoise.png", dpi=300); plt.close()

# ---------------------------------------------------------------- (3) leakage with calibrated pad-gate noise
# Pad gate P: I -> id, X -> x, Y -> x followed by virtual rz (free), Z -> rz (virtual, error-free).
# Qiskit 'error' = average gate infidelity; depolarizing(p) has avg infidelity 2p/3  ->  p = 1.5*eps.
leak = {}
rows = [("Sherbrooke snapshot", cal["fake_sherbrooke"], 1), ("Kyoto snapshot", cal["fake_kyoto"], 1),
        ("Brisbane snapshot", cal["fake_brisbane"], 1), ("Sherbrooke, errors $\\times 10$", cal["fake_sherbrooke"], 10)]
with open(TAB + "leak_backend.tex", "w") as f:
    f.write("\\begin{tabular}{lcccc}\n\\toprule\nCalibrated pad-gate noise & Unenc. & 3-qubit & Steane & Shor\\\\\n\\midrule\n")
    for name, c, mult in rows:
        pg = 1.5 * c["eps_x"] * mult
        phi = pad_channel({"I": depolarizing(pg), "X": depolarizing(pg), "Y": depolarizing(pg), "Z": None})
        adv = {k: advantage(codes[k], phi) for k in NAMES}; leak[name] = dict(p_gate=pg, adv=adv)
        f.write(f"{name} & " + " & ".join(sci(adv[k]) for k in NAMES) + "\\\\\n")
    phi_eq = pad_channel({P: depolarizing(1.5 * S["eps_x"]) for P in "IXYZ"})
    adv_eq = {k: advantage(codes[k], phi_eq) for k in NAMES}; leak["equalized"] = adv_eq
    f.write("Equalized (physical gate for every $P$) & " + " & ".join(sci(adv_eq[k]) for k in NAMES) + "\\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")
R["leak_calibrated"] = leak
print("calibrated leakage:", json.dumps(leak, indent=1))

# ---------------------------------------------------------------- (4) Monte-Carlo check of key-averaging lemma (Steane, AD)
rng = np.random.default_rng(7); code = codes["steane7"]; n = 7; g = 0.1; K = amplitude_damping(g)
vals = []
for _ in range(1500):
    key_str = "".join(rng.choice(list("IXYZ"), size=n)); U = pauli_matrix(key_str); f_ = []
    for psi in STATES:
        e = code.encode(psi); r = U @ np.outer(e, e.conj()) @ U.conj().T
        r = apply_channel_all(r, K, n); r = U.conj().T @ r @ U
        out = code.recover(r); f_.append((psi.conj() @ out @ psi).real)
    vals.append(np.mean(f_))
mc = dict(mean=float(np.mean(vals)), se=float(np.std(vals) / np.sqrt(len(vals))), twirled=avg_fidelity(code, K, "twirled"),
          raw=avg_fidelity(code, K, "raw"), keys=len(vals), gamma=g)
R["mc_lemma2"] = mc; print("MC lemma-2 check:", mc)
json.dump(R, open("results_realistic.json", "w"), indent=1, default=float)
print("done")
