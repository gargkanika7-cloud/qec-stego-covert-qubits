"""
Stealth (secrecy) analysis under key-dependent pad-gate noise.

Eve's one-shot advantage in telling a secret slot from a dummy slot =
trace distance between the KEY-AVERAGED blocks she would see.
  secret slot : encode(psi), pad, [noisy pad gates]
  dummy  slot : encode(I/2), pad, [noisy pad gates]     (logical state maximally mixed)

Per-qubit key-averaged pad channel:  Phi(rho) = 1/4 * sum_P  N_P( P rho P^dag )
  N_P = noise attached to executing pad gate P.
"""
import numpy as np
from qec_stego import *

def pad_channel(noise_for):   # noise_for: dict P -> list of Kraus ops (or None = noiseless)
    kraus = []
    for P, mat in zip("IXYZ", (I2, X, Y, Z)):
        Ks = noise_for.get(P) or [I2]
        kraus += [0.5 * K @ mat for K in Ks]          # sqrt(1/4) = 1/2
    return kraus

def block_states(code, phi, psi):
    n = code.n
    enc = code.encode(psi); rs = np.outer(enc, enc.conj())
    rd = code.V @ (I2 / 2) @ code.V.conj().T
    for i in range(n):
        rs = apply_1q(rs, phi, i, n); rd = apply_1q(rd, phi, i, n)
    return rs, rd

def advantage(code, phi):
    worst = 0.0
    for psi in STATES:
        rs, rd = block_states(code, phi, psi)
        worst = max(worst, 0.5 * np.abs(np.linalg.eigvalsh(rs - rd)).sum())
    return worst

if __name__ == "__main__":
    codes = [Code(k) for k in ["unencoded", "bitflip3", "steane7"]]
    print("Eve's one-shot trace-distance advantage (worst case over secrets)\n")
    print(f"{'gate noise':34}{'level':>8}" + "".join(f"{c.name:>12}" for c in codes))
    for g in [0.0, 0.001, 0.01, 0.05]:
        rows = {
          "ideal pad gates": {},
          "depolarizing after X,Y,Z (I free)": {P: depolarizing(g) for P in "XYZ"},
          "amp-damping after X,Y,Z (I free)":  {P: amplitude_damping(g) for P in "XYZ"},
          "amp-damping after ALL incl. I":     {P: amplitude_damping(g) for P in "IXYZ"},
        }
        for name, nz in rows.items():
            if g == 0.0 and name != "ideal pad gates": continue
            phi = pad_channel(nz)
            print(f"{name:34}{g:8.3f}" + "".join(f"{advantage(c, phi):12.2e}" for c in codes))
