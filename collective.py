"""Collective dephasing, decoherence-free subspace (DFS) and pad-compatibility experiments."""
import itertools, numpy as np
from numpy.polynomial.hermite_e import hermegauss
from qec_stego import *


class DFS2(Code):
    """Two-qubit decoherence-free subspace for collective dephasing: |0_L>=|01>, |1_L>=|10>.
    Recovery = detect leakage out of the code space (projector); detected failures -> maximally mixed output."""
    def __init__(self):
        self.name, self.n, self.gens, self.logX, self.logZ = "dfs2", 2, [], "XX", "ZI"
        V = np.zeros((4, 2), dtype=complex); V[1, 0] = 1; V[2, 1] = 1     # |01>, |10>
        self.V = V
        Pi = V @ V.conj().T
        self.kraus = [V.conj().T @ Pi]


_cache = {}
def dephasing_matrix(n, sigma, pad, deg=20):
    """K[a,b] = E_{phi,signs}[ exp(-i phi/2 (z_a - z_b)) ]  so that  E[U rho U^dag] = rho (elementwise*) K.
    pad='physical': average also over all 2^n random sign patterns (a pad X/Y flips the sign of that qubit's rotation)."""
    key = (n, round(sigma, 12), pad)
    if key in _cache: return _cache[key]
    idx = np.arange(2 ** n); bits = (idx[:, None] >> (n - 1 - np.arange(n))) & 1
    sign_list = list(itertools.product([1, -1], repeat=n)) if pad == "physical" else [tuple([1] * n)]
    x, w = hermegauss(deg); w = w / np.sqrt(2 * np.pi)
    K = np.zeros((2 ** n, 2 ** n), dtype=complex)
    for s in sign_list:
        zsum = (np.array(s)[None, :] * (1 - 2 * bits)).sum(axis=1)
        PH = np.exp(-0.5j * sigma * x[:, None] * zsum[None, :])           # (nodes, 2^n)
        K += (PH.T * w) @ PH.conj()
    K /= len(sign_list); _cache[key] = K
    return K


def collective_dephase(rho, n, sigma, signs=None, pad="none"):
    return rho * dephasing_matrix(n, sigma, pad)


def fidelity_collective(code, sigma, p, pad="none"):
    """Average fidelity under collective dephasing (std sigma) followed by independent depolarizing (p) per qubit.
    pad = 'none' | 'logical' : collective symmetry preserved (a logical Pauli flips all signs together; sigma-symmetric)
        = 'physical'         : independent random Pauli on every qubit -> random sign pattern on the rotation angles."""
    n = code.n; K = dephasing_matrix(n, sigma, "physical" if pad == "physical" else "none"); fids = []
    for psi in STATES:
        enc = code.encode(psi); r = np.outer(enc, enc.conj()) * K
        if p > 0: r = apply_channel_all(r, depolarizing(p), n)
        out = code.recover(r); fids.append((psi.conj() @ out @ psi).real)
    return float(np.mean(fids))


def dfs_effective_channel(p):
    """Effective logical channel of the DFS pair under independent depolarizing noise (collective dephasing acts as a
    global phase on the code space). Returns Kraus list of a trace-preserving single-qubit channel
    (detected leakage replaced by the maximally mixed state)."""
    d = DFS2(); V = d.V; Pi = V @ V.conj().T
    E = depolarizing(p); K = []
    for a in E:
        for b in E:
            K.append(V.conj().T @ Pi @ np.kron(a, b) @ V)
    S = sum(k.conj().T @ k for k in K)
    f = 1 - S[0, 0].real
    assert np.allclose(S, (1 - f) * I2), "success probability not state independent"
    if f > 1e-15: K += [np.sqrt(f) / 2 * P for P in (I2, X, Y, Z)]
    return K, f


if __name__ == "__main__":
    ud, dfs, st = Code("unencoded"), DFS2(), Code("steane7")
    # sanity 1: pure collective dephasing -> DFS perfect with no pad / logical pad, damaged by physical pad
    for sg in (0.3, 1.0):
        print(f"sigma={sg}: unenc {1-fidelity_collective(ud,sg,0):.4e} | dfs(logical pad) {1-fidelity_collective(dfs,sg,0,'logical'):.2e} "
              f"| dfs(physical pad) {1-fidelity_collective(dfs,sg,0,'physical'):.4e} | steane(logical) {1-fidelity_collective(st,sg,0,'logical'):.4e} "
              f"| steane(physical) {1-fidelity_collective(st,sg,0,'physical'):.4e}")
    # analytic check unencoded: coherence c=exp(-sigma^2/2); avg infidelity = (1-c)/3
    sg = 0.7; print("analytic unenc:", (1 - np.exp(-sg**2 / 2)) / 3, "sim:", 1 - fidelity_collective(ud, sg, 0))
    # analytic check physical-pad DFS: coherence factor (1+exp(-2 sigma^2))/2
    c = (1 + np.exp(-2 * sg**2)) / 2; print("analytic dfs(physical):", (1 - c) / 3, "sim:", 1 - fidelity_collective(dfs, sg, 0, "physical"))
    # sanity 2: independent noise only
    p = 0.01; K, f = dfs_effective_channel(p)
    print("p=0.01  unenc", 1 - avg_fidelity(ud, depolarizing(p)), "| dfs sim", 1 - fidelity_collective(dfs, 0.0, p, "logical"),
          "| dfs via eff channel", 1 - avg_fidelity(ud, K), "| leak prob f", f, "| steane", 1 - fidelity_collective(st, 0.0, p, "logical"),
          "| dfs+steane", 1 - avg_fidelity(st, K, "twirled"))
