"""
QEC-protected quantum steganography: exact density-matrix simulation.

Model (idealised, v1):
  secret qubit |psi> -> encode in code C (n physical qubits)
                     -> key-based Pauli pad on each physical qubit
                     -> noisy channel acts independently on each physical qubit
                     -> Bob removes pad, measures syndrome, corrects, decodes
Encoding / decoding / syndrome measurement are noiseless in v1.
Noise acts only on the channel (gate noise = planned extension).

Dependencies: numpy, matplotlib
"""
import itertools
import numpy as np

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
PAULI = {"I": I2, "X": X, "Y": Y, "Z": Z}


def pauli_matrix(s):
    m = np.array([[1.0 + 0j]])
    for ch in s:
        m = np.kron(m, PAULI[ch])
    return m


def pauli_product_string(a, b):
    """Product of two Pauli strings, global phase ignored."""
    table = {("I", "I"): "I"}
    out = []
    for x, y in zip(a, b):
        if x == "I": out.append(y)
        elif y == "I": out.append(x)
        elif x == y: out.append("I")
        else: out.append(({"X", "Y", "Z"} - {x, y}).pop())
    return "".join(out)


def anticommutes(a, b):
    """True if Pauli strings a and b anticommute."""
    c = sum(1 for x, y in zip(a, b) if x != "I" and y != "I" and x != y)
    return c % 2 == 1


# ----------------------------------------------------------------- codes
CODES = {
    "unencoded": dict(n=1, gens=[], logX="X", logZ="Z"),
    "bitflip3": dict(n=3, gens=["ZZI", "IZZ"], logX="XXX", logZ="ZZZ"),
    "steane7": dict(
        n=7,
        gens=["IIIXXXX", "IXXIIXX", "XIXIXIX", "IIIZZZZ", "IZZIIZZ", "ZIZIZIZ"],
        logX="XXXXXXX",
        logZ="ZZZZZZZ",
    ),
    "shor9": dict(
        n=9,
        gens=["ZZIIIIIII", "IZZIIIIII", "IIIZZIIII", "IIIIZZIII",
              "IIIIIIZZI", "IIIIIIIZZ", "XXXXXXIII", "IIIXXXXXX"],
        logX="ZZZZZZZZZ",   # convention: |0_L> = (|000>+|111>)^3
        logZ="XXXXXXXXX",
    ),
}


class Code:
    def __init__(self, name):
        spec = CODES[name]
        self.name, self.n = name, spec["n"]
        self.gens = spec["gens"]
        self.logX, self.logZ = spec["logX"], spec["logZ"]
        n = self.n
        dim = 2 ** n
        # logical |0_L> = projection of |0...0> onto stabiliser space and Z_L=+1
        P = np.eye(dim, dtype=complex)
        for g in self.gens:
            P = P @ (np.eye(dim) + pauli_matrix(g)) / 2
        # |0_L> = +1 eigenstate of logical Z inside the code space
        P = P @ (np.eye(dim) + pauli_matrix(spec["logZ"])) / 2
        v0 = P[:, 0]
        v0 = v0 / np.linalg.norm(v0)
        v1 = pauli_matrix(spec["logX"]) @ v0
        self.V = np.stack([v0, v1], axis=1)            # isometry 2^n x 2
        assert np.allclose(self.V.conj().T @ self.V, np.eye(2)), "bad logical basis"
        for g in self.gens:
            assert np.allclose(pauli_matrix(g) @ self.V, self.V), "not in code space"
        self._build_recovery()

    def _build_recovery(self):
        n, dim = self.n, 2 ** self.n
        G = [pauli_matrix(g) for g in self.gens]
        # lookup table: syndrome -> lowest-weight correction (weight <= 1)
        table = {}
        candidates = ["I" * n] + [
            "I" * q + p + "I" * (n - q - 1) for q in range(n) for p in "XZY"
        ]
        for e in candidates:
            syn = tuple(-1 if anticommutes(g, e) else 1 for g in self.gens)
            table.setdefault(syn, e)
        # Kraus operators of the whole recovery+decode map  K_s = V^dag E_s P_s
        self.kraus = []
        for syn, e in table.items():
            Ps = np.eye(dim, dtype=complex)
            for s, g in zip(syn, G):
                Ps = Ps @ (np.eye(dim) + s * g) / 2
            self.kraus.append(self.V.conj().T @ pauli_matrix(e) @ Ps)

    def encode(self, psi):
        return self.V @ psi

    def recover(self, rho):
        """Syndrome measurement + correction + decode -> 2x2 state.
        Syndromes outside the table (uncorrectable) -> maximally mixed output."""
        out = np.zeros((2, 2), dtype=complex)
        for K in self.kraus:
            out += K @ rho @ K.conj().T
        p_ok = out.trace().real
        return out + (1 - p_ok) * I2 / 2


# -------------------------------------------------------------- channels
def depolarizing(p):
    return [np.sqrt(1 - p) * I2] + [np.sqrt(p / 3) * P for P in (X, Y, Z)]


def amplitude_damping(g):
    return [np.array([[1, 0], [0, np.sqrt(1 - g)]], dtype=complex),
            np.array([[0, np.sqrt(g)], [0, 0]], dtype=complex)]


def phase_damping(lam):
    return [np.array([[1, 0], [0, np.sqrt(1 - lam)]], dtype=complex),
            np.array([[0, 0], [0, np.sqrt(lam)]], dtype=complex)]


def compose_kraus(k2, k1):
    """Kraus ops of channel 'k1 then k2'."""
    return [b @ a for b in k2 for a in k1]


def thermal_relaxation(T1, T2, tau):
    """Amplitude damping (T1) followed by pure dephasing so that coherence decays as exp(-tau/T2). Needs T2 <= 2*T1."""
    g = 1 - np.exp(-tau / T1)
    inv_tphi = 1 / T2 - 1 / (2 * T1)
    lam = 1 - np.exp(-2 * tau * max(inv_tphi, 0.0))
    return compose_kraus(phase_damping(lam), amplitude_damping(g))


def pauli_twirl(kraus):
    """Pauli-twirled version of a single-qubit channel (a Pauli channel)."""
    probs = [sum(abs(np.trace(P @ K) / 2) ** 2 for K in kraus) for P in (I2, X, Y, Z)]
    return [np.sqrt(pr) * P for pr, P in zip(probs, (I2, X, Y, Z)) if pr > 1e-15]


def apply_1q(rho, kraus, i, n):
    """Apply single-qubit Kraus channel on qubit i of an n-qubit density matrix."""
    t = rho.reshape([2] * (2 * n))
    out = np.zeros_like(t)
    for K in kraus:
        a = np.moveaxis(np.tensordot(K, t, axes=([1], [i])), 0, i)
        a = np.moveaxis(np.tensordot(K.conj(), a, axes=([1], [n + i])), 0, n + i)
        out += a
    return out.reshape(2 ** n, 2 ** n)


def apply_channel_all(rho, kraus, n):
    for i in range(n):
        rho = apply_1q(rho, kraus, i, n)
    return rho


# ------------------------------------------------------------ evaluation
# 6 states forming a spherical 3-design: average fidelity over them equals
# the Haar-average fidelity of any qubit channel.
def _s(a, b):
    v = np.array([a, b], dtype=complex)
    return v / np.linalg.norm(v)

STATES = [_s(1, 0), _s(0, 1), _s(1, 1), _s(1, -1), _s(1, 1j), _s(1, -1j)]


def avg_fidelity(code, kraus, mode="raw", pad=None, q_enc=0.0, q_dec=0.0, pad_keys=None):
    """
    mode = 'raw'     : channel as is, no pad
           'twirled' : average over ALL random keys (= Pauli-twirled channel)
           'padded'  : explicit pad (list of Pauli strings) enumerated over all
                       keys -> exact key-average (only feasible for small n)
    """
    n = code.n
    if mode == "twirled":
        kraus = pauli_twirl(kraus)
    fids = []
    for psi in STATES:
        enc = code.encode(psi)
        rho0 = np.outer(enc, enc.conj())
        if q_enc > 0:                      # noisy encoder (phenomenological)
            rho0 = apply_channel_all(rho0, depolarizing(q_enc), n)
        if mode == "padded":
            acc = np.zeros((2, 2), dtype=complex)
            keys = pad_keys if pad_keys is not None else ["".join(k) for k in itertools.product("IXYZ", repeat=n)]
            for key in keys:
                U = pauli_matrix(key)
                r = U @ rho0 @ U.conj().T
                r = apply_channel_all(r, kraus, n)
                r = U.conj().T @ r @ U            # Bob removes the pad
                if q_dec > 0: r = apply_channel_all(r, depolarizing(q_dec), n)
                acc += code.recover(r)
            out = acc / len(keys)
        else:
            r = apply_channel_all(rho0, kraus, n)
            if q_dec > 0:                  # noisy decoder / syndrome stage (phenomenological)
                r = apply_channel_all(r, depolarizing(q_dec), n)
            out = code.recover(r)
        fids.append((psi.conj() @ out @ psi).real)
    return float(np.mean(fids))


def stego_vs_cover_trace_distance(n):
    """Key-averaged stego state vs. the cover (maximally mixed) state, n qubits,
    before the channel. Returns max over the 6 test secrets."""
    keys = list(itertools.product("IXYZ", repeat=n))
    code = Code("bitflip3") if n == 3 else Code("unencoded")
    worst = 0.0
    for psi in STATES:
        enc = code.encode(psi)
        rho0 = np.outer(enc, enc.conj())
        avg = np.zeros_like(rho0)
        for key in keys:
            U = pauli_matrix("".join(key))
            avg += U @ rho0 @ U.conj().T
        avg /= len(keys)
        diff = avg - np.eye(2 ** n) / 2 ** n
        worst = max(worst, 0.5 * np.abs(np.linalg.eigvalsh(diff)).sum())
    return worst


def logical_pad_keys(code):
    """The four logical Pauli pads implemented transversally: I, X_L, Z_L, Y_L."""
    xl, zl = code.logX, code.logZ
    return ["I" * code.n, xl, zl, pauli_product_string(xl, zl)]
