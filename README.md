# Error-corrected covert quantum communication under collective and independent noise

Simulation code for the paper:

> K. Garg, P. Thaledi and R. Sharma, "Error-corrected covert quantum communication under collective and independent noise", submitted to *Quantum Information Processing* (2026).

The code simulates slot-level covert transmission of one qubit: the secret is encoded in a stabilizer code (3-qubit bit-flip, Steane [[7,1,3]] or Shor [[9,1,3]]) or a decoherence-free subspace (DFS), masked with a Pauli key pad, sent through a noisy channel, and decoded by the receiver. It computes the average fidelity and the eavesdropper's one-shot trace-distance advantage (Adv).

## Requirements

- Python 3.9 or later
- Packages listed in `requirements.txt`:

```
matplotlib==3.9.4
numpy==2.0.2
qiskit==2.2.3
qiskit-ibm-runtime==0.43.1
scipy==1.13.1
```

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Running

```bash
python3 make_results.py      # synthetic noise models: fidelities, thresholds, pad-gate leakage
python3 make_realistic.py    # IBM fake-backend calibration snapshots
python3 run_dfs.py           # collective dephasing: DFS, Steane and DFS+Steane comparison
python3 make_protocol_fig.py # protocol schematic
```

`make_realistic.py` prints the calibration parameters, the break-even storage time and encoder/decoder noise, the calibrated leakage values and the Monte Carlo check of the key-averaging lemma, and writes the corresponding tables and figures.

## Files

| File | Contents |
|---|---|
| `qec_stego.py` | Codes, encoder/recovery maps, noise channels, average fidelity |
| `stealth.py` | Pad channels and the eavesdropper's advantage (worst case over the six Pauli eigenstates) |
| `collective.py` | Collective dephasing noise and the decoherence-free subspace |
| `make_results.py` | Results for the synthetic noise models |
| `make_realistic.py` | Results for the IBM calibration snapshots (Sherbrooke, Kyoto, Brisbane) |
| `run_dfs.py` | DFS, Steane and DFS+Steane under collective and independent noise (Sect. 7.5) |
| `make_protocol_fig.py` | Protocol figure |
| `results.json` | Numerical results for the synthetic noise models, as used in the paper |
| `results_realistic.json` | Numerical results for the calibration snapshots, as used in the paper |
| `results_dfs.json` | Numerical results for the DFS comparison, as used in the paper |
| `requirements.txt` | Package versions used for the paper |

## Notes

- Syndrome extraction is ideal; encoder/decoder noise is modelled phenomenologically.
- The calibration snapshots come from the fake backends in `qiskit-ibm-runtime`; no IBM account is needed.

## Citation

If you use this code, please cite the paper above and the archived version of this repository (Zenodo DOI).

## License

MIT License (see `LICENSE`).
