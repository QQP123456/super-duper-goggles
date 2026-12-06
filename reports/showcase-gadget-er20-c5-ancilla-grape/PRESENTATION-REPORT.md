# Second-Topology Showcase: `er18_cyclic_to_c5` (Best: `per_ancilla_T4`)

Generated strictly following [RESULT_PRESENTATION_STANDARD.md](../../docs/notes/RESULT_PRESENTATION_STANDARD.md) and both red lines.

## $C_5$ 30-Atom Weighted Gadget (`D = 1,192,038`, 5 Locked Centers `[0, 27, 18, 1, 7]`)

| Run | Channels | $T_{\max}$ ($\mu$s) | Base $P_{\text{emb,opt}}$ | Fine $P_{\text{emb,opt}}$ | $\langle W_{\text{emb}}\rangle$ / 347 | 4,096-Shot `W=35` | Decoded Legal | Defect |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `grouped_T2` | 2 | 2.0 | 5.17% | 13.38% | 337.86 | 15.16% | 82.25% | 17.75% |
| `per_ancilla_T2` | 25 | 2.0 | 5.17% | 94.29% | 344.87 | 94.60% | 97.46% | 2.54% |
| `grouped_T4` | 2 | 4.0 | 10.07% | 16.82% | 340.62 | 17.55% | 89.67% | 10.33% |
| `per_ancilla_T4` | 25 | 4.0 | 10.07% | 97.97% | 346.37 | 97.88% | 98.66% | 1.34% |

## Cross-Topology Zero-Shot Transfer ($K_{2,3}$ 2-ch $\to C_5$)

- **T = 2.0 $\mu$s**: `5.23%` $\to$ **`7.34%`** (`1.40x`, `+2.10 pp`)
- **T = 4.0 $\mu$s**: `10.12%` $\to$ **`6.66%`** (`0.66x`, `-3.46 pp`)

## SHA-256 Verification

| File | SHA-256 |
|---|---|
| `GADGET_RESULT.png` | `d1b96065c8a6e4c6026390605da156a1cb629780931000dcb3f1c29394e7fc40` |
| `GADGET_KERNEL_LIFT.png` | `a9dc2eb0824a27c52f2a21fd78180b692744a6062859c7d8ff47e6de4665e5c3` |
| `N30_RYDBERG_DENSITY.png` | `1212a4f066cf052de2d85dd448acaf837524f0ec0320db77809b24e7bf637f04` |
| `fig9_second_topology_c5.png` | `c9fde13100c81248d64af06c962c30ddfeefe6d31a165453c70b0520aaf225cc` |
