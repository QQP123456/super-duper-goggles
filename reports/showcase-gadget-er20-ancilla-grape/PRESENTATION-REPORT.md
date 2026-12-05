# Ancilla-Only GRAPE Showcase on `er20_cyclic_nonudg` (Best: `per_ancilla_T4`)

Generated strictly following [RESULT_PRESENTATION_STANDARD.md](../../docs/notes/RESULT_PRESENTATION_STANDARD.md) and both red lines:
1. **Locked center atoms & boundary-zero ancilla detuning**: The 5 logical center atoms (`[1, 0, 29, 19, 7]`) remain strictly at $\tilde{w}_c \Delta_{\text{base}}(t)$ for all $t \in [0, T]$; ancilla offsets use a $\sin^2(\pi t / T)$ window so $\delta_a(0)=\delta_a(T)=0$ and $H(T)$ is completely unmodified.
2. **Strictly answer-blind objective**: Minimize $-\langle \psi(T)|\hat{W}_{\text{emb}}|\psi(T)\rangle + \lambda_{\text{smooth}} \sum (\Delta_t \delta)^2$ with zero knowledge of optimal bitstrings.

## 4-Way + Baseline Comparison (`D = 1,096,580`, 31-Atom Weighted $K_{2,3}$ Gadget)

| Experiment | Channels | $T_{\max}$ ($\mu$s) | Exact $P_{\text{emb,opt}}$ | $\langle W_{\text{emb}}\rangle$ / 251 | 4,096-Shot `W=45` Exact | Decoded Legal | Copy-Line Defect | $k_4$ Trap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_T2` | 0 | 2.0 | 11.88% | 238.55 | N/A | N/A | N/A | 15.78% |
| `baseline_T4` | 0 | 4.0 | 47.50% | 246.43 | 52.59% | 91.87% | 8.13% | 20.16% |
| `grouped_T2` | 2 | 2.0 | 50.26% | 245.71 | 51.03% | 92.02% | 7.98% | 5.88% |
| `per_ancilla_T2` | 26 | 2.0 | 97.77% | 250.50 | 97.95% | 99.27% | 0.73% | 0.29% |
| `grouped_T4` | 2 | 4.0 | 77.45% | 249.45 | 77.64% | 98.00% | 2.00% | 2.81% |
| `per_ancilla_T4` | 26 | 4.0 | 99.47% | 250.89 | 99.24% | 99.85% | 0.15% | 0.02% |

## Zero-Shot Cross-Weight Generalization (`planA_nonudg_16v`, `[4,4,3,3,3]`, $W_{\text{emb}}^* = 201$)

- **T = 2.0 $\mu$s (`grouped_T2` pulse, zero retraining)**: `8.87%` $\to$ **`42.45%`** (`4.79x`, `+33.58 pp`).
- **T = 4.0 $\mu$s (`grouped_T4` pulse, zero retraining)**: `38.46%` $\to$ **`75.26%`** (`1.96x`, `+36.79 pp`).

## Deliverables & SHA-256 Verification

| File | SHA-256 |
|---|---|
| `GADGET_RESULT.png` | `2e0f7ab7f717333b196d03ed75612cc83247bfc7ce423f0048e5c778663f693d` |
| `GADGET_KERNEL_LIFT.png` | `1ab32bea4fed18a8bf010e84fed1d44b72a6261065f0b7f377bd62ea69fa3235` |
| `N31_RYDBERG_DENSITY.png` | `9cf0e1c5df9b611c64b073972d162f9bb060a355a2a72b26b358df2e633d3ebc` |
| `fig7_ancilla_grape_4way_comparison.png` | `b5da121edc1074a0649015a135bd3c66cf9cdf6455987002af6388c7d1c77fbe` |
