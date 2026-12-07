# Weighted $K_{2,3}$ Ancilla-Only GRAPE Verification Suite (Best: `per_ancilla_T4`)

Baseline & GRAPE rows evaluated on unified Strang-Chebyshev fine grid ($\Delta t = 0.0125\,\mu$s; 4,096 unrepaired shots).

| Scheme | Policy | $M$ | $T_{\max}$ ($\mu$s) | Fine $P_{\text{emb,opt}}$ | $\langle W_{\text{emb}}\rangle$ / 251 | 4,096-Shot $W^*=45$ | Legal | Illegal | Fine $k_4$ Trap | Shot $k_4$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_T2` | `center_locked` | 0 | 2.0 | 11.69% | 238.54 | 14.72% | 83.01% | 16.99% | 15.73% | 15.50% |
| `baseline_T4` | `center_locked` | 0 | 4.0 | 47.03% | 246.40 | 51.39% | 91.14% | 8.86% | 20.50% | 18.99% |
| `grouped_T2` | `center_locked` | 2 | 2.0 | 50.26% | 245.71 | 51.03% | 92.02% | 7.98% | 6.22% | 5.88% |
| `per_ancilla_T2` | `center_locked` | 26 | 2.0 | 97.77% | 250.50 | 97.95% | 99.27% | 0.73% | 0.35% | 0.29% |
| `grouped_T4` | `center_locked` | 2 | 4.0 | 77.45% | 249.45 | 77.64% | 98.00% | 2.00% | 2.62% | 2.81% |
| `per_ancilla_T4` | `center_locked` | 26 | 4.0 | 99.47% | 250.89 | 99.24% | 99.85% | 0.15% | 0.03% | 0.02% |

Notes:
- `4,096-Shot W*` is obtained from center-atom readout and two-stage exact lift-back without classical repair; this does not require all ancillas to sit in the embedded ground state and can therefore slightly exceed `Fine P_emb,opt`.
- All GRAPE runs exited cleanly at fixed L-BFGS-B iteration caps (`STOP: TOTAL NO. of ITERATIONS REACHED LIMIT`, recorded under `stopping_status` and `fg_evals` in `planA_v2_ancilla_grape_summary.json`).

## SHA-256 Verification

| File | SHA-256 |
|---|---|
| `N31_RYDBERG_DENSITY.png` | `ad20cce2153cb3da5379efd5c4eff7aacc53a18b13da5485cae7fe113644a38b` |
| `fig_k23_convergence.png` | `86141b925d6e8fbbb4091aa7f0f6714066b79afc0a956e3972bc1cbd32fc9892` |
| `fig_k23_success_rates.png` | `20e7cde0e4fc9740db3920969af0d64fbcf886b1069deb0882918865e4934b3c` |
| `fig_k23_trap_suppression.png` | `077cbc2c0fd0fc1419ae9bee7e44813caf5ff8a37a74f3dee1ecb26a9e1a665a` |
| `fig_k23_perf_and_traps.png` | `6af37b7bcee63dc8cab056fbcd01de97ce28ca374598c225e8b900407d45f63a` |
| `fig_k23_mechanism_waveform.png` | `c191686c913d7950a311f677e92b922a2865b07154c4a7520d09c48c67f2d827` |
| `fig_k23_detuning_envelope.png` | `7d8d4dc5d7a405b77528b8ea2aa15fc9bceae9b3c9345ff94bf587f3914638be` |
| `fig_k23_top6_shots.png` | `c128f21aa93aedc5ed382f48bf62a0c30392eedce3945da86f7443b112967f6e` |
| `fig_k23_lift_stage1.png` | `73b3a197a4dd6817b58ebc97a31282ba53e07200c60f6fee428c8f15fdf9ff56` |
| `fig_k23_lift_stage2.png` | `c096c2a3cfa3525fac7f7d791bbf4ad39493c63fc3b002832a6c48e292fa5203` |
| `fig_k23_rydberg_density.png` | `ad20cce2153cb3da5379efd5c4eff7aacc53a18b13da5485cae7fe113644a38b` |
