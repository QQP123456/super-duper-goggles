# Research Roadmap & Experiment Status (`super-duper-goggles` — Route A Paper)

## Paper Positioning (Confirmed Route A: Standalone Non-UDG Gadget Paper)
- **Core Pipeline**: Pure local MWIS reduction (no `tiny_solver`, no `struction`) $\to$ Weighted King's-grid gadget (`UnitDiskMapping.jl`) $\to$ Locked-Center Ancilla-Only GRAPE (26/25-ch physical speed-limit benchmark + 2-ch role-grouped zero-shot transferable schedule) $\to$ Macro-scale hardware survival & Monte Carlo defect decoding.
- **Native UDG Boundary (Paper 2)**: Native UDG instances are handled by UDG-preserving deletion reduction at zero gadget overhead and documented only in the Introduction / framework diagram. Standalone Paper 2 memo: explore local weight-proportional detuning $\Delta_i(t) = \tilde{w}_i\,\Delta_{\text{global}}(t)$ on the native UDG MPS-GRAPE solver (without modifying frozen baseline `full-pipeline/src/quantum/model/`).
- **Unified Physics Rationale for Locking Centers** (never frame as classical compute savings, since adjoint cost is invariant across 2/26/31 channels):
  1. Preserves exact original MWIS weight encoding without altering $H(T)$.
  2. Decouples ancilla chain dynamics from problem weights, enabling zero-shot cross-weight transfer with 2 grouped ancilla channels (whereas unlocking centers overfits specific weights).
  3. Keeps logical center sites statically weight-calibrated, minimizing crosstalk and control error budget.

## Completed Milestones
1. **Plan A v2 (`er20_cyclic_nonudg`) & Plan B**:
   - 2-connected leaf-free ER(20, 33) $\xrightarrow{\text{pure local, } 2\times\text{fold2}}$ 5v $K_{2,3}$ (`z20, z21`) $\to$ 31-atom King's-grid (`413 -> 31` atoms, `-92.49%`), exact 1.1M-dim $^{87}\text{Rb}$ evolution + 4,096 shots + double-lift (`reports/showcase-gadget-er20-cyclic/`).
   - Macro-scale survival, pure-local vs `struction` ablation (`-46.1%` atoms, $2\times$ detuning clarity), 15/15 exact verification, and Monte Carlo defect decoding (`planB_summary.json`, `figures/fig6_planB_noise_and_defects.{png,pdf}`).
2. **4-Way Locked-Center Ancilla-Only GRAPE (`er20_cyclic_nonudg`)**:
   - Implemented in [planA_v2_ancilla_grape.jl](planA_v2_ancilla_grape.jl), [planA_v2_ancilla_grape_decode.py](planA_v2_ancilla_grape_decode.py), [planA_v2_ancilla_grape_summary.json](planA_v2_ancilla_grape_summary.json), [fig7_ancilla_grape_4way_comparison.png](figures/fig7_ancilla_grape_4way_comparison.png), and [reports/showcase-gadget-er20-ancilla-grape/](../reports/showcase-gadget-er20-ancilla-grape/PRESENTATION-REPORT.md).
   - `grouped_T2` (`11.88% -> 50.26%`), `per_ancilla_T2` (`97.77%`), `grouped_T4` (`47.50% -> 77.45%`), `per_ancilla_T4` (`99.47%`, `99.24%` lifted `W=45`, `0.15%` defects, max `|delta_a|=0.372 MHz`).
3. **P0-1: Five-Method Control Ablations (`er20_cyclic_nonudg`, 8 runs + decode)**:
   - Summarized in [planA_v2_ablation_summary.json](planA_v2_ablation_summary.json) & [planA_v2_ablation_summary.csv](planA_v2_ablation_summary.csv).
   - `global_od` (`global_T2 = 48.63%`, `global_T4 = 80.57%`) lags 26-ch `per_ancilla` by `18.9–49.1 pp`; `all_atoms` unlocked (`all31_T2 = 98.26%`, `all31_T4 = 99.50%`) proves locking all 5 logical centers costs only `0.49 pp` (`T=2 μs`) and `0.03 pp` (`T=4 μs`).
4. **P0-2a: 16-Instance Random-Weight Zero-Shot Transfer (`K_{2,3}`)**:
   - Summarized in [planA_v2_multiweight_transfer.json](planA_v2_multiweight_transfer.json) & [planA_v2_multiweight_transfer.csv](planA_v2_multiweight_transfer.csv) + [fig8_ablation_and_multiweight_transfer.png](figures/fig8_ablation_and_multiweight_transfer.png).
   - On `same_opt_00111` (n=8), `per_ancilla_T2` achieves `93.31%` mean zero-shot (`8/8` wins, `6.64x` baseline); on `flipped_opt_11000` (n=8), even linear adiabatic baseline collapses (`0.55%–1.86%`), cleanly bounding single-branch transfer.
5. **P0-2b: Second Irreducible Kernel Topology (`er18_cyclic_to_c5`, 30-atom $C_5$) + Showcase**:
   - Edge-preserving 4-rule pure-local reduction (`enable_fold2=False`, `planA_local_reducer.py`) $\to$ weighted 5v $C_5$ $\to$ 30a/35e King's-grid (`453 -> 30`, `-93.38%`, `D = 1,192,038`, `gap = 0.4909 MHz` at `a=5.20 μm`).
   - `C_5 per_ancilla_T2`: `5.17% -> 94.29%` (`W=35` shots `94.60%`); `C_5 per_ancilla_T4`: `10.07% -> 97.97%` (`W=35` shots `97.88%`, legal `98.66%`). Fixed non-center weight grouping in `build_channel_map` (`anc_chain_w28` vs `anc_end_w14`).
   - Summary & figures in [planA_v3_c5_summary.json](planA_v3_c5_summary.json), [fig9_second_topology_c5.png](figures/fig9_second_topology_c5.png), and [reports/showcase-gadget-er20-c5-ancilla-grape/](../reports/showcase-gadget-er20-c5-ancilla-grape/PRESENTATION-REPORT.md).

## Deferred Backlog (TODO for Subsequent Rounds)
- **P0-3 (Hardware Noise Robustness)**: Quasi-static Rabi/detuning jitter ($\pm 1\%\text{–}3\%$), thermal position fluctuation ($\sigma_r \approx 0.05\text{–}0.10\,\mu\text{m}$), and $^{87}\text{Rb}$ 300 K decoherence verifying `2 μs` advantage over `4 μs`.
- **P0-4 (Blockade Subspace Leakage Check)**: Full $2^N$ vs blockade subspace comparison on a 10–14 atom sub-gadget, or tighter lattice check at $a = 4.8\,\mu\text{m}$ where $V(\sqrt{2}a) > 2.5\,\Omega_{\max}$.
- **P1-5 (Cross-Scale Scalability Transfer)**: Zero-shot transfer of 2-channel grouped ancilla pulses trained on 31 atoms to larger or different-topology King's-grid gadgets.
- **P1-6 (Low-Rank Spatiotemporal Separable Control)**: Test $\delta_i(t) = \sum_{r=1}^{R} a_{i,r}\,\sin^2(\pi t/T)\,u_r(t)$ ($R=1\text{–}4$ dynamic waveforms $\times$ static SLM spatial masks) to preserve exact $H(T)$ encoding equivalence while minimizing dynamic RF channels.
