# Research Roadmap & Experiment Status (`super-duper-goggles` — Route A Paper)

## Paper Positioning (Confirmed Route A: Standalone Non-UDG Gadget Paper)
- **Core Pipeline**: Pure local MWIS reduction (no `tiny_solver`, no `struction`) $\to$ Weighted King's-grid gadget (`UnitDiskMapping.jl`) $\to$ Locked-Center Ancilla-Only GRAPE (26-ch physical speed-limit benchmark + 2-ch role-grouped zero-shot transferable schedule) $\to$ Plan B macro-scale hardware survival & Monte Carlo defect decoding.
- **Native UDG Boundary (Paper 2)**: Native UDG instances are handled by UDG-preserving deletion reduction at zero gadget overhead and documented only in the Introduction / framework diagram. Standalone Paper 2 memo: explore local weight-proportional detuning $\Delta_i(t) = \tilde{w}_i\,\Delta_{\text{global}}(t)$ on the native UDG MPS-GRAPE solver (without modifying frozen baseline `full-pipeline/src/quantum/model/`).
- **Unified Physics Rationale for Locking Centers** (never frame as classical compute savings, since adjoint cost is invariant across 2/26/31 channels):
  1. Preserves exact original MWIS weight encoding without altering $H(T)$.
  2. Decouples ancilla chain dynamics from problem weights, enabling zero-shot cross-weight transfer with 2 grouped ancilla channels (whereas unlocking centers overfits specific weights).
  3. Keeps logical center sites statically weight-calibrated, minimizing crosstalk and control error budget.

## Completed Milestones
1. **Plan A v2 (`er20_cyclic_nonudg`) & Plan B**:
   - 2-connected leaf-free ER(20, 33) $\xrightarrow{\text{pure local, } 2\times\text{fold2}}$ 5v $K_{2,3}$ (`z20, z21`) $\to$ 31-atom King's-grid (`413 -> 31` atoms, `-92.49%`), exact 1.1M-dim $^{87}\text{Rb}$ evolution + 4,096 shots + double-lift (`reports/showcase-gadget-er20-cyclic/`).
   - Plan B macro-scale survival, pure-local vs `struction` ablation (`-46.1%` atoms, $2\times$ detuning clarity), 15/15 exact verification, and Monte Carlo defect decoding (`planB_summary.json`, `figures/fig6_planB_noise_and_defects.{png,pdf}`).
2. **4-Way Locked-Center Ancilla-Only GRAPE (`er20_cyclic_nonudg`)**:
   - Implemented in [planA_v2_ancilla_grape.jl](planA_v2_ancilla_grape.jl), [planA_v2_ancilla_grape_decode.py](planA_v2_ancilla_grape_decode.py), [planA_v2_ancilla_grape_summary.json](planA_v2_ancilla_grape_summary.json), [fig7_ancilla_grape_4way_comparison.png](figures/fig7_ancilla_grape_4way_comparison.png), and [reports/showcase-gadget-er20-ancilla-grape/](../reports/showcase-gadget-er20-ancilla-grape/PRESENTATION-REPORT.md).
   - `grouped_T2` (`11.88% -> 50.26%`, zero-shot `planA_16v` transfer `8.87% -> 42.45%`), `per_ancilla_T2` (`97.77%`), `grouped_T4` (`47.50% -> 77.45%`, transfer `38.46% -> 75.26%`), `per_ancilla_T4` (`99.47%`, `99.24%` lifted `W=45`, `0.15%` defects, max `|delta_a|=0.372 MHz`).

## Active P0 Priorities (In Progress)
- **P0-1 (Ablations)**: `global_od` (global $\Omega,\Delta$ with static center/ancilla weight ratio) and `all_atoms` (31-ch unlocked) at $T = 2.0, 4.0\,\mu\text{s}$ on `er20_cyclic_nonudg`.
- **P0-2a (Multi-Weight Zero-Shot Transfer)**: Statistical evaluation across 16 diverse weighted $K_{2,3}$ instances (8 same-side `00111` + 8 flipped-side `11000`).
- **P0-2b (2nd Irreducible Kernel Topology)**: Mine a 2-connected leaf-free non-UDG reducing purely locally to an irreducible weighted odd-cycle $C_5$ (`30` atoms, $D = 1{,}192{,}038$), embed, verify double-lift, and run Ancilla-GRAPE + cross-topology transfer.

## Deferred Backlog (TODO for Subsequent Rounds)
- **P0-3 (Hardware Noise Robustness)**: Quasi-static Rabi/detuning jitter ($\pm 1\%\text{–}3\%$), thermal position fluctuation ($\sigma_r \approx 0.05\text{–}0.10\,\mu\text{m}$), and $^{87}\text{Rb}$ 300 K decoherence verifying `2 μs` advantage over `4 μs`.
- **P0-4 (Blockade Subspace Leakage Check)**: Full $2^N$ vs blockade subspace comparison on a 10–14 atom sub-gadget, or tighter lattice check at $a = 4.8\,\mu\text{m}$ where $V(\sqrt{2}a) > 2.5\,\Omega_{\max}$.
- **P1-5 (Cross-Scale Scalability Transfer)**: Zero-shot transfer of 2-channel grouped ancilla pulses trained on 31 atoms to larger or different-topology King's-grid gadgets.
