# Future Experiments & Notes (`udg_reduction_pipeline`)

## Completed: Plan B (Macro-Scale Noise & Hardware Survival Comparison)
Implemented and verified in [planB_noise_robustness.py](planB_noise_robustness.py), [planB_decode_batch.jl](planB_decode_batch.jl), [planB_summary.json](planB_summary.json), and [figures/fig6_planB_noise_and_defects.png](figures/fig6_planB_noise_and_defects.png):
- **Fast 15/15 exact double-lift verification** via kernel HiGHS MILP (`0.015s–0.091s`, resolving the 60s MILP timeout on `er_n55_p14_w`).
- **Analytical hardware survival** $(1 - \epsilon)^{N_{\text{emb}}}$ and $^{87}\text{Rb}\ 70S_{1/2}$ 300 K blackbody coherence gain ($10^8\times\text{–}10^{16}\times$ on non-empty kernels, $S=1.0$ on BA empty kernels).
- **Pure-local (no `struction`, no `tiny_solver`) vs `struction` ablation**: removing `struction` cuts `core30_periph36_w` King's-grid atoms from `2,135` (`2,960` direct) to `1,595` (`-46.1%`) and preserves $2\times$ finer logical detuning resolution $1/(2W_{\max})$ on `er_n35_p22_w` and `er_n45_p18_w`.
- **Monte Carlo defect-injection decoding** via real `UnitDiskMapping.map_config_back` + exact lift (`+12.5 pp` to `+22.0 pp` higher original-graph legality under 1%–2% bit-flip noise; `81.0%` vs `50.0%` exact optimum under 2% atom loss).

## Potential Next Extensions
1. **Shared ancilla-detuning GRAPE optimization on the 31-atom $K_{2,3}$ King's-grid gadget** (comparing fixed adiabatic sweep vs GRAPE-optimized ancilla/logical pulse on `er20_cyclic_nonudg` and `planA_nonudg_16v`).
2. **Medium-size UDG kernel convergence checks** (`n100_d16_006` 20v or `n050_d32_006` 23v) with dual time-step and bond-dimension refinement before training.
