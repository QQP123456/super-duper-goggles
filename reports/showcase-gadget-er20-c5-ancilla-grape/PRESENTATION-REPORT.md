# Second-Topology Showcase: $G_{18} \to C_5$ (Best: `per_ancilla_T4`)

All baselines & GRAPE runs evaluated on unified Strang-Chebyshev fine grid ($\Delta t = 0.0125\,\mu$s or $0.00833\,\mu$s; 4,096 shots).

| Run | Policy | $M$ | $T_{\max}$ ($\mu$s) | Base $P_{\text{emb,opt}}$ | Fine $P_{\text{emb,opt}}$ | $\langle W_{\text{emb}}\rangle$ / 347 | 4,096-Shot $W^*=35$ | Legal | Illegal |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_T2` | `center_locked` | 0 | 2.0 | 5.23% | 5.23% | 324.57 | 9.57% | 75.66% | 24.34% |
| `grouped_T2` | `center_locked` | 2 | 2.0 | 5.23% | 13.38% | 337.86 | 15.16% | 82.25% | 17.75% |
| `per_ancilla_T2` | `center_locked` | 25 | 2.0 | 5.23% | 94.29% | 344.87 | 94.60% | 97.46% | 2.54% |
| `baseline_T4` | `center_locked` | 0 | 4.0 | 10.12% | 10.12% | 335.98 | 13.94% | 76.88% | 23.12% |
| `grouped_T4` | `center_locked` | 2 | 4.0 | 10.12% | 16.82% | 340.62 | 17.55% | 89.67% | 10.33% |
| `per_ancilla_T4` | `center_locked` | 25 | 4.0 | 10.12% | 97.97% | 346.37 | 97.88% | 98.66% | 1.34% |

Notes:
- `4,096-Shot W*` is obtained from center-atom readout and two-stage exact lift-back without classical repair; this does not require all ancillas to sit in the embedded ground state and can therefore slightly exceed `Fine P_emb,opt`.
- All GRAPE runs exited cleanly at fixed L-BFGS-B iteration caps (`STOP: TOTAL NO. of ITERATIONS REACHED LIMIT`, recorded under `stopping_status` and `fg_evals` in `planA_v3_c5_summary.json`).

## SHA-256 Verification

| File | SHA-256 |
|---|---|
| `N30_RYDBERG_DENSITY.png` | `f7dddfaeb880208702e544ffd1f3bdd1fba1a6b9000b47ef0417369925f42a29` |
| `fig_k23_ablation_bars.png` | `2853592d53e7b3e76a4e2c6168dbbcf5c4418355616a182e687c6d5992c4dc59` |
| `fig_k23_ablation_convergence.png` | `95fa737a6be163040941a2e405b75caad2280936830e7c29593da4a96e7b4397` |
| `fig_k23_transfer_T2.png` | `fd3e6dc8119ef540cf96cf583691fca7671d20aa616489cece61051e2ce0718b` |
| `fig_k23_transfer_T4.png` | `11c0fdee71a37e847b7e2c4ae43ed5f34f5e2e845774756eb84008825eb2f615` |
| `fig_c5_success_rates.png` | `0c3cad58999434daff52c5feaa406b8a204f5bb25c1d9bf5851675bcdf3f5461` |
| `fig_c5_convergence.png` | `9043cb5ec5f374c13af5d6d793bca2880c0d97432ae0819afd7278006a0f55ca` |
| `fig_c5_double_lift_rates.png` | `4eb2666966c2ec2db82ac115c408301fca91452cfcf6d8d0e4c32f9eb5d66ddc` |
| `fig_c5_perf_and_lift.png` | `3f18292ede184062a9a3f5434473f06b485d3710c0f8118b53fe33004b59e485` |
| `fig_c5_vs_k23_waveforms.png` | `372e9c65c88e87594b034c2af60affc170792915e825542a5210ba6d80911835` |
| `fig_c5_detuning_envelope.png` | `404af60b569b077eafe30cb3e3191bfa628ea0d6f9947942626ff59090beb535` |
| `fig_c5_top6_shots.png` | `17ab94f3f62e69a5878d56439b3178a11e3d54218f9893b1413ca5090a569278` |
| `fig_c5_lift_stage1.png` | `f7926b3d31f36637293c34badc4cf8ff0013e6d6850501f9ea297cdb0a7d9d41` |
| `fig_c5_lift_stage2.png` | `b841fbe8f99371fbb73e6d38fae53df4102dff37b667d8543ab8dd18bb0db3d6` |
| `fig_c5_rydberg_density.png` | `f7dddfaeb880208702e544ffd1f3bdd1fba1a6b9000b47ef0417369925f42a29` |
