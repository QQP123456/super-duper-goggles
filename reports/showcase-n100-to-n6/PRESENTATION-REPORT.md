# End-to-End Pipeline Showcase: `n100_d08_009` (100v UDG $\to$ 6v Kernel $\to$ 100v Exact MWIS)

Generated following [RESULT_PRESENTATION_STANDARD.md](../../docs/notes/RESULT_PRESENTATION_STANDARD.md) (the accepted N12 white 3×2 + Blue/Orange/Purple 3-panel lift + green→yellow→orange Rydberg density standard).

## Pipeline Summary

| Stage | Details | Verified Result |
|---|---|---|
| **Input UDG** | `n100_d08_009` (100 vertices, 359 edges, $R_b = 160{,}380$, integer weights $1\text{–}10$) | `4950/4950` pairs verified (`0` bad edges/non-edges) |
| **UDG-Preserving Reduction** | `full-pipeline/src/classical/reduce_and_lift.exe --preserve_udg` | **100 $\to$ 6 vertices** (**94.0% reduction**), `359 -> 6` edges, `offset = 164`, 4/6 retained vertices have modified kernel weights |
| **Physical Geometry** | Mean edge normalized to $6.000\,\mu\text{m}$ | $\min d = 4.422\,\mu\text{m}$, $R_b = 7.41\,\mu\text{m}$, $V_{\max} = 725\,\text{rad}/\mu\text{s}$ |
| **MPS–GRAPE Optimization** | `full-pipeline/src/quantum/optimize.jl`, full-capacity QR ($\chi = 8$, cutoff $0.0$), 3 global channels ($\Omega_{\text{re}}, \Omega_{\text{im}}, \Delta$), $T = 3\,\mu\text{s}$, $\Delta t_{\text{opt}} = 0.001\,\mu\text{s}$ | 20 accepted iters / 24 FG; cost `-13.9071 -> -23.9799` (classical exact optimum `-24.0`), `capped_stars = 0` |
| **Fine-Grid Verification** | `readout.jl` / `verify_pulse.jl` at $\Delta t_{\text{fine}} = 0.0005\,\mu\text{s}$ + exact $2^6$ full-state contraction | **Grid check: PASS**; cost `-23.9798`, overlap fidelity `0.99999986`, $\max|\Delta p| = 5.71 \times 10^{-5}$, exact **$P_{\text{opt}} = 99.8440\%$** (`000111`: `51.89%`, `111000`: `47.95%`), feasible mass **`99.91%`** |
| **Real Classical Lift & Reference** | Rank-#1 raw independent kernel outcome `000111` ($W_k = 24$) lifted via verified recovery stack; cross-checked against independent HiGHS MILP (`mip_rel_gap = 0`) | **$W_{\text{orig}} = 188 = 24 + 164$** (`26` vertices = `3` blue retained + `23` orange restored; `offset 164 = 162 added + 2 retained-weight correction`), exact match to HiGHS proven global optimum `188` |

## Deliverables & Hash Verification

All three top-level figures are identical (bit-for-bit SHA-256 verified) in both:
- Repo presentation folder: `reports/showcase-n100-to-n6/`
- Full raw run archive: `D:\Desktop\DATA\GRAPE\full-pipeline-runs\showcase_n100_to_n6\`

| File | SHA-256 |
|---|---|
| `MPS_RESULT.png` | `df3b1941e8602f4f5a76345ce4242c6e4321bee3a071ccdc64e4b588867249bd` |
| `MPS_KERNEL_LIFT.png` | `1b2e94177045e00d8fc828ea0de68eebdca198587f63beb2137d8a744a6afe0a` |
| `N06_RYDBERG_DENSITY.png` | `34af38a331fb8fbf3e35e01e027c3a8d7060ef15d09fe9c335a377860b88ec4b` |

## Reproduction Scripts

- Exact full-state MPS extractor: `experiments/present_standard/extract_mps_exact_state.jl`
- 12-point standard renderer: `experiments/present_standard/render_12pt_standard.py`
