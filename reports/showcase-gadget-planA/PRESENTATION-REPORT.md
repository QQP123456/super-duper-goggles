# End-to-End Gadget Pipeline Showcase: `planA_nonudg_16v` (16v Non-UDG $\to$ 5v $K_{2,3}$ $\to$ 31-Atom King's-Grid $\to$ Double-Lift)

Generated following [RESULT_PRESENTATION_STANDARD.md](../../docs/notes/RESULT_PRESENTATION_STANDARD.md) (white 3×2 main result + Blue/Orange/Purple multi-panel double-lift + green→yellow→orange 0–1 Rydberg density).

## Pipeline Summary

| Stage | Details | Verified Result |
|---|---|---|
| **Original Non-UDG** | `planA_nonudg_16v` (16 vertices, 18 edges; verified induced $K_{2,3}$ & $K_{1,6}$ non-UDG witnesses) | Unique exact MWIS $W = 32$ ($2^{16}$ enumeration) |
| **Pure Local Reduction (No `tiny_solver`, No `struction`)** | `gadget-reduction/planA_local_reducer.py` (200/200 random weighted brute-force self-tests passed) | **16 $\to$ 5 vertices** (**68.75% reduction**), `18 -> 6` edges, irreducible weighted $K_{2,3}$ (`[4,4,3,3,3]`), `offset = 23` |
| **Weighted King's-Grid Gadget** | `UnitDiskMapping.jl` (`Weighted()`, `MinhThiTrick`) | **31 atoms / 43 edges** (`17×21` grid, **76.34% atom saving** vs `131` atoms direct embedding) |
| **Exact Blockade-Subspace Rydberg Evolution** | $^{87}\text{Rb}\,70S_{1/2}$, $a = 5.20\,\mu\text{m}$, $R_b = 8.20\,\mu\text{m}$, all-pair $C_6/r^6$, $D = 1{,}096{,}580$, `Tsit5` sweep $T = 1,2,3,4\,\mu\text{s}$ | Physical GS = exact unique optimum $W_{\text{emb}} = 201$ (gap `0.246 MHz`); $P_{\text{emb,opt}}$ rises `0.47% -> 9.02% -> 20.66% -> 39.07%` |
| **4,096 Raw Shots & Double-Lift (No Repair)** | `UnitDiskMapping.map_config_back` + exact local-reduction recovery stack | `40.11%` (1,643) exact 31-atom GS; `90.94%` (3,725) decoded & lifted legal; **`43.90%` (1,798)** exact 16v MWIS **$W = 32 = 9 + 23$** (`+3.79%` harmless ancilla-defect bonus); `9.06%` (371) gadget copy-line defects |

## Deliverables & Hash Verification

All three top-level figures are identical (SHA-256 verified) in both `reports/showcase-gadget-planA/` and `D:\Desktop\DATA\gadget-runs\planA_showcase\`:

| File | SHA-256 |
|---|---|
| `GADGET_RESULT.png` | `6620b9736160d4987ee2df2612b6dba9dd3b96864d4d3a9db49108da259edb85` |
| `GADGET_KERNEL_LIFT.png` | `5bc6f90a30497908a9aad050fd78e3d606500db32b9882a9726a2defb90e7e3c` |
| `N31_RYDBERG_DENSITY.png` | `e8d77a059a948f38c73dbba24a58bfde2366481208961cb704afd9ad3fb0c5bd` |

## Reproduction Script

- [render_planA_12pt_standard.py](../../experiments/present_standard/render_planA_12pt_standard.py)
