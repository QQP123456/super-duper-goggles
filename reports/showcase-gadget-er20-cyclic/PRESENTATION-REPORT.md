# Deep Cyclic Non-UDG Gadget Pipeline Showcase: `er20_cyclic_nonudg` (2-Connected 20v $\to$ 5v $K_{2,3}$ via 2× `fold2` $\to$ 31-Atom King's-Grid $\to$ Exact 87Rb Quantum Evolution)

Generated strictly following [RESULT_PRESENTATION_STANDARD.md](../../docs/notes/RESULT_PRESENTATION_STANDARD.md) (white 3×2 main result + Blue/Teal/Orange/Purple 4-panel double-lift + green→yellow→orange 0–1 Rydberg density).

## Why This Case Is Referee-Proof

Unlike toy examples with peripheral hanging leaves, **`er20_cyclic_nonudg`** is a **natural random Erdős–Rényi $G(20, p)$ graph** (`random.Random(20261205)`, trial `40331`) that is **strictly 2-connected and leaf-free (`min_deg = 2`, `max_deg = 8`, 33 edges)** with a verified induced **$K_{2,3}$ non-UDG witness (`{8, 16} × {2, 6, 12}`)**. Under pure local weighted reduction (zero `tiny_solver`, zero `struction`), interior cyclic rules contract edges and rewrite weights deep inside the graph:

1. `2× nbr_dom`: `v0` dominates `{v10, v15}`, `v7` dominates `{v12, v16}`, removing hubs inside cycles;
2. `1× pendant_dom` (`v14` dominates `v19`) + `3× pendant_fold` (`v1→v6`, `v13→v9`, `v9→v11`) propagate weights through newly exposed chains;
3. `2× fold2` contract degree-2 paths into **two brand-new merged super-vertices**:
   - `z20 = fold2(v5; v4, v11)` with merged weight `w(4)+w'(11)-w(5) = 5+5-7 = 3`,
   - `z21 = fold2(v17; v6, v18)` with merged weight `w'(6)+w(18)-w(17) = 4+7-7 = 4`.

All **11** independent sets on the resulting 5-vertex $K_{2,3}$ kernel (`[v3(w5), v8(w3), v2(w4), z20(w3), z21(w4)]`) are independently verified to lift back to exact independent sets on the 20-vertex non-UDG with weight $W_k + 34$.

## Pipeline Summary

| Stage | Details | Verified Result |
|---|---|---|
| **Original Non-UDG** | `er20_cyclic_nonudg` (20v, 33e, 2-connected, `min_deg=2`, induced $K_{2,3}$ verified) | Exact MWIS $W = 45$ ($2^{20}$ enum; 2 optima via $v_{14} \leftrightarrow v_{19}$ tie) |
| **Deep Pure Local Reduction** | `planA_local_reducer.py` (NO `tiny_solver`, NO `struction`) | **20 $\to$ 5 vertices** (**75.0% reduction**), `33 -> 6` edges ($K_{2,3}$ with `z20, z21`), `offset = 34`, unique kernel MWIS $W_k = 11$ (gap = 3) |
| **Weighted King's-Grid Gadget** | `UnitDiskMapping.jl` (`Weighted()`, `MinhThiTrick`) | Direct: **413 atoms / 663 edges** (`25×81`) $\to$ Reduced: **31 atoms / 43 edges** (`17×21`, **-92.49% atoms**) |
| **Exact Blockade-Subspace Rydberg Evolution** | $^{87}\text{Rb}\,70S_{1/2}$, $a = 5.20\,\mu\text{m}$, $R_b = 8.20\,\mu\text{m}$, all-pair $C_6/r^6$, $D = 1{,}096{,}580$, `Tsit5` $T=1\text{–}4\,\mu\text{s}$ | Physical GS = unique opt $W_{\text{emb}} = 251$ (**gap `0.580 MHz`**); $P_{\text{emb,opt}}$ rises `0.55% -> 11.88% -> 24.84% -> 47.50%` |
| **4,096 Raw Shots & Double-Lift (No Repair)** | `UnitDiskMapping.map_config_back` + exact local-reduction & `fold2` unfolding | `48.27%` (1,977) exact 31-atom GS; `91.87%` (3,763) decoded & lifted legal; **`52.59%` (2,154)** exact 20v MWIS **$W = 45 = 11 + 34$** (`+4.32%` ancilla bonus); `8.13%` (333) copy-line defects |

## Deliverables & Hash Verification

All three top-level figures are SHA-256 identical in `reports/showcase-gadget-er20-cyclic/` and `D:\Desktop\DATA\gadget-runs\planA_v2_cyclic\`:

| File | SHA-256 |
|---|---|
| `GADGET_RESULT.png` | `b054ef9e4113a74e0da98e2aee68b4ea704c9748b0881cf3c0c3a0c284cc0435` |
| `GADGET_KERNEL_LIFT.png` | `558b71751438843217b13d422ca7fc06b7aa7a1cedbfdb2d0ee54b575381130f` |
| `N31_RYDBERG_DENSITY.png` | `bef46c5fc00cfffed592796a38867c1203c3be3620a5ee64774bc2e330157b9f` |
