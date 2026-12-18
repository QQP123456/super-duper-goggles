# `gadget-reduction/mps_gpu/` — `v2_exact`-Native Multi-Backend GPU MPS Engine

Migrated and upgraded from `ARIS-lab/mwis-reduction/MPS-UDG-Framework` for large-scale ($N \ge 32\text{–}60+$ atoms) non-UDG Rydberg ancilla pulse shaping under the strict-diagonal-blockade `v2_exact` physical regime.

## What Was Fixed vs Legacy `MPS-UDG-Framework`

1. **`weights_in_evolution = true` + Multi-Channel Local Detuning**:
   Legacy MPS only applied global 3-channel `(Ω_re, Ω_im, Δ)` pulses (`weights_in_evolution=false`). Here each atom evolves under
   $$\Delta_i(t) = w_i \Delta_{\text{base}}(t) + \Delta_i^{\text{tail}} + u_{g(i)}(t)$$
   with exact $^{87}\text{Rb}\ 80S_{1/2}$ constants ($a=5.60\,\mu\text{m}$, $C_6/2\pi=4161.714\ \text{GHz}\cdot\mu\text{m}^6$, $c_{\text{tail}}=1/2$ Ising spin-centering) and arbitrary channel mappings (`gadget_role`, `parity_role`, `per_ancilla`, etc.) while keeping logical centers locked (`g(i)=0`). Single-site unitaries $U_i$ have bond dimension 1 and add **zero** entanglement.
2. **Localized `r_cut` Phase-Star MPOs + RCM Ordering + Fused Strang Splitting**:
   Adjacent half-steps `P(dt/2) · P(dt/2)` are fused into `P(dt)` (2× fewer sweeps), and each Phase-Star MPO only spans `[center, far(center)]` within $r_{ij} \le r_{\text{cut}}$ after RCM bandwidth minimization instead of the full array $1\dots N$.
3. **Exact Multi-Channel Analytic MPS-GRAPE Adjoint + `L-BFGS-B`**:
   Computes per-site $2\times 2$ transition matrices $M_i = \langle \chi | \text{open}_i | \psi \rangle$ in a single $\mathcal{O}(N\chi^3)$ environment sweep and contracts with exact $4\times 4$ block-exponential Fréchet derivatives $\partial U_i / \partial \Delta_i$.
4. **Three Backends Under One Unified API (`MPS_BACKEND=auto|hip|cuda|cpu`)**:
   - **`:hip`** (Local Windows AMD RX 9070 XT): Native ROCm 6.4 HIP + `rocBLAS` + `rocSOLVER` GPU-resident MPS DLL (`libmps_hip.dll`, built by `build_mps_hip.ps1`). Zero host-device MPS tensor transfers during evolution.
   - **`:cuda`** (Google Colab NVIDIA T4 / L4 / A100): Native `CUDA.jl` + `ITensorMPS` (`NDTensors.cu`), launched via `colab_mps_runner.py`.
   - **`:cpu`**: Multi-threaded Julia `ITensorMPS` reference backend.

## Verified Accuracy & Benchmark Summary (2026-12-18)

| Check | Result |
| :--- | :--- |
| **Test 1: Exact $2^{10}$ Statevector Parity** (10-atom King's-grid, 4 local channels, `cutoff=0`) | CPU vs Exact: `overlap = 1.000000000000`, `|dE| = 4.26e-13 MHz`; RX 9070 XT HIP vs Exact: **`overlap = 1.000000000000`**, `|dE| = 1.94e-11 MHz`, `max|dn| = 7.26e-14` |
| **Test 2: Multi-Channel Analytic MPS-GRAPE Gradient vs Central FD** | CPU `max_rel_err = 1.03e-6`; RX 9070 XT HIP `max_rel_err = 1.45e-6` |
| **Test 3: Alias-Free L-BFGS-B Opt + Fine-Grid Verify** (`dt=0.005 us`, `v_cap=50 MHz`) | Energy `-14.07 -> -33.04 MHz` (5 iters, `3.8s/eval`); `2x dt & 2x chi` verify: **`consistent = true`**, `overlap = 0.999732`, `max|dn| = 1.93e-3` |
| **Test 4: 50-Atom King's-Grid Benchmark** (`5x10`, 9 channels, `r_cut=3.5a`, `chi=64`, 8 steps) | RCM compressed 49 Phase-Star spans from `49` to avg `14.1` (max `20`); CPU vs RX 9070 XT HIP **`overlap = 1.00000000`**, identical `max_disc = 2.04e-4`; timing: CPU `42.89s` vs single-trajectory HIP `98.33s` |

> **Backend Routing & Nyquist Notes**:
> - Under `MPS_BACKEND=auto`, small/medium bond dimensions ($\chi \le 128$) automatically route to multi-threaded CPU LAPACK (`zgesdd` avoids per-bond small-SVD GPU launch latency), while large $\chi > 128$ (or explicit `MPS_BACKEND=hip` / `cuda`) runs on GPU.
> - Because $V_{\text{NN}}(5.60\,\mu\text{m})/2\pi = 134.9\,\text{MHz}$, `build_mps_model_v2` automatically warns if $\max(V)\cdot dt > \pi$ (Strang Nyquist aliasing). Use `dt_target <= 0.002` for exact unclipped $V_{\text{NN}}$, or pass `v_cap_MHz = 50.0` with `dt_target = 0.005` for fast prototyping (leaves $V_{\text{diag}}=16.87\,\text{MHz}$ and all tails exact).

## Quick Start

```powershell
# 1. (Optional) Rebuild native Windows RX 9070 XT HIP DLL
powershell -ExecutionPolicy Bypass -File gadget-reduction\mps_gpu\build_mps_hip.ps1

# 2. Run full verification (Exact 2^10 parity, FD gradient check, mini L-BFGS-B opt, 50-atom benchmark)
julia --threads=6 gadget-reduction\mps_gpu\verify_mps_gpu.jl

# 3. Force a specific backend (cpu / hip / cuda)
$env:MPS_BACKEND="hip"; julia --threads=6 gadget-reduction\mps_gpu\verify_mps_gpu.jl
```

On Google Colab (NVIDIA T4/L4/A100):
```bash
python gadget-reduction/mps_gpu/colab_mps_runner.py --mode verify
python gadget-reduction/mps_gpu/colab_mps_runner.py --mode bench50 --maxdim 128
```
