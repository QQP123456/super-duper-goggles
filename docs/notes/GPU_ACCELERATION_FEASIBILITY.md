# GPU feasibility, 2026-11-13 (read-only investigation)

Detected through Windows Win32_VideoController: AMD Radeon RX9070XT, driver32.0.32015.7029; virtual display adapter also present. No NVIDIA CUDA path assumed. WMI AdapterRAM is not used as a reliable VRAM-size measurement. No GPU kernel/package/driver installation or benchmark performed; coarse-limit study remains unchanged.

Current MPS code is CPU-based. Finite-chi AD contains explicit Matrix/zeros(ComplexF64)/CPU LAPACK QRIteration allocations, so importing a GPU package alone is insufficient. Full-capacity N12 ITensor backend is a simpler initial port; finite-chi vendor VJP and checkpoint lifecycle also need device-compatible allocation/operations.

Primary documentation checked today:
- https://amdgpu.juliagpu.org/stable/libraries/linalg : ROCArray matrix operations and QR/SVD with Float64/ComplexF64 via rocBLAS/rocSOLVER, Jacobi/QR SVD algorithms.
- https://amdgpu.juliagpu.org/stable/index : Julia1.10+,64bitLinux/Windows, ROCm/HIP software requirements.
- https://docs.itensor.org/ITensors/stable/RunningOnGPUs.html : ITensor GPU extensions including AMD; dense support; small-precision performance and backend decomposition caveats. Its AMD decomposition table is more conservative than current AMDGPU docs: actual installed ITensor/AMDGPU integration must be tested, not assumed to be native GPU or to fall back.
- https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityrad/wsl/wsl_compatibility.html : RX9070XT appears in ROCm7.2.1 WSL matrix with specified OS/driver. This is a supported configuration reference, not confirmation current local environment matches it; the page redirects newer7.13+ documentation elsewhere.

Practical port: resident MPS/MPO and temporary tensors, device-generic allocation/VJP, bounded checkpoint transfers, synchronized end-to-end timing. Many chi32/64 factorizations are small; kernel launch/transfer overhead can dominate. Batching independent checkpoint replays or candidate forwards is possible; consecutive physical time steps retain their state dependency. GPU cannot fix timestep error, truncated-gradient mismatch or linear-search decision dependencies.

Next useful experiment is one same-pulse CPU/GPU MPS forward/FG comparison with the same precision and all transfers/setup reported. No speedup factor is supported yet, and current coarse optimization is not migrated mid-run.
