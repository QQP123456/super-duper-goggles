# MatrixAlgebraKit pullback subset

Upstream: https://github.com/QuantumKitHub/MatrixAlgebraKit.jl

The unmodified `src/pullbacks/svd.jl` and `src/common/pullbacks.jl` were retrieved
on 2026-11-10. They are used under the accompanying MIT license. This directory
is a source subset, not an installation or a fork of the complete Julia package.

`mps_svd_ad.jl` supplies the small matrix helper interface and calls the complete
compact-spectrum `svd_pullback!` with the retained index range. It does not use
the separate iterative `svd_trunc_pullback!` code path.

The reference download and SHA256 manifest are under
`refs/truncation-review-20261110/`. The helper file and final source hashes are
recorded with the implementation report. There is no network access at runtime.

The 2026-11-11 optimization additionally vendors upstream `src/pullbacks/qr.jl`
under the same license. The positive-diagonal QR rule is used only for full-rank
exact gauge movement; actual compression remains SVD. `upstream-defaults.jl` is
a reference snapshot and is not included at runtime. Newly created tensor
arrays are read-only while the reverse tape is alive; aliasing does not permit
reusing their storage as scratch space.
