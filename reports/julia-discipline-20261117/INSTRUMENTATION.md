# Profiling / implementation changelog

| File | Type | Purpose |
|---|---|---|
| exp/mps43_julia_discipline_20261117/build_candidate.py | created | Reproducibly copy selected wrappers into isolated candidate, no original edits |
| typed_factor_cache.jl | created | Concrete finite-union cache entries, function barriers; retain exact verification snapshots |
| spectrum_workspace.jl | created | Task-owned bounded scratch, root-search values/residual only; owned final derivative arrays |
| smooth_backend_prepared.jl, smooth_spectral_parts.jl, compact_backend.jl, smooth_backend_merged.jl, backend.jl (candidate directory) | generated | Same source transformations, candidate cache/workspace hooks and explicit source identities |
| local_validation.jl | created | Seven real matrices, exact Parts/cache/ownership/task gates, nine alternating32-call pairs, inference output |
| test_backend.jl | created | N4 fullg/state/stats/replay comparison to frozen data; no new optimization |
| audit_reflection.jl | created | Actual fieldtypes/global binding inventory; no sampling inside the hot loop |
| benchmark_backend.jl | created | Baseline-selected vs candidate, real43savedχ32 state/twointervals, cold+three paired warmFG |
| run_case.py | generated | Owned budget,5s RSS, source/input/environment snapshots and hashes |

Observer limits: @timed allocation is cumulative managed allocation, not liveRAM; explicitGC before each wholeFG matches both methods and is outside timed body. Cold method compilation is kept asrep0; no warm pair is deleted. No loop-by-loop instrumentation is inserted into the numerical kernel. Inference/reflection checks do not prove whole-program type stability.

Raw data: DATA/GRAPE/performance-archive-20261117/julia-discipline-20261117/. profile_output/julia-discipline-20261117/ contains navigation only, following the user's data/code separation rule. New wrappers include original vendor/core sources read-only. No package or skill was installed.

Merged selected files: exp/mps43_speed_20261116/{factor_cache_parts_release.jl,smooth_spectral_parts.jl,smooth_backend_prepared.jl,run_prepared.py}; added spectrum_workspace.jl there. Only cache typing/bisection scratch/source pinning changed. verify_merge.jl imports both selected/candidate and checks generated/helper equality without any model/FG. Its first path-normalization assertion failure and second success are both preserved. Source snapshots plus MERGE.diff allow review; retained runtime workspaces are intentional implementation, not temporary instrumentation to remove automatically.
