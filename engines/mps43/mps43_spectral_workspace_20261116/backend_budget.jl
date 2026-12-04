"""Same active Merged backend with a task-owned spectral VJP workspace."""
module SpectralBackend
using SHA
include("../mps43_speed_20261116/smooth_backend_merged.jl")
const BASE=SmoothMPSBackendMerged
const SS=BASE.CompactBackend.BASE.SmoothSpectralParts
workspace_path=replace(joinpath(@__DIR__,"spectral_workspace_budget.jl"),'\\'=>'/')
const generated_spectral_patch="include("*repr(workspace_path)*")\n"*"""
function spectral_pullback(F,Z,g,gs,gt,dt,tau)
    SpectralWorkspace.pullback(F,Z,g,gs,gt,dt,tau)
end
"""
const GENERATED_SPECTRAL_SHA=bytes2hex(sha256(generated_spectral_patch))
Base.include_string(SS,generated_spectral_patch,@__FILE__)
const SmoothADPrepared=BASE.SmoothADPrepared
const core=BASE.core
const fused=BASE.fused
const generated_patch=BASE.generated_patch
const build_model=BASE.build_model
const evaluate=BASE.evaluate
const stats=BASE.stats
const workspace_stats=SS.SpectralWorkspace.stats
function source_identity()
    identity=BASE.source_identity();sources=copy(identity.source_sha)
    for path in (@__FILE__,joinpath(@__DIR__,"spectral_workspace.jl"),joinpath(@__DIR__,"spectral_workspace_budget.jl"))
        sources[relpath(path,BASE.BASE.ROOT)]=bytes2hex(sha256(read(path)))
    end
    (;method=identity.method*" / task-owned spectral scratch",
      generated_core_sha=identity.generated_core_sha,generated_fused_sha=identity.generated_fused_sha,
      generated_patch_sha=identity.generated_patch_sha,generated_spectral_sha=GENERATED_SPECTRAL_SHA,
      source_sha=sources)
end
end
