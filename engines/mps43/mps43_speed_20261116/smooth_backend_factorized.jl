"""Isolated experimental V4: natural smooth-rank diagnostics; no production defaults changed.

Physical controls only; caller applies R/shape and adjoints. Fixed-rank overrides
and custom split VJPs are unsupported and rejected before evaluation.
"""
module SmoothMPSBackendFactorized
using SHA
module GridBackend
include(joinpath(@__DIR__,"../../MPS-UDG-Framework/mps_grape_core.jl"))
end
include("smooth_spectral_factorized.jl")
const ROOT=normpath(joinpath(@__DIR__,"../.."))
const METHOD_LABEL="experimental same-objective smooth cap-dominance fast path / fused Strang"
function replace_once(text,needle,replacement)
    length(findall(needle,text))==1 || error("experimental backend source seam changed: "*needle)
    replace(text,needle=>replacement;count=1)
end
core_path=joinpath(ROOT,"MPS-UDG-Framework/mps_svd_ad.jl")
core=replace_once(read(core_path,String),"module MPSSVDAD","module SmoothADFactorized")
vendor=replace(joinpath(ROOT,"MPS-UDG-Framework/vendor/"),'\\'=>'/')
core=replace(core,"include(\"vendor/"=>"include(\""*vendor*"/")
marker="    s=F.S;p=length(s)"
core=replace_once(core,marker,"""
    if maxdim!=typemax(Int)
        return getfield(parentmodule(@__MODULE__),:SmoothSpectralFactorized).split_smooth!(t,a,matrix,F,li,ri,side,maxdim,cutoff)
    end
"""*marker)
# Diagnostic-only addition: expose the actual number of rank comparisons in each
# replay frame so a zero mismatch count cannot conceal an empty comparison set.
core=replace_once(core,"push!(replay_diagnostics,(first_step=first(ranges[b]),tensor_error,rank_mismatches,",
    "push!(replay_diagnostics,(first_step=first(ranges[b]),tensor_error,rank_mismatches,rank_checks=length(frame.replay_trace),")
const GENERATED_CORE_SHA=bytes2hex(sha256(core))
include_string(@__MODULE__,core,core_path)
fused_path=joinpath(ROOT,"exp/mps_fused_backend.jl")
fused=replace_once(read(fused_path,String),"module FusedMPS","module SmoothFusedFactorized")
fused=replace_once(fused,"const AD=Backend.MPSSVDAD","const AD=getfield(parentmodule(@__MODULE__),:SmoothADFactorized)")
const GENERATED_FUSED_SHA=bytes2hex(sha256(fused))
include_string(@__MODULE__,fused,fused_path)
function build_model(positions,weights,edges,lambda;dt,c6,maxdim,cap,cutoff,kwargs...)
    physical=GridBackend.mps_grape_model(positions,weights,edges,lambda;dt,maxdim,
        adaptive_maxdim=cap,cutoff,c6,kwargs...)
    SmoothFusedFactorized.Model(physical,positions,c6)
end
function evaluate(model,physical_fine;block,replay_workers=1,canonical_qr=true,star_checkpoint=true,
        fixed_ranks=nothing,split_pullback=nothing,kwargs...)
    fixed_ranks===nothing || throw(ArgumentError("SmoothMPSBackendFactorized does not support fixed_ranks; use natural-rank compression_trace"))
    split_pullback===nothing || throw(ArgumentError("SmoothMPSBackendFactorized does not support custom split_pullback; use the built-in smooth VJP"))
    SmoothADFactorized.evaluate(model,physical_fine;block,replay_workers,canonical_qr,star_checkpoint,kwargs...)
end
function source_identity()
    paths=[core_path,fused_path,joinpath(@__DIR__,"smooth_spectral_factorized.jl"),
        joinpath(ROOT,"exp/projector_chart_compression_20261115.jl"),@__FILE__,
        joinpath(ROOT,"MPS-UDG-Framework/mps_grape_core.jl"),joinpath(ROOT,"MPS-UDG-Framework/mps_phase_mpo.jl")]
    push!(paths,joinpath(@__DIR__,"factorized_projector.jl"))
    append!(paths,readdir(joinpath(ROOT,"MPS-UDG-Framework/vendor/MatrixAlgebraKit");join=true))
    (;method=METHOD_LABEL,generated_core_sha=GENERATED_CORE_SHA,generated_fused_sha=GENERATED_FUSED_SHA,
        source_sha=Dict(relpath(p,ROOT)=>bytes2hex(sha256(read(p))) for p in paths))
end
end
