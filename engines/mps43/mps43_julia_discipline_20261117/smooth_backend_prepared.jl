"""Isolated experimental V4: natural smooth-rank diagnostics; no production defaults changed.

Physical controls only; caller applies R/shape and adjoints. Fixed-rank overrides
and custom split VJPs are unsupported and rejected before evaluation.
"""
module SmoothMPSBackendPrepared
using SHA
module GridBackend
include(joinpath(@__DIR__,"../../MPS-UDG-Framework/mps_grape_core.jl"))
end
include("smooth_spectral_parts.jl")
const ROOT=normpath(joinpath(@__DIR__,"../.."))
const METHOD_LABEL="experimental same-objective smooth cap-dominance fast path / fused Strang"
function replace_once(text,needle,replacement)
    length(findall(needle,text))==1 || error("experimental backend source seam changed: "*needle)
    replace(text,needle=>replacement;count=1)
end
core_path=joinpath(ROOT,"MPS-UDG-Framework/mps_svd_ad.jl")
core=replace_once(read(core_path,String),"module MPSSVDAD","module SmoothADPrepared")
vendor=replace(joinpath(ROOT,"MPS-UDG-Framework/vendor/"),'\\'=>'/')
core=replace(core,"include(\"vendor/"=>"include(\""*vendor*"/")
marker="    s=F.S;p=length(s)"
core=replace_once(core,marker,"""
    if maxdim!=typemax(Int)
        return getfield(parentmodule(@__MODULE__),:SmoothSpectralParts).split_smooth!(t,a,matrix,F,li,ri,side,maxdim,cutoff)
    end
"""*marker)
# Diagnostic-only addition: expose the actual number of rank comparisons in each
# replay frame so a zero mismatch count cannot conceal an empty comparison set.
core=replace_once(core,"push!(replay_diagnostics,(first_step=first(ranges[b]),tensor_error,rank_mismatches,",
    "push!(replay_diagnostics,(first_step=first(ranges[b]),tensor_error,rank_mismatches,rank_checks=length(frame.replay_trace),")
core=replace(core,"\r\n"=>"\n") # in-memory normalization for multiline seams only
cachefile=replace(joinpath(@__DIR__,"typed_factor_cache.jl"),'\\'=>'/')
core=replace_once(core,"module SmoothADPrepared","module SmoothADPrepared\ninclude("*repr(cachefile)*")")
core=replace_once(core,"    F=try\n        svd(matrix;full=false)","    F=FactorCache.factor(matrix) do\n      try\n        svd(matrix;full=false)")
core=replace_once(core,"        result\n    end\n    if maxdim", "        result\n      end\n    end\n    if maxdim")
core=replace_once(core,"        center=phases_eager!(f,ids,center_in,(star,),maxdim,cap,cutoff)","        factors=FactorCache.items(getfield(parentmodule(@__MODULE__),:SmoothSpectralParts).Parts)\n        center=FactorCache.with_cache(:write,factors) do\n            phases_eager!(f,ids,center_in,(star,),maxdim,cap,cutoff)\n        end")
core=replace_once(core,"center_in=center_in,context_in=context_in,star=star","center_in=center_in,context_in=context_in,star=star,factors=factors")
core=replace_once(core,"                phases_eager!(replay,outputs,center_in,(star,),maxdim,cap,cutoff)","                FactorCache.with_cache(:read,factors) do\n                    phases_eager!(replay,outputs,center_in,(star,),maxdim,cap,cutoff)\n                end")
core=replace_once(core,"                reverse!(replay)","                reverse!(replay)\n                empty!(factors)")
linkfile=replace(joinpath(ROOT,"exp/mps43_speed_20261116/link_remap.jl"),'\\'=>'/')
core=replace_once(core,"module SmoothADPrepared","module SmoothADPrepared\ninclude("*repr(linkfile)*")")
core=replace_once(core,"                for j in eachindex(outputs)\n                    bar=t.bars[output_ids[j]]","                linkmap=Dict(zip(oldlinks,newlinks))\n                for j in eachindex(outputs)\n                    bar=t.bars[output_ids[j]]")
core=replace_once(core,"replaceinds(bar,oldlinks=>newlinks)","LinkRemap.apply(bar,linkmap)")
core=replace_once(core,"        if replay_diagnostics!==nothing\n            tensor_error=", "        linkmap=Dict(zip(oldlinks,newlinks))\n        backmap=Dict(zip(newlinks,oldlinks))\n        if replay_diagnostics!==nothing\n            tensor_error=")
core=replace_once(core,"replaceinds(t.values[ids[j]],newlinks=>oldlinks)","LinkRemap.apply(t.values[ids[j]],backmap)")
core=replace_once(core,"replaceinds(bars[j],oldlinks=>newlinks)","LinkRemap.apply(bars[j],linkmap)")
const GENERATED_CORE_SHA=bytes2hex(sha256(core))
include_string(@__MODULE__,core,core_path)
fused_path=joinpath(ROOT,"exp/mps_fused_backend.jl")
fused=replace_once(read(fused_path,String),"module FusedMPS","module SmoothFusedPrepared")
fused=replace_once(fused,"const AD=Backend.MPSSVDAD","const AD=getfield(parentmodule(@__MODULE__),:SmoothADPrepared)")
const GENERATED_FUSED_SHA=bytes2hex(sha256(fused))
include_string(@__MODULE__,fused,fused_path)
function build_model(positions,weights,edges,lambda;dt,c6,maxdim,cap,cutoff,kwargs...)
    physical=GridBackend.mps_grape_model(positions,weights,edges,lambda;dt,maxdim,
        adaptive_maxdim=cap,cutoff,c6,kwargs...)
    SmoothFusedPrepared.Model(physical,positions,c6)
end
function evaluate(model,physical_fine;block,replay_workers=1,canonical_qr=true,star_checkpoint=true,
        fixed_ranks=nothing,split_pullback=nothing,kwargs...)
    fixed_ranks===nothing || throw(ArgumentError("SmoothMPSBackendPrepared does not support fixed_ranks; use natural-rank compression_trace"))
    split_pullback===nothing || throw(ArgumentError("SmoothMPSBackendPrepared does not support custom split_pullback; use the built-in smooth VJP"))
    SmoothADPrepared.evaluate(model,physical_fine;block,replay_workers,canonical_qr,star_checkpoint,kwargs...)
end
function source_identity()
    paths=[core_path,fused_path,joinpath(@__DIR__,"smooth_spectral_parts.jl"),
        joinpath(ROOT,"exp/projector_chart_compression_20261115.jl"),@__FILE__,
        joinpath(ROOT,"MPS-UDG-Framework/mps_grape_core.jl"),joinpath(ROOT,"MPS-UDG-Framework/mps_phase_mpo.jl")]
    push!(paths,joinpath(@__DIR__,"typed_factor_cache.jl"),joinpath(@__DIR__,"spectrum_workspace.jl"))
    push!(paths,joinpath(ROOT,"exp/mps43_speed_20261116/link_remap.jl"))
    append!(paths,readdir(joinpath(ROOT,"MPS-UDG-Framework/vendor/MatrixAlgebraKit");join=true))
    (;method=METHOD_LABEL,generated_core_sha=GENERATED_CORE_SHA,generated_fused_sha=GENERATED_FUSED_SHA,
        source_sha=Dict(relpath(p,ROOT)=>bytes2hex(sha256(read(p))) for p in paths))
end
end
