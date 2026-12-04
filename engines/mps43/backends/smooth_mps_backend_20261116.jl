"""Isolated experimental smooth-MPS backend; never changes production defaults.

Use physical controls on the evolution grid. Apply R and R' / envelope chains
outside this module. Checkpoint block and rank/error policy are explicit inputs.
"""
module SmoothMPSBackend
using SHA
# The physical backend has no dependency on research-run adapters, GRAPE,
# geometry discovery or another project's absolute directory.
module GridBackend
include(joinpath(@__DIR__,"../MPS-UDG-Framework/mps_grape_core.jl"))
end
include("smooth_spectral_compression_v3_20261116.jl")
const ROOT=normpath(joinpath(@__DIR__,".."))
const METHOD_LABEL="experimental smooth spectral v3 / fused Strang / fixed-branch adjoint"

function replace_once(text,needle,replacement)
    length(findall(needle,text))==1 || error("experimental backend source seam changed: "*needle)
    replace(text,needle=>replacement;count=1)
end

# Reuse the tested tape/checkpoint implementation, with an explicit experimental
# compression seam. No source file on disk is overwritten.
core_path=joinpath(ROOT,"MPS-UDG-Framework/mps_svd_ad.jl")
core=replace_once(read(core_path,String),"module MPSSVDAD","module SmoothAD")
vendor=replace(joinpath(ROOT,"MPS-UDG-Framework/vendor/"),'\\'=>'/')
core=replace(core,"include(\"vendor/"=>"include(\""*vendor*"/")
marker="    s=F.S;p=length(s)"
core=replace_once(core,marker,"""
    if maxdim!=typemax(Int)
        return getfield(parentmodule(@__MODULE__),:SmoothSpectral).split_smooth!(t,a,matrix,F,li,ri,side,maxdim,cutoff)
    end
"""*marker)
const GENERATED_CORE_SHA=bytes2hex(sha256(core))
include_string(@__MODULE__,core,core_path)

fused_path=joinpath(@__DIR__,"mps_fused_backend.jl")
fused=replace_once(read(fused_path,String),"module FusedMPS","module SmoothFused")
fused=replace_once(fused,"const AD=Backend.MPSSVDAD","const AD=getfield(parentmodule(@__MODULE__),:SmoothAD)")
const GENERATED_FUSED_SHA=bytes2hex(sha256(fused))
include_string(@__MODULE__,fused,fused_path)

function build_model(positions,weights,edges,lambda;dt,c6,maxdim,cap,cutoff,kwargs...)
    physical=GridBackend.mps_grape_model(positions,weights,edges,lambda;dt,maxdim,
        adaptive_maxdim=cap,cutoff,c6,kwargs...)
    SmoothFused.Model(physical,positions,c6)
end

function evaluate(model,physical_fine;block,replay_workers=1,canonical_qr=true,star_checkpoint=true,kwargs...)
    SmoothAD.evaluate(model,physical_fine;block,replay_workers,canonical_qr,star_checkpoint,kwargs...)
end

function source_identity()
    paths=[core_path,fused_path,joinpath(@__DIR__,"smooth_spectral_compression_v3_20261116.jl"),
        joinpath(@__DIR__,"projector_chart_compression_20261115.jl"),@__FILE__,
        joinpath(ROOT,"MPS-UDG-Framework/mps_grape_core.jl"),
        joinpath(ROOT,"MPS-UDG-Framework/mps_phase_mpo.jl")]
    append!(paths,readdir(joinpath(ROOT,"MPS-UDG-Framework/vendor/MatrixAlgebraKit");join=true))
    (;method=METHOD_LABEL,generated_core_sha=GENERATED_CORE_SHA,generated_fused_sha=GENERATED_FUSED_SHA,
        source_sha=Dict(relpath(p,ROOT)=>bytes2hex(sha256(read(p))) for p in paths))
end
end
