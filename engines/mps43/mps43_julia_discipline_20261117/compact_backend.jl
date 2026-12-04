"""Isolated lifetime experiment. No arithmetic, rank or VJP rule changes."""
module CompactBackend
using SHA
include("smooth_backend_prepared.jl")
const BASE=SmoothMPSBackendPrepared
const AD=BASE.SmoothADPrepared
const ROOT=normpath(joinpath(@__DIR__,"../.."))

# Only a non-recording tape can discard its old intermediates. Recording tapes
# retain every value needed by their reverse closures. The helper updates the
# state IDs, so all subsequent stars still refer to the current MPS tensors.
instrument="""
const STAR_COMPACTIONS=Threads.Atomic{Int}(0)
const STAR_RELEASED_HANDLES=Threads.Atomic{Int}(0)
function compact_after_star!(t,state)
    t.recording && return
    before=length(t.values)
    compact_forward!(t,state)
    Threads.atomic_add!(STAR_COMPACTIONS,1)
    Threads.atomic_add!(STAR_RELEASED_HANDLES,before-length(t.values))
    nothing
end
"""
original=read(joinpath(ROOT,"MPS-UDG-Framework/mps_svd_ad.jl"),String)
original=replace(original,"\r\n"=>"\n")
first_marker="function phases_eager!("
last_marker="\n\"\"\"Checkpoint inside a phase layer:"
first_pos=findfirst(first_marker,original)
last_pos=findfirst(last_marker,original)
first_pos===nothing && error("missing phases_eager source")
last_pos===nothing && error("missing phase-boundary source")
method=original[first(first_pos):first(last_pos)-1]
seam="        center=i\n    end\n    center\nend"
length(findall(seam,method))==1 || error("phase tail seam changed")
method=replace(method,seam=>"        center=i\n        compact_after_star!(t,state)\n    end\n    center\nend";count=1)
const GENERATED_PATCH=instrument*method
const PATCH_SHA=bytes2hex(sha256(GENERATED_PATCH))
Base.include_string(AD,GENERATED_PATCH,@__FILE__)

build_model(args...;kwargs...)=BASE.build_model(args...;kwargs...)
evaluate(args...;kwargs...)=BASE.evaluate(args...;kwargs...)
stats()=(compactions=AD.STAR_COMPACTIONS[],released_handles=AD.STAR_RELEASED_HANDLES[])
source_identity()=(;base=BASE.source_identity(),patch_sha=PATCH_SHA,
    wrapper_sha=bytes2hex(sha256(read(@__FILE__))))
end
