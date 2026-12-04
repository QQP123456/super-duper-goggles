# Import/source identity only. No model build, FG or propagation.
using TOML,SHA
module Selected
include("../mps43_spectral_workspace_20261116/backend.jl")
end
include("backend.jl")
const S=Selected.SpectralBackend
const C=LanguageBackend
function canonical_core(s)
    replace(s,r"include\(\"[^\"]+/(?:factor_cache_parts_release|typed_factor_cache)\.jl\"\)"=>"include(\"CACHE\")")
end
@assert canonical_core(S.core)==canonical_core(C.core)
@assert S.fused==C.fused
@assert S.generated_patch==C.generated_patch
canonical_spectral(s)=replace(s,"/mps43_julia_discipline_20261117/../"=>"/")
@assert canonical_spectral(S.generated_spectral_patch)==canonical_spectral(C.generated_spectral_patch)
root=normpath(joinpath(@__DIR__,"../.."))
@assert read(joinpath(root,"exp/mps43_speed_20261116/factor_cache_parts_release.jl"))==read(joinpath(@__DIR__,"typed_factor_cache.jl"))
@assert read(joinpath(root,"exp/mps43_speed_20261116/spectrum_workspace.jl"))==read(joinpath(@__DIR__,"spectrum_workspace.jl"))
@assert read(joinpath(root,"exp/mps43_speed_20261116/smooth_spectral_parts.jl"))==read(joinpath(@__DIR__,"smooth_spectral_parts.jl"))
ss=S.BASE.CompactBackend.BASE.SmoothSpectralParts
method=which(ss.spectrum,Tuple{Vector{Float64},Int,Float64})
@assert endswith(string(method.file),"spectrum_workspace.jl")
out=ARGS[1];mkpath(out)
open(joinpath(out,"MERGE-VERIFICATION.toml"),"w") do io
    TOML.print(io,Dict("passed"=>true,"normalized_generated_core_equal"=>true,"fused_equal"=>true,
        "patches_equal"=>true,"tested_helper_bytes_equal"=>true,"active_spectrum_method"=>string(method.file),
        "model_builds"=>0,"FG"=>0,"evolutions"=>0))
end
println("MERGE_IMPORT_PASS; generated code differs only cache include filename; tested helpers exact")
