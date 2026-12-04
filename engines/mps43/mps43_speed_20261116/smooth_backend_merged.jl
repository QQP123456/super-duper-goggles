"""Active43 backend: qualified Prepared math plus tested non-recording lifetimes."""
module SmoothMPSBackendMerged
using SHA
include("../mps43_workspace_20261116/compact_backend.jl")
const BASE=CompactBackend.BASE
const SmoothADPrepared=CompactBackend.AD
const core=BASE.core
const fused=BASE.fused
const generated_patch=CompactBackend.GENERATED_PATCH
const build_model=CompactBackend.build_model
const evaluate=CompactBackend.evaluate
const stats=CompactBackend.stats
function source_identity()
    identity=BASE.source_identity()
    sources=copy(identity.source_sha)
    for path in (@__FILE__,joinpath(@__DIR__,"../mps43_workspace_20261116/compact_backend.jl"))
        sources[relpath(path,BASE.ROOT)]=bytes2hex(sha256(read(path)))
    end
    (;method=identity.method*" / per-star non-recording compaction",
      generated_core_sha=identity.generated_core_sha,
      generated_fused_sha=identity.generated_fused_sha,
      generated_patch_sha=CompactBackend.PATCH_SHA,source_sha=sources)
end
end
