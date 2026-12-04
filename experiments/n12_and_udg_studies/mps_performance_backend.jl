# Compatibility entry for existing experiments; numerical implementation lives in Framework.
isdefined(@__MODULE__,:RecoveryMPSBackend) || include(joinpath(@__DIR__,"recovery_mps_backend.jl"))
const CB=RecoveryMPSBackend
isdefined(CB,:MPSFullCapacity) || Base.include(CB,joinpath(@__DIR__,"../MPS-UDG-Framework/mps_fullcapacity.jl"))
local_transition_sum(args...)=CB.MPSFullCapacity.local_transition_sum(args...)
performance_evaluate(args...;kwargs...)=CB.MPSFullCapacity.evaluate(args...;kwargs...)
