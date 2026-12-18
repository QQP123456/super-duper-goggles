# =============================================================================
# gadget-reduction/mps_gpu/mps_hip_runtime.jl
#
# Julia Libdl/ccall wrapper for libmps_hip.dll (ROCm 6.4 HIP + rocBLAS +
# rocSOLVER GPU-resident MPS engine for AMD Radeon RX 9070 XT).
# =============================================================================

using Libdl
using ITensors
using ITensorMPS

const MPS_HIP_DLL_PATH = joinpath(@__DIR__, "libmps_hip.dll")
const _MPS_HIP_LIB = Ref{Ptr{Cvoid}}(C_NULL)

function hip_mps_available()::Bool
    return isfile(MPS_HIP_DLL_PATH)
end

function _ensure_mps_hip_loaded!()
    if _MPS_HIP_LIB[] != C_NULL
        return _MPS_HIP_LIB[]
    end
    rocm_bin = get(ENV, "ROCM_BIN", raw"C:\Program Files\AMD\ROCm\6.4\bin")
    if isdir(rocm_bin)
        if !occursin(lowercase(rocm_bin), lowercase(get(ENV, "PATH", "")))
            ENV["PATH"] = rocm_bin * ";" * get(ENV, "PATH", "")
        end
        for dll in ("amdhip64_6.dll", "rocblas.dll", "rocsolver.dll")
            p = joinpath(rocm_bin, dll)
            if isfile(p)
                Libdl.dlopen(p, Libdl.RTLD_GLOBAL | Libdl.RTLD_LAZY)
            end
        end
    end
    isfile(MPS_HIP_DLL_PATH) || error("Missing $MPS_HIP_DLL_PATH; run build_mps_hip.ps1 first.")
    _MPS_HIP_LIB[] = Libdl.dlopen(MPS_HIP_DLL_PATH)
    return _MPS_HIP_LIB[]
end

@inline _mps_hip_sym(name::Symbol) = Libdl.dlsym(_ensure_mps_hip_loaded!(), name)

function hip_mps_device_name()::String
    buf = Vector{UInt8}(undef, 256)
    rc = ccall(_mps_hip_sym(:hip_mps_device_name), Int32, (Ptr{UInt8}, Int32), buf, Int32(length(buf)))
    rc == 0 || error("hip_mps_device_name failed (rc=$rc)")
    nul = findfirst(==(0x00), buf)
    return String(buf[1:(nul === nothing ? length(buf) : nul - 1)])
end

mutable struct HipMPSState
    handle::Ptr{Cvoid}
    n::Int
    maxdim_hint::Int
end

function HipMPSState(n::Int, maxdim_hint::Int=64)
    h = ccall(_mps_hip_sym(:hip_mps_create), Ptr{Cvoid}, (Int32, Int32), Int32(n), Int32(maxdim_hint))
    h == C_NULL && error("hip_mps_create failed for n=$n, maxdim_hint=$maxdim_hint")
    st = HipMPSState(h, n, maxdim_hint)
    finalizer(hip_mps_destroy!, st)
    return st
end

function hip_mps_destroy!(st::HipMPSState)
    if st.handle != C_NULL
        ccall(_mps_hip_sym(:hip_mps_destroy), Cvoid, (Ptr{Cvoid},), st.handle)
        st.handle = C_NULL
    end
    return nothing
end

function hip_mps_set_product_zero!(st::HipMPSState)
    rc = ccall(_mps_hip_sym(:hip_mps_set_product_zero), Int32, (Ptr{Cvoid},), st.handle)
    rc == 0 || error("hip_mps_set_product_zero failed (rc=$rc)")
    return st
end

function hip_mps_clone(src::HipMPSState)::HipMPSState
    dst = HipMPSState(src.n, src.maxdim_hint)
    rc = ccall(_mps_hip_sym(:hip_mps_clone_into), Int32, (Ptr{Cvoid}, Ptr{Cvoid}), dst.handle, src.handle)
    rc == 0 || error("hip_mps_clone_into failed (rc=$rc)")
    return dst
end

function hip_mps_maxlinkdim(st::HipMPSState)::Int
    return Int(ccall(_mps_hip_sym(:hip_mps_maxlinkdim), Int32, (Ptr{Cvoid},), st.handle))
end

# U_flat is a length-4n Vector{ComplexF64} where site k (1-based) holds column-major [u00, u10, u01, u11]
function hip_mps_apply_local_unitaries!(st::HipMPSState, U_flat::Vector{ComplexF64})
    @assert length(U_flat) == 4 * st.n
    rc = GC.@preserve U_flat ccall(
        _mps_hip_sym(:hip_mps_apply_local_unitaries), Int32,
        (Ptr{Cvoid}, Ptr{ComplexF64}), st.handle, pointer(U_flat)
    )
    rc == 0 || error("hip_mps_apply_local_unitaries failed (rc=$rc)")
    return st
end

# center, far are 1-based Julia indices (1 <= center < far <= n)
# phases has length (far - center): exp(-i * V_{center, k} * dt) for k = center+1 .. far
function hip_mps_apply_phase_star!(
    st::HipMPSState, center::Int, far::Int, phases::Vector{ComplexF64};
    maxdim::Int, cutoff::Float64
)
    @assert 1 <= center < far <= st.n
    @assert length(phases) == far - center
    max_d = Ref{Float64}(0.0)
    sum_d = Ref{Float64}(0.0)
    rc = GC.@preserve phases ccall(
        _mps_hip_sym(:hip_mps_apply_phase_star), Int32,
        (Ptr{Cvoid}, Int32, Int32, Ptr{ComplexF64}, Int32, Float64, Ptr{Float64}, Ptr{Float64}),
        st.handle, Int32(center - 1), Int32(far - 1), pointer(phases),
        Int32(maxdim), cutoff, max_d, sum_d
    )
    rc == 0 || error("hip_mps_apply_phase_star failed (rc=$rc, center=$center, far=$far)")
    return max_d[], sum_d[]
end

function hip_mps_normalize!(st::HipMPSState)::Float64
    nrm = Ref{Float64}(0.0)
    rc = ccall(_mps_hip_sym(:hip_mps_normalize), Int32, (Ptr{Cvoid}, Ptr{Float64}), st.handle, nrm)
    rc == 0 || error("hip_mps_normalize failed (rc=$rc)")
    return nrm[]
end

function hip_mps_occupations(st::HipMPSState)::Vector{Float64}
    occ = Vector{Float64}(undef, st.n)
    rc = GC.@preserve occ ccall(
        _mps_hip_sym(:hip_mps_occupations), Int32,
        (Ptr{Cvoid}, Ptr{Float64}), st.handle, pointer(occ)
    )
    rc == 0 || error("hip_mps_occupations failed (rc=$rc)")
    return occ
end

# Returns Vector of n 2x2 ComplexF64 matrices M_k[sp, s] = <chi | (|sp><s|)_k | psi>
function hip_mps_local_transitions(chi::HipMPSState, psi::HipMPSState)::Vector{Matrix{ComplexF64}}
    @assert chi.n == psi.n
    buf = Vector{ComplexF64}(undef, 4 * psi.n)
    rc = GC.@preserve buf ccall(
        _mps_hip_sym(:hip_mps_local_transitions), Int32,
        (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{ComplexF64}),
        chi.handle, psi.handle, pointer(buf)
    )
    rc == 0 || error("hip_mps_local_transitions failed (rc=$rc)")
    out = Vector{Matrix{ComplexF64}}(undef, psi.n)
    for k in 1:psi.n
        off = 4 * (k - 1)
        out[k] = ComplexF64[buf[off + 1] buf[off + 3]; buf[off + 2] buf[off + 4]]
    end
    return out
end

function hip_mps_sync()
    rc = ccall(_mps_hip_sym(:hip_mps_sync), Int32, ())
    rc == 0 || error("hip_mps_sync failed (rc=$rc)")
    return nothing
end

# ---------- Conversion: ITensorMPS.MPS <-> HipMPSState ----------

function itensor_to_hip_mps(psi::MPS; maxdim_hint::Int=max(64, maxlinkdim(psi)))::HipMPSState
    n = length(psi)
    st = HipMPSState(n, maxdim_hint)
    sites = siteinds(psi)
    links = linkinds(psi)
    for k in 1:n
        if n == 1
            arr = reshape(Array{ComplexF64}(psi[1], sites[1]), 1, 2, 1)
        elseif k == 1
            a2 = Array{ComplexF64}(psi[1], sites[1], links[1])
            arr = reshape(a2, 1, 2, size(a2, 2))
        elseif k == n
            a2 = Array{ComplexF64}(psi[n], links[n - 1], sites[n])
            arr = reshape(a2, size(a2, 1), 2, 1)
        else
            arr = Array{ComplexF64}(psi[k], links[k - 1], sites[k], links[k])
        end
        dL, _, dR = size(arr)
        flat = vec(arr)
        rc = GC.@preserve flat ccall(
            _mps_hip_sym(:hip_mps_set_site), Int32,
            (Ptr{Cvoid}, Int32, Int32, Int32, Ptr{ComplexF64}),
            st.handle, Int32(k - 1), Int32(dL), Int32(dR), pointer(flat)
        )
        rc == 0 || error("hip_mps_set_site failed at k=$k (rc=$rc)")
    end
    return st
end

function hip_to_itensor_mps(st::HipMPSState, sites::Vector{<:Index})::MPS
    n = st.n
    @assert length(sites) == n
    dLs = Vector{Int}(undef, n)
    dRs = Vector{Int}(undef, n)
    for k in 1:n
        dl = Ref{Int32}(0); dr = Ref{Int32}(0)
        rc = ccall(_mps_hip_sym(:hip_mps_get_site_dims), Int32,
                   (Ptr{Cvoid}, Int32, Ptr{Int32}, Ptr{Int32}),
                   st.handle, Int32(k - 1), dl, dr)
        rc == 0 || error("hip_mps_get_site_dims failed at k=$k")
        dLs[k] = Int(dl[])
        dRs[k] = Int(dr[])
    end
    links = [Index(dRs[k], "Link,l=$k") for k in 1:(n - 1)]
    tensors = Vector{ITensor}(undef, n)
    for k in 1:n
        buf = Vector{ComplexF64}(undef, dLs[k] * 2 * dRs[k])
        rc = GC.@preserve buf ccall(
            _mps_hip_sym(:hip_mps_get_site), Int32,
            (Ptr{Cvoid}, Int32, Ptr{ComplexF64}),
            st.handle, Int32(k - 1), pointer(buf)
        )
        rc == 0 || error("hip_mps_get_site failed at k=$k")
        arr = reshape(buf, dLs[k], 2, dRs[k])
        if n == 1
            tensors[1] = ITensor(reshape(arr, 2), sites[1])
        elseif k == 1
            tensors[1] = ITensor(reshape(arr, 2, dRs[1]), sites[1], links[1])
        elseif k == n
            tensors[n] = ITensor(reshape(arr, dLs[n], 2), links[n - 1], sites[n])
        else
            tensors[k] = ITensor(arr, links[k - 1], sites[k], links[k])
        end
    end
    return MPS(tensors)
end
