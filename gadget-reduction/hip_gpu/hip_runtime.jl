# =============================================================================
# hip_gpu/hip_runtime.jl
#
# Lightweight Libdl/ccall bridge from native Windows Julia to librydberg_hip.dll
# (compiled via ROCm 6.4 hipcc for gfx1201 / RX 9070 XT).
# =============================================================================

using Libdl

const HIP_DLL_PATH = joinpath(@__DIR__, "librydberg_hip.dll")
const _HIP_LIB_HANDLE = Ref{Ptr{Cvoid}}(C_NULL)

function _ensure_hip_loaded!()
    if _HIP_LIB_HANDLE[] != C_NULL
        return _HIP_LIB_HANDLE[]
    end
    # Preload ROCm runtime DLLs if not already on PATH
    rocm_bin = get(ENV, "ROCM_BIN", raw"C:\Program Files\AMD\ROCm\6.4\bin")
    if isdir(rocm_bin)
        if !occursin(lowercase(rocm_bin), lowercase(get(ENV, "PATH", "")))
            ENV["PATH"] = rocm_bin * ";" * get(ENV, "PATH", "")
        end
        amdhip = joinpath(rocm_bin, "amdhip64_6.dll")
        if isfile(amdhip)
            Libdl.dlopen(amdhip, Libdl.RTLD_GLOBAL | Libdl.RTLD_LAZY)
        end
    end
    isfile(HIP_DLL_PATH) || error("Missing $HIP_DLL_PATH; run build_hip_dll.ps1 first.")
    _HIP_LIB_HANDLE[] = Libdl.dlopen(HIP_DLL_PATH)
    return _HIP_LIB_HANDLE[]
end

@inline function _hip_sym(name::Symbol)
    return Libdl.dlsym(_ensure_hip_loaded!(), name)
end

function hip_device_name()::String
    buf = Vector{UInt8}(undef, 256)
    rc = ccall(_hip_sym(:hip_device_name), Int32, (Ptr{UInt8}, Int32), buf, Int32(length(buf)))
    rc == 0 || error("hip_device_name failed (err=$rc)")
    nul = findfirst(==(0x00), buf)
    return String(buf[1:(nul === nothing ? length(buf) : nul - 1)])
end

function hip_sync()
    rc = ccall(_hip_sym(:hip_sync), Int32, ())
    rc == 0 || error("hip_sync failed (err=$rc)")
    return nothing
end

# ---------- Device Buffer Wrapper ----------

mutable struct HipBuf{T}
    ptr::Ptr{Cvoid}
    len::Int
end

function hip_alloc(::Type{T}, len::Int) where {T}
    bytes = Int64(len) * Int64(sizeof(T))
    ptr = ccall(_hip_sym(:hip_malloc), Ptr{Cvoid}, (Int64,), max(bytes, Int64(16)))
    ptr == C_NULL && error("hip_malloc failed for $len x $T ($bytes bytes)")
    buf = HipBuf{T}(ptr, len)
    finalizer(hip_free!, buf)
    return buf
end

function hip_free!(buf::HipBuf)
    if buf.ptr != C_NULL
        ccall(_hip_sym(:hip_free), Int32, (Ptr{Cvoid},), buf.ptr)
        buf.ptr = C_NULL
        buf.len = 0
    end
    return nothing
end

function hip_zeros(::Type{T}, len::Int) where {T}
    buf = hip_alloc(T, len)
    hip_zero!(buf)
    return buf
end

function hip_zero!(buf::HipBuf{T}) where {T}
    bytes = Int64(buf.len) * Int64(sizeof(T))
    rc = ccall(_hip_sym(:hip_memset_zero), Int32, (Ptr{Cvoid}, Int64), buf.ptr, bytes)
    rc == 0 || error("hip_memset_zero failed (err=$rc)")
    return buf
end

function hip_upload!(dst::HipBuf{T}, src::AbstractArray{T}) where {T}
    @assert length(src) == dst.len "hip_upload! length mismatch: $(length(src)) vs $(dst.len)"
    bytes = Int64(dst.len) * Int64(sizeof(T))
    rc = GC.@preserve src ccall(_hip_sym(:hip_memcpy_h2d), Int32,
        (Ptr{Cvoid}, Ptr{Cvoid}, Int64), dst.ptr, pointer(src), bytes)
    rc == 0 || error("hip_memcpy_h2d failed (err=$rc)")
    return dst
end

function hip_from_host(src::AbstractArray{T}) where {T}
    arr = src isa Array{T} ? src : collect(T, src)
    buf = hip_alloc(T, length(arr))
    return hip_upload!(buf, arr)
end

function hip_download!(dst::Array{T}, src::HipBuf{T}) where {T}
    @assert length(dst) == src.len "hip_download! length mismatch: $(length(dst)) vs $(src.len)"
    bytes = Int64(src.len) * Int64(sizeof(T))
    rc = GC.@preserve dst ccall(_hip_sym(:hip_memcpy_d2h), Int32,
        (Ptr{Cvoid}, Ptr{Cvoid}, Int64), pointer(dst), src.ptr, bytes)
    rc == 0 || error("hip_memcpy_d2h failed (err=$rc)")
    return dst
end

function hip_to_host(src::HipBuf{T}) where {T}
    out = Vector{T}(undef, src.len)
    return hip_download!(out, src)
end

function hip_copy_d2d!(dst::HipBuf{T}, src::HipBuf{T}) where {T}
    @assert dst.len == src.len
    bytes = Int64(src.len) * Int64(sizeof(T))
    rc = ccall(_hip_sym(:hip_memcpy_d2d), Int32,
        (Ptr{Cvoid}, Ptr{Cvoid}, Int64), dst.ptr, src.ptr, bytes)
    rc == 0 || error("hip_memcpy_d2d failed (err=$rc)")
    return dst
end

function hip_clone(src::HipBuf{T}) where {T}
    dst = hip_alloc(T, src.len)
    return hip_copy_d2d!(dst, src)
end

function hip_set_unit_state!(d_psi::HipBuf{ComplexF64})
    rc = ccall(_hip_sym(:hip_set_unit_state), Int32, (Ptr{Cvoid}, Int32), d_psi.ptr, Int32(d_psi.len))
    rc == 0 || error("hip_set_unit_state failed (err=$rc)")
    return d_psi
end

function hip_sum_abs2_indices(d_psi::HipBuf{ComplexF64}, opt_indices::Vector{Int})::Float64
    idx32 = Int32.(opt_indices)
    out = Ref{Float64}(0.0)
    rc = GC.@preserve idx32 ccall(_hip_sym(:hip_sum_abs2_indices), Int32,
        (Ptr{Cvoid}, Ptr{Int32}, Int32, Ptr{Float64}),
        d_psi.ptr, pointer(idx32), Int32(length(idx32)), out)
    rc == 0 || error("hip_sum_abs2_indices failed (err=$rc)")
    return out[]
end

# ---------- Kernel Launchers ----------

@inline function hip_cheb_init!(dst::HipBuf{ComplexF64}, w0::HipBuf{ComplexF64},
                                w1::HipBuf{ComplexF64}, src::HipBuf{ComplexF64},
                                c0::ComplexF64, c1::ComplexF64, inv_lam::Float64,
                                rowptr::HipBuf{Int64}, colval::HipBuf{Int32}, D::Int32)
    ccall(_hip_sym(:hip_launch_cheb_init), Cvoid,
        (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid},
         Float64, Float64, Float64, Float64, Float64,
         Ptr{Cvoid}, Ptr{Cvoid}, Int32),
        dst.ptr, w0.ptr, w1.ptr, src.ptr,
        real(c0), imag(c0), real(c1), imag(c1), inv_lam,
        rowptr.ptr, colval.ptr, D)
end

@inline function hip_cheb_step!(dst::HipBuf{ComplexF64}, w2::HipBuf{ComplexF64},
                                w1::HipBuf{ComplexF64}, w0::HipBuf{ComplexF64},
                                cp::ComplexF64, two_inv_lam::Float64,
                                rowptr::HipBuf{Int64}, colval::HipBuf{Int32}, D::Int32)
    ccall(_hip_sym(:hip_launch_cheb_step), Cvoid,
        (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid},
         Float64, Float64, Float64, Ptr{Cvoid}, Ptr{Cvoid}, Int32),
        dst.ptr, w2.ptr, w1.ptr, w0.ptr,
        real(cp), imag(cp), two_inv_lam, rowptr.ptr, colval.ptr, D)
end

@inline function hip_scale_vec!(dst::HipBuf{ComplexF64}, src::HipBuf{ComplexF64},
                                c::ComplexF64, D::Int32)
    ccall(_hip_sym(:hip_launch_scale_vec), Cvoid,
        (Ptr{Cvoid}, Ptr{Cvoid}, Float64, Float64, Int32),
        dst.ptr, src.ptr, real(c), imag(c), D)
end

@inline function hip_diag_half_damped!(psi::HipBuf{ComplexF64}, masks::HipBuf{UInt32},
                                       Vd::HipBuf{Float64}, Wd::HipBuf{Float64},
                                       db::Float64, es::Float64, half_dt::Float64,
                                       l0::HipBuf{Float64}, l1::HipBuf{Float64},
                                       l2::HipBuf{Float64}, l3::HipBuf{Float64},
                                       damp_lut::HipBuf{Float64}, D::Int32)
    ccall(_hip_sym(:hip_launch_diag_half_damped), Cvoid,
        (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid},
         Float64, Float64, Float64,
         Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Int32),
        psi.ptr, masks.ptr, Vd.ptr, Wd.ptr, db, es, half_dt,
        l0.ptr, l1.ptr, l2.ptr, l3.ptr, damp_lut.ptr, D)
end

@inline function hip_diag_half_damped_out!(dst::HipBuf{ComplexF64}, src::HipBuf{ComplexF64},
                                           masks::HipBuf{UInt32},
                                           Vd::HipBuf{Float64}, Wd::HipBuf{Float64},
                                           db::Float64, es::Float64, half_dt::Float64,
                                           l0::HipBuf{Float64}, l1::HipBuf{Float64},
                                           l2::HipBuf{Float64}, l3::HipBuf{Float64},
                                           damp_lut::HipBuf{Float64}, D::Int32)
    ccall(_hip_sym(:hip_launch_diag_half_damped_out), Cvoid,
        (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid},
         Float64, Float64, Float64,
         Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Int32),
        dst.ptr, src.ptr, masks.ptr, Vd.ptr, Wd.ptr, db, es, half_dt,
        l0.ptr, l1.ptr, l2.ptr, l3.ptr, damp_lut.ptr, D)
end

@inline function hip_reduce_norm2_and_nr!(out_n::HipBuf{Float64}, out_r::HipBuf{Float64},
                                          psi::HipBuf{ComplexF64}, masks::HipBuf{UInt32},
                                          D::Int32, nblocks::Int32)
    ccall(_hip_sym(:hip_launch_reduce_norm2_and_nr), Cvoid,
        (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Int32, Int32),
        out_n.ptr, out_r.ptr, psi.ptr, masks.ptr, D, nblocks)
end

@inline function hip_reduce_norm2_and_w!(out_n::HipBuf{Float64}, out_w::HipBuf{Float64},
                                         psi::HipBuf{ComplexF64}, Wd_int::HipBuf{Int32},
                                         D::Int32, nblocks::Int32)
    ccall(_hip_sym(:hip_launch_reduce_norm2_and_w), Cvoid,
        (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Int32, Int32),
        out_n.ptr, out_w.ptr, psi.ptr, Wd_int.ptr, D, nblocks)
end

@inline function hip_reduce_norm2!(out_n::HipBuf{Float64}, psi::HipBuf{ComplexF64},
                                   D::Int32, nblocks::Int32)
    ccall(_hip_sym(:hip_launch_reduce_norm2), Cvoid,
        (Ptr{Cvoid}, Ptr{Cvoid}, Int32, Int32),
        out_n.ptr, psi.ptr, D, nblocks)
end

@inline function hip_reduce_occ_weights!(out_blocks::HipBuf{Float64}, psi::HipBuf{ComplexF64},
                                         masks::HipBuf{UInt32}, D::Int32,
                                         nblocks_occ::Int32, n_atoms::Int32)
    ccall(_hip_sym(:hip_launch_reduce_occ_weights), Cvoid,
        (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Int32, Int32, Int32),
        out_blocks.ptr, psi.ptr, masks.ptr, D, nblocks_occ, n_atoms)
end

@inline function hip_normalize_psi!(psi::HipBuf{ComplexF64}, inv_nrm::Float64, D::Int32)
    ccall(_hip_sym(:hip_launch_normalize_psi), Cvoid,
        (Ptr{Cvoid}, Float64, Int32), psi.ptr, inv_nrm, D)
end

@inline function hip_apply_dephasing!(psi::HipBuf{ComplexF64}, masks::HipBuf{UInt32},
                                      bitmask::UInt32, D::Int32)
    ccall(_hip_sym(:hip_launch_apply_dephasing), Cvoid,
        (Ptr{Cvoid}, Ptr{Cvoid}, UInt32, Int32), psi.ptr, masks.ptr, bitmask, D)
end

@inline function hip_apply_recycle!(buf::HipBuf{ComplexF64}, psi::HipBuf{ComplexF64},
                                    masks::HipBuf{UInt32}, rowptr::HipBuf{Int64},
                                    colval::HipBuf{Int32}, bitmask::UInt32, D::Int32)
    ccall(_hip_sym(:hip_launch_apply_recycle), Cvoid,
        (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, UInt32, Int32),
        buf.ptr, psi.ptr, masks.ptr, rowptr.ptr, colval.ptr, bitmask, D)
end

@inline function hip_diag_half_unitary_out!(dst::HipBuf{ComplexF64}, src::HipBuf{ComplexF64},
                                            masks::HipBuf{UInt32},
                                            Vd::HipBuf{Float64}, Wd::HipBuf{Float64},
                                            db::Float64, es::Float64, sgn_half_dt::Float64,
                                            l0::HipBuf{Float64}, l1::HipBuf{Float64},
                                            l2::HipBuf{Float64}, l3::HipBuf{Float64}, D::Int32)
    ccall(_hip_sym(:hip_launch_diag_half_unitary_out), Cvoid,
        (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid},
         Float64, Float64, Float64,
         Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Int32),
        dst.ptr, src.ptr, masks.ptr, Vd.ptr, Wd.ptr, db, es, sgn_half_dt,
        l0.ptr, l1.ptr, l2.ptr, l3.ptr, D)
end

@inline function hip_init_chi!(chi::HipBuf{ComplexF64}, psi::HipBuf{ComplexF64},
                               Wd_int::HipBuf{Int32}, D::Int32)
    ccall(_hip_sym(:hip_launch_init_chi), Cvoid,
        (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Int32), chi.ptr, psi.ptr, Wd_int.ptr, D)
end

@inline function hip_accum_gk_and_step_chi!(chi::HipBuf{ComplexF64}, d_gk::HipBuf{Float64},
                                            state::HipBuf{ComplexF64}, masks::HipBuf{UInt32},
                                            Vd::HipBuf{Float64}, Wd::HipBuf{Float64},
                                            db::Float64, es::Float64, dt::Float64,
                                            l0::HipBuf{Float64}, l1::HipBuf{Float64},
                                            l2::HipBuf{Float64}, l3::HipBuf{Float64}, D::Int32)
    ccall(_hip_sym(:hip_launch_accum_gk_and_step_chi), Cvoid,
        (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid},
         Float64, Float64, Float64,
         Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Int32),
        chi.ptr, d_gk.ptr, state.ptr, masks.ptr, Vd.ptr, Wd.ptr, db, es, dt,
        l0.ptr, l1.ptr, l2.ptr, l3.ptr, D)
end

@inline function hip_reduce_atom_grad!(out_blocks::HipBuf{Float64}, d_gk::HipBuf{Float64},
                                       masks::HipBuf{UInt32}, D::Int32,
                                       nblocks_occ::Int32, n_atoms::Int32)
    ccall(_hip_sym(:hip_launch_reduce_atom_grad), Cvoid,
        (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}, Int32, Int32, Int32),
        out_blocks.ptr, d_gk.ptr, masks.ptr, D, nblocks_occ, n_atoms)
end
