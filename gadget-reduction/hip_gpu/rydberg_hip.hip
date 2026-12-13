// =============================================================================
// hip_gpu/rydberg_hip.hip
//
// Native Windows ROCm/HIP C-ABI shared library (librydberg_hip.dll) for
// open-system 3-channel Lindblad/MCWF evolution and locked-center ancilla GRAPE.
// Mirrors all 16 hand-written kernels in ../cuda_gpu/planA_v2_{mcwf,grape}_cuda.jl
// with exact ComplexF64 (double2) arithmetic.
// =============================================================================

#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>

#ifdef _WIN32
#define HIP_EXPORT extern "C" __declspec(dllexport)
#else
#define HIP_EXPORT extern "C"
#endif

struct c64 {
    double re;
    double im;
};

static inline int calc_blocks(int32_t D, int threads = 256) {
    int b = (D + threads - 1) / threads;
    return b > 4096 ? 4096 : (b < 1 ? 1 : b);
}

// ---------- Memory & Device Management C ABI ----------

HIP_EXPORT int32_t hip_device_name(char* buf, int32_t buflen) {
    hipDeviceProp_t prop;
    hipError_t err = hipGetDeviceProperties(&prop, 0);
    if (err != hipSuccess) return (int32_t)err;
    snprintf(buf, (size_t)buflen, "%s (%s)", prop.name, prop.gcnArchName);
    return 0;
}

HIP_EXPORT void* hip_malloc(int64_t bytes) {
    void* ptr = nullptr;
    hipError_t err = hipMalloc(&ptr, (size_t)bytes);
    if (err != hipSuccess) return nullptr;
    return ptr;
}

HIP_EXPORT int32_t hip_free(void* ptr) {
    if (!ptr) return 0;
    return (int32_t)hipFree(ptr);
}

HIP_EXPORT int32_t hip_memcpy_h2d(void* dst, const void* src, int64_t bytes) {
    return (int32_t)hipMemcpy(dst, src, (size_t)bytes, hipMemcpyHostToDevice);
}

HIP_EXPORT int32_t hip_memcpy_d2h(void* dst, const void* src, int64_t bytes) {
    return (int32_t)hipMemcpy(dst, src, (size_t)bytes, hipMemcpyDeviceToHost);
}

HIP_EXPORT int32_t hip_memcpy_d2d(void* dst, const void* src, int64_t bytes) {
    return (int32_t)hipMemcpy(dst, src, (size_t)bytes, hipMemcpyDeviceToDevice);
}

HIP_EXPORT int32_t hip_memset_zero(void* dst, int64_t bytes) {
    return (int32_t)hipMemset(dst, 0, (size_t)bytes);
}

HIP_EXPORT int32_t hip_sync() {
    return (int32_t)hipDeviceSynchronize();
}

HIP_EXPORT int32_t hip_set_unit_state(void* d_psi, int32_t D) {
    hipError_t err = hipMemset(d_psi, 0, (size_t)D * sizeof(c64));
    if (err != hipSuccess) return (int32_t)err;
    c64 one = {1.0, 0.0};
    return (int32_t)hipMemcpy(d_psi, &one, sizeof(c64), hipMemcpyHostToDevice);
}

HIP_EXPORT int32_t hip_sum_abs2_indices(const void* d_psi_v, const int32_t* h_idx_1based,
                                        int32_t n_idx, double* out_sum) {
    const c64* d_psi = (const c64*)d_psi_v;
    double acc = 0.0;
    for (int32_t i = 0; i < n_idx; ++i) {
        int32_t k0 = h_idx_1based[i] - 1;
        c64 z = {0.0, 0.0};
        hipError_t err = hipMemcpy(&z, d_psi + k0, sizeof(c64), hipMemcpyDeviceToHost);
        if (err != hipSuccess) return (int32_t)err;
        acc += z.re * z.re + z.im * z.im;
    }
    *out_sum = acc;
    return 0;
}

// ---------- MCWF / Propagation Kernels (12 kernels) ----------

__global__ void cheb_init_kernel(
    c64* __restrict__ dst, c64* __restrict__ w0, c64* __restrict__ w1,
    const c64* __restrict__ src,
    double c0_re, double c0_im, double c1_re, double c1_im,
    double inv_lam, const int64_t* __restrict__ rowptr,
    const int32_t* __restrict__ colval, int32_t D)
{
    int32_t k = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    int32_t stride = (int32_t)(gridDim.x * blockDim.x);
    for (; k < D; k += stride) {
        c64 s0 = src[k];
        w0[k] = s0;
        double ar = 0.0, ai = 0.0;
        int64_t p1 = rowptr[k] - 1;
        int64_t p2 = rowptr[k + 1] - 1;
        for (int64_t ptr = p1; ptr < p2; ++ptr) {
            c64 v = src[colval[ptr] - 1];
            ar += v.re;
            ai += v.im;
        }
        double t1r = inv_lam * ar;
        double t1i = inv_lam * ai;
        w1[k] = {t1r, t1i};
        double dr = (c0_re * s0.re - c0_im * s0.im) + (c1_re * t1r - c1_im * t1i);
        double di = (c0_re * s0.im + c0_im * s0.re) + (c1_re * t1i + c1_im * t1r);
        dst[k] = {dr, di};
    }
}

__global__ void cheb_step_kernel(
    c64* __restrict__ dst, c64* __restrict__ w2,
    const c64* __restrict__ w1, const c64* __restrict__ w0,
    double cp_re, double cp_im, double two_inv_lam,
    const int64_t* __restrict__ rowptr, const int32_t* __restrict__ colval, int32_t D)
{
    int32_t k = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    int32_t stride = (int32_t)(gridDim.x * blockDim.x);
    for (; k < D; k += stride) {
        double ar = 0.0, ai = 0.0;
        int64_t p1 = rowptr[k] - 1;
        int64_t p2 = rowptr[k + 1] - 1;
        for (int64_t ptr = p1; ptr < p2; ++ptr) {
            c64 v = w1[colval[ptr] - 1];
            ar += v.re;
            ai += v.im;
        }
        c64 old0 = w0[k];
        double t2r = two_inv_lam * ar - old0.re;
        double t2i = two_inv_lam * ai - old0.im;
        w2[k] = {t2r, t2i};
        c64 d = dst[k];
        d.re += cp_re * t2r - cp_im * t2i;
        d.im += cp_re * t2i + cp_im * t2r;
        dst[k] = d;
    }
}

__global__ void scale_vec_kernel(
    c64* __restrict__ dst, const c64* __restrict__ src,
    double c_re, double c_im, int32_t D)
{
    int32_t k = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    int32_t stride = (int32_t)(gridDim.x * blockDim.x);
    for (; k < D; k += stride) {
        c64 s = src[k];
        dst[k] = {c_re * s.re - c_im * s.im, c_re * s.im + c_im * s.re};
    }
}

__global__ void apply_diag_half_damped_kernel(
    c64* __restrict__ psi, const uint32_t* __restrict__ masks,
    const double* __restrict__ Vd, const double* __restrict__ Wd,
    double delta_base, double e_shift, double half_dt,
    const double* __restrict__ l0, const double* __restrict__ l1,
    const double* __restrict__ l2, const double* __restrict__ l3,
    const double* __restrict__ damp_lut, int32_t D)
{
    int32_t k = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    int32_t stride = (int32_t)(gridDim.x * blockDim.x);
    for (; k < D; k += stride) {
        uint32_t m = masks[k];
        double anc = l0[m & 0xffu] + l1[(m >> 8) & 0xffu] +
                     l2[(m >> 16) & 0xffu] + l3[(m >> 24) & 0xffu];
        double E = Vd[k] - delta_base * Wd[k] - anc - e_shift;
        double s, c;
        sincos(-half_dt * E, &s, &c);
        double d = damp_lut[__popc(m)];
        double fr = d * c;
        double fi = d * s;
        c64 z = psi[k];
        psi[k] = {z.re * fr - z.im * fi, z.re * fi + z.im * fr};
    }
}

__global__ void apply_diag_half_damped_out_kernel(
    c64* __restrict__ dst, const c64* __restrict__ src,
    const uint32_t* __restrict__ masks,
    const double* __restrict__ Vd, const double* __restrict__ Wd,
    double delta_base, double e_shift, double half_dt,
    const double* __restrict__ l0, const double* __restrict__ l1,
    const double* __restrict__ l2, const double* __restrict__ l3,
    const double* __restrict__ damp_lut, int32_t D)
{
    int32_t k = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    int32_t stride = (int32_t)(gridDim.x * blockDim.x);
    for (; k < D; k += stride) {
        uint32_t m = masks[k];
        double anc = l0[m & 0xffu] + l1[(m >> 8) & 0xffu] +
                     l2[(m >> 16) & 0xffu] + l3[(m >> 24) & 0xffu];
        double E = Vd[k] - delta_base * Wd[k] - anc - e_shift;
        double s, c;
        sincos(-half_dt * E, &s, &c);
        double d = damp_lut[__popc(m)];
        double fr = d * c;
        double fi = d * s;
        c64 z = src[k];
        dst[k] = {z.re * fr - z.im * fi, z.re * fi + z.im * fr};
    }
}

__global__ void reduce_norm2_and_nr_kernel(
    double* __restrict__ out_n, double* __restrict__ out_r,
    const c64* __restrict__ psi, const uint32_t* __restrict__ masks, int32_t D)
{
    __shared__ double sh_n[256];
    __shared__ double sh_r[256];
    int tid = (int)threadIdx.x;
    int32_t k = (int32_t)(blockIdx.x * blockDim.x + tid);
    int32_t stride = (int32_t)(gridDim.x * blockDim.x);
    double ln = 0.0, lr = 0.0;
    for (; k < D; k += stride) {
        c64 z = psi[k];
        double pk = z.re * z.re + z.im * z.im;
        ln += pk;
        lr += (double)__popc(masks[k]) * pk;
    }
    sh_n[tid] = ln;
    sh_r[tid] = lr;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            sh_n[tid] += sh_n[tid + off];
            sh_r[tid] += sh_r[tid + off];
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_n[blockIdx.x] = sh_n[0];
        out_r[blockIdx.x] = sh_r[0];
    }
}

__global__ void reduce_norm2_and_w_kernel(
    double* __restrict__ out_n, double* __restrict__ out_w,
    const c64* __restrict__ psi, const int32_t* __restrict__ Wd_int, int32_t D)
{
    __shared__ double sh_n[256];
    __shared__ double sh_w[256];
    int tid = (int)threadIdx.x;
    int32_t k = (int32_t)(blockIdx.x * blockDim.x + tid);
    int32_t stride = (int32_t)(gridDim.x * blockDim.x);
    double ln = 0.0, lw = 0.0;
    for (; k < D; k += stride) {
        c64 z = psi[k];
        double pk = z.re * z.re + z.im * z.im;
        ln += pk;
        lw += (double)Wd_int[k] * pk;
    }
    sh_n[tid] = ln;
    sh_w[tid] = lw;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            sh_n[tid] += sh_n[tid + off];
            sh_w[tid] += sh_w[tid + off];
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_n[blockIdx.x] = sh_n[0];
        out_w[blockIdx.x] = sh_w[0];
    }
}

__global__ void reduce_norm2_kernel(
    double* __restrict__ out_n, const c64* __restrict__ psi, int32_t D)
{
    __shared__ double sh_n[256];
    int tid = (int)threadIdx.x;
    int32_t k = (int32_t)(blockIdx.x * blockDim.x + tid);
    int32_t stride = (int32_t)(gridDim.x * blockDim.x);
    double ln = 0.0;
    for (; k < D; k += stride) {
        c64 z = psi[k];
        ln += z.re * z.re + z.im * z.im;
    }
    sh_n[tid] = ln;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            sh_n[tid] += sh_n[tid + off];
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_n[blockIdx.x] = sh_n[0];
    }
}

// Column-major out_blocks[nb_occ, n]: index = atom_i * nb_occ + blockIdx.x
__global__ void reduce_occ_weights_kernel(
    double* __restrict__ out_blocks, const c64* __restrict__ psi,
    const uint32_t* __restrict__ masks, int32_t D)
{
    __shared__ double sh[256];
    int tid = (int)threadIdx.x;
    int atom_i = (int)blockIdx.y;
    uint32_t bitmask = 1u << atom_i;
    int32_t k = (int32_t)(blockIdx.x * blockDim.x + tid);
    int32_t stride = (int32_t)(gridDim.x * blockDim.x);
    double acc = 0.0;
    for (; k < D; k += stride) {
        if ((masks[k] & bitmask) != 0u) {
            c64 z = psi[k];
            acc += z.re * z.re + z.im * z.im;
        }
    }
    sh[tid] = acc;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) sh[tid] += sh[tid + off];
        __syncthreads();
    }
    if (tid == 0) {
        out_blocks[atom_i * (int)gridDim.x + (int)blockIdx.x] = sh[0];
    }
}

__global__ void normalize_psi_kernel(c64* __restrict__ psi, double inv_nrm, int32_t D) {
    int32_t k = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    int32_t stride = (int32_t)(gridDim.x * blockDim.x);
    for (; k < D; k += stride) {
        c64 z = psi[k];
        psi[k] = {z.re * inv_nrm, z.im * inv_nrm};
    }
}

__global__ void apply_dephasing_kernel(
    c64* __restrict__ psi, const uint32_t* __restrict__ masks,
    uint32_t bitmask, int32_t D)
{
    int32_t k = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    int32_t stride = (int32_t)(gridDim.x * blockDim.x);
    for (; k < D; k += stride) {
        if ((masks[k] & bitmask) == 0u) {
            psi[k] = {0.0, 0.0};
        }
    }
}

__global__ void apply_recycle_kernel(
    c64* __restrict__ buf, const c64* __restrict__ psi,
    const uint32_t* __restrict__ masks, const int64_t* __restrict__ rowptr,
    const int32_t* __restrict__ colval, uint32_t bitmask, int32_t D)
{
    int32_t k = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    int32_t stride = (int32_t)(gridDim.x * blockDim.x);
    for (; k < D; k += stride) {
        uint32_t c = masks[k];
        if ((c & bitmask) != 0u) {
            uint32_t target = c ^ bitmask;
            int64_t p1 = rowptr[k] - 1;
            int64_t p2 = rowptr[k + 1] - 1;
            for (int64_t ptr = p1; ptr < p2; ++ptr) {
                int32_t j = colval[ptr] - 1;
                if (masks[j] == target) {
                    buf[j] = psi[k];
                    break;
                }
            }
        }
    }
}

// ---------- GRAPE Adjoint Kernels (4 kernels) ----------

__global__ void apply_diag_half_unitary_out_kernel(
    c64* __restrict__ dst, const c64* __restrict__ src,
    const uint32_t* __restrict__ masks,
    const double* __restrict__ Vd, const double* __restrict__ Wd,
    double delta_base, double e_shift, double sgn_half_dt,
    const double* __restrict__ l0, const double* __restrict__ l1,
    const double* __restrict__ l2, const double* __restrict__ l3, int32_t D)
{
    int32_t k = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    int32_t stride = (int32_t)(gridDim.x * blockDim.x);
    for (; k < D; k += stride) {
        uint32_t m = masks[k];
        double anc = l0[m & 0xffu] + l1[(m >> 8) & 0xffu] +
                     l2[(m >> 16) & 0xffu] + l3[(m >> 24) & 0xffu];
        double E = Vd[k] - delta_base * Wd[k] - anc - e_shift;
        double s, c;
        sincos(sgn_half_dt * E, &s, &c);
        c64 z = src[k];
        dst[k] = {z.re * c - z.im * s, z.re * s + z.im * c};
    }
}

__global__ void init_chi_kernel(
    c64* __restrict__ chi, const c64* __restrict__ psi,
    const int32_t* __restrict__ Wd_int, int32_t D)
{
    int32_t k = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    int32_t stride = (int32_t)(gridDim.x * blockDim.x);
    for (; k < D; k += stride) {
        double w = (double)Wd_int[k];
        c64 z = psi[k];
        chi[k] = {w * z.re, w * z.im};
    }
}

__global__ void accum_gk_and_step_chi_kernel(
    c64* __restrict__ chi, double* __restrict__ d_gk,
    const c64* __restrict__ state, const uint32_t* __restrict__ masks,
    const double* __restrict__ Vd, const double* __restrict__ Wd,
    double delta_base, double e_shift, double dt,
    const double* __restrict__ l0, const double* __restrict__ l1,
    const double* __restrict__ l2, const double* __restrict__ l3, int32_t D)
{
    int32_t k = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    int32_t stride = (int32_t)(gridDim.x * blockDim.x);
    double half_dt = 0.5 * dt;
    for (; k < D; k += stride) {
        uint32_t m = masks[k];
        c64 ck = chi[k];
        c64 sk = state[k];
        d_gk[k] = dt * (ck.re * sk.im - ck.im * sk.re);
        double anc = l0[m & 0xffu] + l1[(m >> 8) & 0xffu] +
                     l2[(m >> 16) & 0xffu] + l3[(m >> 24) & 0xffu];
        double E = Vd[k] - delta_base * Wd[k] - anc - e_shift;
        double s, c;
        sincos(half_dt * E, &s, &c);
        chi[k] = {ck.re * c - ck.im * s, ck.re * s + ck.im * c};
    }
}

// Column-major out_blocks[nb_occ, n]: index = atom_i * nb_occ + blockIdx.x
__global__ void reduce_atom_grad_kernel(
    double* __restrict__ out_blocks, const double* __restrict__ d_gk,
    const uint32_t* __restrict__ masks, int32_t D)
{
    __shared__ double sh[256];
    int tid = (int)threadIdx.x;
    int atom_i = (int)blockIdx.y;
    uint32_t bitmask = 1u << atom_i;
    int32_t k = (int32_t)(blockIdx.x * blockDim.x + tid);
    int32_t stride = (int32_t)(gridDim.x * blockDim.x);
    double acc = 0.0;
    for (; k < D; k += stride) {
        if ((masks[k] & bitmask) != 0u) {
            acc += d_gk[k];
        }
    }
    sh[tid] = acc;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) sh[tid] += sh[tid + off];
        __syncthreads();
    }
    if (tid == 0) {
        out_blocks[atom_i * (int)gridDim.x + (int)blockIdx.x] = sh[0];
    }
}

// ---------- C-ABI Kernel Launchers ----------

HIP_EXPORT void hip_launch_cheb_init(
    void* dst, void* w0, void* w1, const void* src,
    double c0_re, double c0_im, double c1_re, double c1_im,
    double inv_lam, const void* rowptr, const void* colval, int32_t D)
{
    int blocks = calc_blocks(D);
    hipLaunchKernelGGL(cheb_init_kernel, dim3(blocks), dim3(256), 0, 0,
        (c64*)dst, (c64*)w0, (c64*)w1, (const c64*)src,
        c0_re, c0_im, c1_re, c1_im, inv_lam,
        (const int64_t*)rowptr, (const int32_t*)colval, D);
}

HIP_EXPORT void hip_launch_cheb_step(
    void* dst, void* w2, const void* w1, const void* w0,
    double cp_re, double cp_im, double two_inv_lam,
    const void* rowptr, const void* colval, int32_t D)
{
    int blocks = calc_blocks(D);
    hipLaunchKernelGGL(cheb_step_kernel, dim3(blocks), dim3(256), 0, 0,
        (c64*)dst, (c64*)w2, (const c64*)w1, (const c64*)w0,
        cp_re, cp_im, two_inv_lam,
        (const int64_t*)rowptr, (const int32_t*)colval, D);
}

HIP_EXPORT void hip_launch_scale_vec(
    void* dst, const void* src, double c_re, double c_im, int32_t D)
{
    int blocks = calc_blocks(D);
    hipLaunchKernelGGL(scale_vec_kernel, dim3(blocks), dim3(256), 0, 0,
        (c64*)dst, (const c64*)src, c_re, c_im, D);
}

HIP_EXPORT void hip_launch_diag_half_damped(
    void* psi, const void* masks, const void* Vd, const void* Wd,
    double delta_base, double e_shift, double half_dt,
    const void* l0, const void* l1, const void* l2, const void* l3,
    const void* damp_lut, int32_t D)
{
    int blocks = calc_blocks(D);
    hipLaunchKernelGGL(apply_diag_half_damped_kernel, dim3(blocks), dim3(256), 0, 0,
        (c64*)psi, (const uint32_t*)masks, (const double*)Vd, (const double*)Wd,
        delta_base, e_shift, half_dt,
        (const double*)l0, (const double*)l1, (const double*)l2, (const double*)l3,
        (const double*)damp_lut, D);
}

HIP_EXPORT void hip_launch_diag_half_damped_out(
    void* dst, const void* src, const void* masks, const void* Vd, const void* Wd,
    double delta_base, double e_shift, double half_dt,
    const void* l0, const void* l1, const void* l2, const void* l3,
    const void* damp_lut, int32_t D)
{
    int blocks = calc_blocks(D);
    hipLaunchKernelGGL(apply_diag_half_damped_out_kernel, dim3(blocks), dim3(256), 0, 0,
        (c64*)dst, (const c64*)src, (const uint32_t*)masks,
        (const double*)Vd, (const double*)Wd,
        delta_base, e_shift, half_dt,
        (const double*)l0, (const double*)l1, (const double*)l2, (const double*)l3,
        (const double*)damp_lut, D);
}

HIP_EXPORT void hip_launch_reduce_norm2_and_nr(
    void* out_n, void* out_r, const void* psi, const void* masks,
    int32_t D, int32_t nblocks)
{
    hipLaunchKernelGGL(reduce_norm2_and_nr_kernel, dim3(nblocks), dim3(256), 0, 0,
        (double*)out_n, (double*)out_r, (const c64*)psi, (const uint32_t*)masks, D);
}

HIP_EXPORT void hip_launch_reduce_norm2_and_w(
    void* out_n, void* out_w, const void* psi, const void* Wd_int,
    int32_t D, int32_t nblocks)
{
    hipLaunchKernelGGL(reduce_norm2_and_w_kernel, dim3(nblocks), dim3(256), 0, 0,
        (double*)out_n, (double*)out_w, (const c64*)psi, (const int32_t*)Wd_int, D);
}

HIP_EXPORT void hip_launch_reduce_norm2(
    void* out_n, const void* psi, int32_t D, int32_t nblocks)
{
    hipLaunchKernelGGL(reduce_norm2_kernel, dim3(nblocks), dim3(256), 0, 0,
        (double*)out_n, (const c64*)psi, D);
}

HIP_EXPORT void hip_launch_reduce_occ_weights(
    void* out_blocks, const void* psi, const void* masks,
    int32_t D, int32_t nblocks_occ, int32_t n_atoms)
{
    hipLaunchKernelGGL(reduce_occ_weights_kernel, dim3(nblocks_occ, n_atoms), dim3(256), 0, 0,
        (double*)out_blocks, (const c64*)psi, (const uint32_t*)masks, D);
}

HIP_EXPORT void hip_launch_normalize_psi(void* psi, double inv_nrm, int32_t D) {
    int blocks = calc_blocks(D);
    hipLaunchKernelGGL(normalize_psi_kernel, dim3(blocks), dim3(256), 0, 0,
        (c64*)psi, inv_nrm, D);
}

HIP_EXPORT void hip_launch_apply_dephasing(
    void* psi, const void* masks, uint32_t bitmask, int32_t D)
{
    int blocks = calc_blocks(D);
    hipLaunchKernelGGL(apply_dephasing_kernel, dim3(blocks), dim3(256), 0, 0,
        (c64*)psi, (const uint32_t*)masks, bitmask, D);
}

HIP_EXPORT void hip_launch_apply_recycle(
    void* buf, const void* psi, const void* masks,
    const void* rowptr, const void* colval, uint32_t bitmask, int32_t D)
{
    int blocks = calc_blocks(D);
    hipLaunchKernelGGL(apply_recycle_kernel, dim3(blocks), dim3(256), 0, 0,
        (c64*)buf, (const c64*)psi, (const uint32_t*)masks,
        (const int64_t*)rowptr, (const int32_t*)colval, bitmask, D);
}

HIP_EXPORT void hip_launch_diag_half_unitary_out(
    void* dst, const void* src, const void* masks, const void* Vd, const void* Wd,
    double delta_base, double e_shift, double sgn_half_dt,
    const void* l0, const void* l1, const void* l2, const void* l3, int32_t D)
{
    int blocks = calc_blocks(D);
    hipLaunchKernelGGL(apply_diag_half_unitary_out_kernel, dim3(blocks), dim3(256), 0, 0,
        (c64*)dst, (const c64*)src, (const uint32_t*)masks,
        (const double*)Vd, (const double*)Wd,
        delta_base, e_shift, sgn_half_dt,
        (const double*)l0, (const double*)l1, (const double*)l2, (const double*)l3, D);
}

HIP_EXPORT void hip_launch_init_chi(
    void* chi, const void* psi, const void* Wd_int, int32_t D)
{
    int blocks = calc_blocks(D);
    hipLaunchKernelGGL(init_chi_kernel, dim3(blocks), dim3(256), 0, 0,
        (c64*)chi, (const c64*)psi, (const int32_t*)Wd_int, D);
}

HIP_EXPORT void hip_launch_accum_gk_and_step_chi(
    void* chi, void* d_gk, const void* state, const void* masks,
    const void* Vd, const void* Wd, double delta_base, double e_shift, double dt,
    const void* l0, const void* l1, const void* l2, const void* l3, int32_t D)
{
    int blocks = calc_blocks(D);
    hipLaunchKernelGGL(accum_gk_and_step_chi_kernel, dim3(blocks), dim3(256), 0, 0,
        (c64*)chi, (double*)d_gk, (const c64*)state, (const uint32_t*)masks,
        (const double*)Vd, (const double*)Wd, delta_base, e_shift, dt,
        (const double*)l0, (const double*)l1, (const double*)l2, (const double*)l3, D);
}

HIP_EXPORT void hip_launch_reduce_atom_grad(
    void* out_blocks, const void* d_gk, const void* masks,
    int32_t D, int32_t nblocks_occ, int32_t n_atoms)
{
    hipLaunchKernelGGL(reduce_atom_grad_kernel, dim3(nblocks_occ, n_atoms), dim3(256), 0, 0,
        (double*)out_blocks, (const double*)d_gk, (const uint32_t*)masks, D);
}
