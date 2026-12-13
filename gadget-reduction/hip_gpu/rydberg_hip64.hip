// =============================================================================
// hip_gpu/rydberg_hip64.hip
//
// 64-atom-capable (uint64_t bitmask, 8x256 LUT) Native Windows ROCm/HIP C-ABI
// shared library (librydberg_hip64.dll) for large-scale Rydberg simulations
// (n = 33..64 atoms, D up to several million basis states on RX 9070 XT 16GB).
// =============================================================================

#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>

#if defined(_WIN32) && !defined(__HIP_DEVICE_COMPILE__)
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
    return b > 8192 ? 8192 : (b < 1 ? 1 : b);
}

__device__ __forceinline__ double eval_lut8(const double* __restrict__ luts, uint64_t m) {
    return luts[       (m       & 0xffULL)]
         + luts[ 256 + ((m >>  8) & 0xffULL)]
         + luts[ 512 + ((m >> 16) & 0xffULL)]
         + luts[ 768 + ((m >> 24) & 0xffULL)]
         + luts[1024 + ((m >> 32) & 0xffULL)]
         + luts[1280 + ((m >> 40) & 0xffULL)]
         + luts[1536 + ((m >> 48) & 0xffULL)]
         + luts[1792 + ((m >> 56) & 0xffULL)];
}

// ---------- Memory & Device C ABI ----------

HIP_EXPORT int32_t hip64_device_name(char* buf, int32_t buflen) {
    hipDeviceProp_t prop;
    hipError_t err = hipGetDeviceProperties(&prop, 0);
    if (err != hipSuccess) return (int32_t)err;
    snprintf(buf, (size_t)buflen, "%s (%s)", prop.name, prop.gcnArchName);
    return 0;
}

HIP_EXPORT void* hip64_malloc(int64_t bytes) {
    void* ptr = nullptr;
    if (hipMalloc(&ptr, (size_t)bytes) != hipSuccess) return nullptr;
    return ptr;
}
HIP_EXPORT int32_t hip64_free(void* ptr) { return ptr ? (int32_t)hipFree(ptr) : 0; }
HIP_EXPORT int32_t hip64_memcpy_h2d(void* dst, const void* src, int64_t bytes) {
    return (int32_t)hipMemcpy(dst, src, (size_t)bytes, hipMemcpyHostToDevice);
}
HIP_EXPORT int32_t hip64_memcpy_d2h(void* dst, const void* src, int64_t bytes) {
    return (int32_t)hipMemcpy(dst, src, (size_t)bytes, hipMemcpyDeviceToHost);
}
HIP_EXPORT int32_t hip64_memcpy_d2d(void* dst, const void* src, int64_t bytes) {
    return (int32_t)hipMemcpy(dst, src, (size_t)bytes, hipMemcpyDeviceToDevice);
}
HIP_EXPORT int32_t hip64_memset_zero(void* dst, int64_t bytes) {
    return (int32_t)hipMemset(dst, 0, (size_t)bytes);
}
HIP_EXPORT int32_t hip64_sync() { return (int32_t)hipDeviceSynchronize(); }
HIP_EXPORT int32_t hip64_set_unit_state(void* d_psi, int32_t D) {
    hipError_t err = hipMemset(d_psi, 0, (size_t)D * sizeof(c64));
    if (err != hipSuccess) return (int32_t)err;
    c64 one = {1.0, 0.0};
    return (int32_t)hipMemcpy(d_psi, &one, sizeof(c64), hipMemcpyHostToDevice);
}
HIP_EXPORT int32_t hip64_sum_abs2_indices(const void* d_psi_v, const int32_t* h_idx_1based,
                                          int32_t n_idx, double* out_sum) {
    const c64* d_psi = (const c64*)d_psi_v;
    double acc = 0.0;
    for (int32_t i = 0; i < n_idx; ++i) {
        c64 z = {0.0, 0.0};
        hipError_t err = hipMemcpy(&z, d_psi + (h_idx_1based[i] - 1), sizeof(c64), hipMemcpyDeviceToHost);
        if (err != hipSuccess) return (int32_t)err;
        acc += z.re * z.re + z.im * z.im;
    }
    *out_sum = acc;
    return 0;
}

// ---------- Kernels (64-bit masks) ----------

__global__ void cheb_init64_k(c64* __restrict__ dst, c64* __restrict__ w0, c64* __restrict__ w1,
                              const c64* __restrict__ src, double c0r, double c0i, double c1r, double c1i,
                              double inv_lam, const int64_t* __restrict__ rowptr,
                              const int32_t* __restrict__ colval, int32_t D) {
    int32_t k = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    int32_t st = (int32_t)(gridDim.x * blockDim.x);
    for (; k < D; k += st) {
        c64 s0 = src[k]; w0[k] = s0;
        double ar = 0.0, ai = 0.0;
        int64_t p1 = rowptr[k] - 1, p2 = rowptr[k + 1] - 1;
        for (int64_t p = p1; p < p2; ++p) { c64 v = src[colval[p] - 1]; ar += v.re; ai += v.im; }
        double t1r = inv_lam * ar, t1i = inv_lam * ai;
        w1[k] = {t1r, t1i};
        dst[k] = {(c0r*s0.re - c0i*s0.im) + (c1r*t1r - c1i*t1i),
                  (c0r*s0.im + c0i*s0.re) + (c1r*t1i + c1i*t1r)};
    }
}

__global__ void cheb_step64_k(c64* __restrict__ dst, c64* __restrict__ w2,
                              const c64* __restrict__ w1, const c64* __restrict__ w0,
                              double cpr, double cpi, double two_inv_lam,
                              const int64_t* __restrict__ rowptr, const int32_t* __restrict__ colval, int32_t D) {
    int32_t k = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    int32_t st = (int32_t)(gridDim.x * blockDim.x);
    for (; k < D; k += st) {
        double ar = 0.0, ai = 0.0;
        int64_t p1 = rowptr[k] - 1, p2 = rowptr[k + 1] - 1;
        for (int64_t p = p1; p < p2; ++p) { c64 v = w1[colval[p] - 1]; ar += v.re; ai += v.im; }
        c64 o0 = w0[k];
        double t2r = two_inv_lam * ar - o0.re, t2i = two_inv_lam * ai - o0.im;
        w2[k] = {t2r, t2i};
        c64 d = dst[k];
        d.re += cpr * t2r - cpi * t2i; d.im += cpr * t2i + cpi * t2r;
        dst[k] = d;
    }
}

__global__ void scale_vec64_k(c64* __restrict__ dst, const c64* __restrict__ src, double cr, double ci, int32_t D) {
    int32_t k = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    int32_t st = (int32_t)(gridDim.x * blockDim.x);
    for (; k < D; k += st) { c64 s = src[k]; dst[k] = {cr*s.re - ci*s.im, cr*s.im + ci*s.re}; }
}

__global__ void diag_damped64_k(c64* __restrict__ psi, const uint64_t* __restrict__ masks,
                                const double* __restrict__ Vd, const double* __restrict__ Wd,
                                double db, double es, double half_dt,
                                const double* __restrict__ luts, const double* __restrict__ damp_lut, int32_t D) {
    int32_t k = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    int32_t st = (int32_t)(gridDim.x * blockDim.x);
    for (; k < D; k += st) {
        uint64_t m = masks[k];
        double E = Vd[k] - db * Wd[k] - eval_lut8(luts, m) - es;
        double s, c; sincos(-half_dt * E, &s, &c);
        double d = damp_lut[__popcll(m)];
        double fr = d * c, fi = d * s;
        c64 z = psi[k];
        psi[k] = {z.re*fr - z.im*fi, z.re*fi + z.im*fr};
    }
}

__global__ void diag_damped_out64_k(c64* __restrict__ dst, const c64* __restrict__ src,
                                    const uint64_t* __restrict__ masks,
                                    const double* __restrict__ Vd, const double* __restrict__ Wd,
                                    double db, double es, double half_dt,
                                    const double* __restrict__ luts, const double* __restrict__ damp_lut, int32_t D) {
    int32_t k = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    int32_t st = (int32_t)(gridDim.x * blockDim.x);
    for (; k < D; k += st) {
        uint64_t m = masks[k];
        double E = Vd[k] - db * Wd[k] - eval_lut8(luts, m) - es;
        double s, c; sincos(-half_dt * E, &s, &c);
        double d = damp_lut[__popcll(m)];
        double fr = d * c, fi = d * s;
        c64 z = src[k];
        dst[k] = {z.re*fr - z.im*fi, z.re*fi + z.im*fr};
    }
}

__global__ void diag_unitary_out64_k(c64* __restrict__ dst, const c64* __restrict__ src,
                                     const uint64_t* __restrict__ masks,
                                     const double* __restrict__ Vd, const double* __restrict__ Wd,
                                     double db, double es, double sgn_half_dt,
                                     const double* __restrict__ luts, int32_t D) {
    int32_t k = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    int32_t st = (int32_t)(gridDim.x * blockDim.x);
    for (; k < D; k += st) {
        uint64_t m = masks[k];
        double E = Vd[k] - db * Wd[k] - eval_lut8(luts, m) - es;
        double s, c; sincos(sgn_half_dt * E, &s, &c);
        c64 z = src[k];
        dst[k] = {z.re*c - z.im*s, z.re*s + z.im*c};
    }
}

__global__ void init_chi64_k(c64* __restrict__ chi, const c64* __restrict__ psi,
                             const int32_t* __restrict__ Wd_int, int32_t D) {
    int32_t k = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    int32_t st = (int32_t)(gridDim.x * blockDim.x);
    for (; k < D; k += st) { double w = (double)Wd_int[k]; c64 z = psi[k]; chi[k] = {w*z.re, w*z.im}; }
}

__global__ void accum_gk_chi64_k(c64* __restrict__ chi, double* __restrict__ d_gk,
                                 const c64* __restrict__ state, const uint64_t* __restrict__ masks,
                                 const double* __restrict__ Vd, const double* __restrict__ Wd,
                                 double db, double es, double dt, const double* __restrict__ luts, int32_t D) {
    int32_t k = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    int32_t st = (int32_t)(gridDim.x * blockDim.x);
    double hdt = 0.5 * dt;
    for (; k < D; k += st) {
        uint64_t m = masks[k];
        c64 ck = chi[k], sk = state[k];
        d_gk[k] = dt * (ck.re * sk.im - ck.im * sk.re);
        double E = Vd[k] - db * Wd[k] - eval_lut8(luts, m) - es;
        double s, c; sincos(hdt * E, &s, &c);
        chi[k] = {ck.re*c - ck.im*s, ck.re*s + ck.im*c};
    }
}

__global__ void red_norm2_nr64_k(double* __restrict__ out_n, double* __restrict__ out_r,
                                 const c64* __restrict__ psi, const uint64_t* __restrict__ masks, int32_t D) {
    __shared__ double sh_n[256], sh_r[256];
    int tid = (int)threadIdx.x;
    int32_t k = (int32_t)(blockIdx.x * blockDim.x + tid);
    int32_t st = (int32_t)(gridDim.x * blockDim.x);
    double ln = 0.0, lr = 0.0;
    for (; k < D; k += st) {
        c64 z = psi[k]; double pk = z.re*z.re + z.im*z.im;
        ln += pk; lr += (double)__popcll(masks[k]) * pk;
    }
    sh_n[tid] = ln; sh_r[tid] = lr; __syncthreads();
    for (int o = 128; o > 0; o >>= 1) { if (tid < o) { sh_n[tid] += sh_n[tid+o]; sh_r[tid] += sh_r[tid+o]; } __syncthreads(); }
    if (tid == 0) { out_n[blockIdx.x] = sh_n[0]; out_r[blockIdx.x] = sh_r[0]; }
}

__global__ void red_norm2_w64_k(double* __restrict__ out_n, double* __restrict__ out_w,
                                const c64* __restrict__ psi, const int32_t* __restrict__ Wd_int, int32_t D) {
    __shared__ double sh_n[256], sh_w[256];
    int tid = (int)threadIdx.x;
    int32_t k = (int32_t)(blockIdx.x * blockDim.x + tid);
    int32_t st = (int32_t)(gridDim.x * blockDim.x);
    double ln = 0.0, lw = 0.0;
    for (; k < D; k += st) {
        c64 z = psi[k]; double pk = z.re*z.re + z.im*z.im;
        ln += pk; lw += (double)Wd_int[k] * pk;
    }
    sh_n[tid] = ln; sh_w[tid] = lw; __syncthreads();
    for (int o = 128; o > 0; o >>= 1) { if (tid < o) { sh_n[tid] += sh_n[tid+o]; sh_w[tid] += sh_w[tid+o]; } __syncthreads(); }
    if (tid == 0) { out_n[blockIdx.x] = sh_n[0]; out_w[blockIdx.x] = sh_w[0]; }
}

__global__ void red_norm264_k(double* __restrict__ out_n, const c64* __restrict__ psi, int32_t D) {
    __shared__ double sh_n[256];
    int tid = (int)threadIdx.x;
    int32_t k = (int32_t)(blockIdx.x * blockDim.x + tid);
    int32_t st = (int32_t)(gridDim.x * blockDim.x);
    double ln = 0.0;
    for (; k < D; k += st) { c64 z = psi[k]; ln += z.re*z.re + z.im*z.im; }
    sh_n[tid] = ln; __syncthreads();
    for (int o = 128; o > 0; o >>= 1) { if (tid < o) sh_n[tid] += sh_n[tid+o]; __syncthreads(); }
    if (tid == 0) out_n[blockIdx.x] = sh_n[0];
}

__global__ void red_occ64_k(double* __restrict__ out_blocks, const c64* __restrict__ psi,
                            const uint64_t* __restrict__ masks, int32_t D) {
    __shared__ double sh[256];
    int tid = (int)threadIdx.x, atom_i = (int)blockIdx.y;
    uint64_t bm = 1ULL << atom_i;
    int32_t k = (int32_t)(blockIdx.x * blockDim.x + tid);
    int32_t st = (int32_t)(gridDim.x * blockDim.x);
    double acc = 0.0;
    for (; k < D; k += st) { if ((masks[k] & bm) != 0ULL) { c64 z = psi[k]; acc += z.re*z.re + z.im*z.im; } }
    sh[tid] = acc; __syncthreads();
    for (int o = 128; o > 0; o >>= 1) { if (tid < o) sh[tid] += sh[tid+o]; __syncthreads(); }
    if (tid == 0) out_blocks[atom_i * (int)gridDim.x + (int)blockIdx.x] = sh[0];
}

__global__ void red_grad64_k(double* __restrict__ out_blocks, const double* __restrict__ d_gk,
                             const uint64_t* __restrict__ masks, int32_t D) {
    __shared__ double sh[256];
    int tid = (int)threadIdx.x, atom_i = (int)blockIdx.y;
    uint64_t bm = 1ULL << atom_i;
    int32_t k = (int32_t)(blockIdx.x * blockDim.x + tid);
    int32_t st = (int32_t)(gridDim.x * blockDim.x);
    double acc = 0.0;
    for (; k < D; k += st) { if ((masks[k] & bm) != 0ULL) acc += d_gk[k]; }
    sh[tid] = acc; __syncthreads();
    for (int o = 128; o > 0; o >>= 1) { if (tid < o) sh[tid] += sh[tid+o]; __syncthreads(); }
    if (tid == 0) out_blocks[atom_i * (int)gridDim.x + (int)blockIdx.x] = sh[0];
}

__global__ void norm_psi64_k(c64* __restrict__ psi, double inv_nrm, int32_t D) {
    int32_t k = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    int32_t st = (int32_t)(gridDim.x * blockDim.x);
    for (; k < D; k += st) { c64 z = psi[k]; psi[k] = {z.re*inv_nrm, z.im*inv_nrm}; }
}

__global__ void deph64_k(c64* __restrict__ psi, const uint64_t* __restrict__ masks, uint64_t bm, int32_t D) {
    int32_t k = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    int32_t st = (int32_t)(gridDim.x * blockDim.x);
    for (; k < D; k += st) { if ((masks[k] & bm) == 0ULL) psi[k] = {0.0, 0.0}; }
}

__global__ void recycle64_k(c64* __restrict__ buf, const c64* __restrict__ psi,
                            const uint64_t* __restrict__ masks, const int64_t* __restrict__ rowptr,
                            const int32_t* __restrict__ colval, uint64_t bm, int32_t D) {
    int32_t k = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    int32_t st = (int32_t)(gridDim.x * blockDim.x);
    for (; k < D; k += st) {
        uint64_t c = masks[k];
        if ((c & bm) != 0ULL) {
            uint64_t tgt = c ^ bm;
            int64_t p1 = rowptr[k] - 1, p2 = rowptr[k + 1] - 1;
            for (int64_t p = p1; p < p2; ++p) {
                int32_t j = colval[p] - 1;
                if (masks[j] == tgt) { buf[j] = psi[k]; break; }
            }
        }
    }
}

// ---------- C-ABI Launchers ----------

HIP_EXPORT void hip64_cheb_init(void* dst, void* w0, void* w1, const void* src,
    double c0r, double c0i, double c1r, double c1i, double inv_lam,
    const void* rowptr, const void* colval, int32_t D) {
    hipLaunchKernelGGL(cheb_init64_k, dim3(calc_blocks(D)), dim3(256), 0, 0,
        (c64*)dst, (c64*)w0, (c64*)w1, (const c64*)src, c0r, c0i, c1r, c1i, inv_lam,
        (const int64_t*)rowptr, (const int32_t*)colval, D);
}
HIP_EXPORT void hip64_cheb_step(void* dst, void* w2, const void* w1, const void* w0,
    double cpr, double cpi, double two_inv_lam, const void* rowptr, const void* colval, int32_t D) {
    hipLaunchKernelGGL(cheb_step64_k, dim3(calc_blocks(D)), dim3(256), 0, 0,
        (c64*)dst, (c64*)w2, (const c64*)w1, (const c64*)w0, cpr, cpi, two_inv_lam,
        (const int64_t*)rowptr, (const int32_t*)colval, D);
}
HIP_EXPORT void hip64_scale_vec(void* dst, const void* src, double cr, double ci, int32_t D) {
    hipLaunchKernelGGL(scale_vec64_k, dim3(calc_blocks(D)), dim3(256), 0, 0, (c64*)dst, (const c64*)src, cr, ci, D);
}
HIP_EXPORT void hip64_diag_damped(void* psi, const void* masks, const void* Vd, const void* Wd,
    double db, double es, double hdt, const void* luts, const void* damp_lut, int32_t D) {
    hipLaunchKernelGGL(diag_damped64_k, dim3(calc_blocks(D)), dim3(256), 0, 0,
        (c64*)psi, (const uint64_t*)masks, (const double*)Vd, (const double*)Wd, db, es, hdt,
        (const double*)luts, (const double*)damp_lut, D);
}
HIP_EXPORT void hip64_diag_damped_out(void* dst, const void* src, const void* masks, const void* Vd, const void* Wd,
    double db, double es, double hdt, const void* luts, const void* damp_lut, int32_t D) {
    hipLaunchKernelGGL(diag_damped_out64_k, dim3(calc_blocks(D)), dim3(256), 0, 0,
        (c64*)dst, (const c64*)src, (const uint64_t*)masks, (const double*)Vd, (const double*)Wd, db, es, hdt,
        (const double*)luts, (const double*)damp_lut, D);
}
HIP_EXPORT void hip64_diag_unitary_out(void* dst, const void* src, const void* masks, const void* Vd, const void* Wd,
    double db, double es, double sgn_hdt, const void* luts, int32_t D) {
    hipLaunchKernelGGL(diag_unitary_out64_k, dim3(calc_blocks(D)), dim3(256), 0, 0,
        (c64*)dst, (const c64*)src, (const uint64_t*)masks, (const double*)Vd, (const double*)Wd, db, es, sgn_hdt,
        (const double*)luts, D);
}
HIP_EXPORT void hip64_init_chi(void* chi, const void* psi, const void* Wd_int, int32_t D) {
    hipLaunchKernelGGL(init_chi64_k, dim3(calc_blocks(D)), dim3(256), 0, 0, (c64*)chi, (const c64*)psi, (const int32_t*)Wd_int, D);
}
HIP_EXPORT void hip64_accum_gk_chi(void* chi, void* d_gk, const void* state, const void* masks,
    const void* Vd, const void* Wd, double db, double es, double dt, const void* luts, int32_t D) {
    hipLaunchKernelGGL(accum_gk_chi64_k, dim3(calc_blocks(D)), dim3(256), 0, 0,
        (c64*)chi, (double*)d_gk, (const c64*)state, (const uint64_t*)masks, (const double*)Vd, (const double*)Wd,
        db, es, dt, (const double*)luts, D);
}
HIP_EXPORT void hip64_red_norm2_nr(void* out_n, void* out_r, const void* psi, const void* masks, int32_t D, int32_t nb) {
    hipLaunchKernelGGL(red_norm2_nr64_k, dim3(nb), dim3(256), 0, 0, (double*)out_n, (double*)out_r, (const c64*)psi, (const uint64_t*)masks, D);
}
HIP_EXPORT void hip64_red_norm2_w(void* out_n, void* out_w, const void* psi, const void* Wd_int, int32_t D, int32_t nb) {
    hipLaunchKernelGGL(red_norm2_w64_k, dim3(nb), dim3(256), 0, 0, (double*)out_n, (double*)out_w, (const c64*)psi, (const int32_t*)Wd_int, D);
}
HIP_EXPORT void hip64_red_norm2(void* out_n, const void* psi, int32_t D, int32_t nb) {
    hipLaunchKernelGGL(red_norm264_k, dim3(nb), dim3(256), 0, 0, (double*)out_n, (const c64*)psi, D);
}
HIP_EXPORT void hip64_red_occ(void* out_b, const void* psi, const void* masks, int32_t D, int32_t nb_occ, int32_t n_atoms) {
    hipLaunchKernelGGL(red_occ64_k, dim3(nb_occ, n_atoms), dim3(256), 0, 0, (double*)out_b, (const c64*)psi, (const uint64_t*)masks, D);
}
HIP_EXPORT void hip64_red_grad(void* out_b, const void* d_gk, const void* masks, int32_t D, int32_t nb_occ, int32_t n_atoms) {
    hipLaunchKernelGGL(red_grad64_k, dim3(nb_occ, n_atoms), dim3(256), 0, 0, (double*)out_b, (const double*)d_gk, (const uint64_t*)masks, D);
}
HIP_EXPORT void hip64_norm_psi(void* psi, double inv_nrm, int32_t D) {
    hipLaunchKernelGGL(norm_psi64_k, dim3(calc_blocks(D)), dim3(256), 0, 0, (c64*)psi, inv_nrm, D);
}
HIP_EXPORT void hip64_deph(void* psi, const void* masks, uint64_t bm, int32_t D) {
    hipLaunchKernelGGL(deph64_k, dim3(calc_blocks(D)), dim3(256), 0, 0, (c64*)psi, (const uint64_t*)masks, bm, D);
}
HIP_EXPORT void hip64_recycle(void* buf, const void* psi, const void* masks, const void* rowptr, const void* colval, uint64_t bm, int32_t D) {
    hipLaunchKernelGGL(recycle64_k, dim3(calc_blocks(D)), dim3(256), 0, 0,
        (c64*)buf, (const c64*)psi, (const uint64_t*)masks, (const int64_t*)rowptr, (const int32_t*)colval, bm, D);
}
