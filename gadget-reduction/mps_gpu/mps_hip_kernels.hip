// =============================================================================
// gadget-reduction/mps_gpu/mps_hip_kernels.hip
//
// Native ROCm 6.4 HIP + rocBLAS + rocSOLVER GPU-resident MPS engine
// for non-UDG Rydberg ancilla pulse shaping (v2_exact multi-channel regime).
//
// Tensor storage convention (column-major, matching Julia & rocBLAS/rocSOLVER):
//   Site tensor A[k] has shape (dL_k, 2, dR_k):
//     index(a, s, b) = a + dL_k * (s + 2 * b),  0 <= a < dL_k, s in {0,1}, 0 <= b < dR_k
//   Left-grouped view  (2*dL_k, dR_k): exact same contiguous layout (zero copy).
//   Right-grouped view (dL_k, 2*dR_k): exact same contiguous layout (zero copy).
//
// Key features:
//   - Zero host-device MPS tensor transfers during full time evolution
//   - Per-site 2x2 unitaries U_i (supports arbitrary multi-channel local detuning)
//   - Exact bond-dimension-2 diagonal Phase-Star MPO expansion on [center, far]
//     with ZERO GEMMs + in-VRAM QR canonicalization + thin-SVD truncation
//   - Exact per-site 2x2 transition matrices M_i = <chi | open_i | psi> for
//     multi-channel MPS-GRAPE analytic adjoint gradients
//   - Preallocated GPU workspace (zero hipMalloc/hipFree inside evolution loops)
// =============================================================================

#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <rocsolver/rocsolver.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifdef _WIN32
#define MPS_EXPORT extern "C" __declspec(dllexport)
#else
#define MPS_EXPORT extern "C" __attribute__((visibility("default")))
#endif

using z64 = rocblas_double_complex;

static inline z64 z_make(double r, double i) {
    return rocblas_double_complex(r, i);
}
__device__ __forceinline__ z64 dz_mul(z64 a, z64 b) {
    return a * b;
}
__device__ __forceinline__ z64 dz_add(z64 a, z64 b) {
    return a + b;
}
__device__ __forceinline__ z64 dz_conj(z64 a) {
    return rocblas_double_complex(a.real(), -a.imag());
}

// =============================================================================
// Device Kernels
// =============================================================================

__global__ void k_apply_local_u(
    z64* __restrict__ A,
    int dL, int dR,
    z64 u00, z64 u01, z64 u10, z64 u11
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = dL * dR;
    if (idx >= total) return;
    int a = idx % dL;
    int b = idx / dL;
    int idx0 = a + dL * (0 + 2 * b);
    int idx1 = a + dL * (1 + 2 * b);
    z64 v0 = A[idx0];
    z64 v1 = A[idx1];
    A[idx0] = dz_add(dz_mul(u00, v0), dz_mul(u01, v1));
    A[idx1] = dz_add(dz_mul(u10, v0), dz_mul(u11, v1));
}

// Expand site k == center: (dL, 2, dR) -> (dL, 2, 2*dR)
//   b_new = 2*b + 0 receives s == 0; b_new = 2*b + 1 receives s == 1.
__global__ void k_expand_star_center(
    const z64* __restrict__ src,
    z64* __restrict__ dst,
    int dL, int dR
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = dL * 2 * (2 * dR);
    if (idx >= total) return;
    int a = idx % dL;
    int tmp = idx / dL;
    int s = tmp % 2;
    int bnew = tmp / 2;
    int p = bnew & 1;
    int b = bnew >> 1;
    if (p == s) {
        dst[idx] = src[a + dL * (s + 2 * b)];
    } else {
        dst[idx] = rocblas_double_complex{0.0, 0.0};
    }
}

// Expand site center < k < far: (dL, 2, dR) -> (2*dL, 2, 2*dR)
//   Branch 0 (2a, s, 2b) gets A(a, s, b).
//   Branch 1 (2a+1, s, 2b+1) gets (s==1 ? phase : 1) * A(a, s, b).
__global__ void k_expand_star_mid(
    const z64* __restrict__ src,
    z64* __restrict__ dst,
    int dL, int dR,
    z64 phase
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int dL2 = 2 * dL;
    int dR2 = 2 * dR;
    int total = dL2 * 2 * dR2;
    if (idx >= total) return;
    int anew = idx % dL2;
    int tmp = idx / dL2;
    int s = tmp % 2;
    int bnew = tmp / 2;
    int pa = anew & 1;
    int pb = bnew & 1;
    if (pa != pb) {
        dst[idx] = rocblas_double_complex{0.0, 0.0};
        return;
    }
    int a = anew >> 1;
    int b = bnew >> 1;
    z64 v = src[a + dL * (s + 2 * b)];
    if (pa == 1 && s == 1) {
        dst[idx] = dz_mul(phase, v);
    } else {
        dst[idx] = v;
    }
}

// Expand site k == far: (dL, 2, dR) -> (2*dL, 2, dR)
//   Branch 0 (2a, s, b) gets A(a, s, b).
//   Branch 1 (2a+1, s, b) gets (s==1 ? phase : 1) * A(a, s, b).
__global__ void k_expand_star_far(
    const z64* __restrict__ src,
    z64* __restrict__ dst,
    int dL, int dR,
    z64 phase
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int dL2 = 2 * dL;
    int total = dL2 * 2 * dR;
    if (idx >= total) return;
    int anew = idx % dL2;
    int tmp = idx / dL2;
    int s = tmp % 2;
    int b = tmp / 2;
    int pa = anew & 1;
    int a = anew >> 1;
    z64 v = src[a + dL * (s + 2 * b)];
    if (pa == 1 && s == 1) {
        dst[idx] = dz_mul(phase, v);
    } else {
        dst[idx] = v;
    }
}

// Extract upper triangular/trapezoidal R (k x n) from A (m x n, lda=m), k = min(m,n)
__global__ void k_extract_upper_R(
    const z64* __restrict__ A, int lda,
    z64* __restrict__ R, int k, int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = k * n;
    if (idx >= total) return;
    int i = idx % k;
    int j = idx / k;
    R[idx] = (i <= j) ? A[i + lda * j] : rocblas_double_complex{0.0, 0.0};
}

// Extract lower triangular/trapezoidal L (m x k) from A (m x n, lda=m), k = min(m,n)
__global__ void k_extract_lower_L(
    const z64* __restrict__ A, int lda,
    z64* __restrict__ L, int m, int k
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = m * k;
    if (idx >= total) return;
    int i = idx % m;
    int j = idx / m;
    L[idx] = (i >= j) ? A[i + lda * j] : rocblas_double_complex{0.0, 0.0};
}

// Copy top rows (rows x cols) from src (lda_src x cols) to contiguous dst (rows x cols)
__global__ void k_copy_top_rows(
    const z64* __restrict__ src, int lda_src,
    z64* __restrict__ dst, int rows, int cols
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols;
    if (idx >= total) return;
    int i = idx % rows;
    int j = idx / rows;
    dst[idx] = src[i + lda_src * j];
}

// Scale columns of U (m x r, ldu=m) by real singular values S[0..r-1] into out (m x r)
__global__ void k_scale_cols_real(
    const z64* __restrict__ U, int ldu,
    const double* __restrict__ S,
    z64* __restrict__ out, int m, int r
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = m * r;
    if (idx >= total) return;
    int i = idx % m;
    int j = idx / m;
    double sj = S[j];
    z64 v = U[i + ldu * j];
    out[idx] = rocblas_double_complex(v.real() * sj, v.imag() * sj);
}

// Scale entire buffer by real scalar alpha
__global__ void k_scale_real(z64* __restrict__ A, int total, double alpha) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    z64 v = A[idx];
    A[idx] = rocblas_double_complex(v.real() * alpha, v.imag() * alpha);
}

// Build slice A_s (dL x dR) for fixed physical s in {0,1}
__global__ void k_extract_phys_slice(
    const z64* __restrict__ A, int dL, int dR, int s,
    z64* __restrict__ out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = dL * dR;
    if (idx >= total) return;
    int a = idx % dL;
    int b = idx / dL;
    out[idx] = A[a + dL * (s + 2 * b)];
}

// Compute site-k squared norm for s=0 and s=1 when ortho center is at k (tiny reduction on host or atomic)
__global__ void k_site_probs(
    const z64* __restrict__ A, int dL, int dR,
    double* __restrict__ p01
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = dL * dR;
    double v0 = 0.0, v1 = 0.0;
    if (idx < total) {
        int a = idx % dL;
        int b = idx / dL;
        z64 z0 = A[a + dL * (0 + 2 * b)];
        z64 z1 = A[a + dL * (1 + 2 * b)];
        v0 = z0.real() * z0.real() + z0.imag() * z0.imag();
        v1 = z1.real() * z1.real() + z1.imag() * z1.imag();
    }
    __shared__ double s0[256];
    __shared__ double s1[256];
    int tid = threadIdx.x;
    s0[tid] = v0;
    s1[tid] = v1;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s0[tid] += s0[tid + stride];
            s1[tid] += s1[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(&p01[0], s0[0]);
        atomicAdd(&p01[1], s1[0]);
    }
}

// =============================================================================
// GPU-Resident MPS Context & Workspace
// =============================================================================

struct HipMPSContext {
    rocblas_handle blas = nullptr;
    int n = 0;
    int cap_chi = 0;           // Max expanded bond dim supported in workspace (e.g. 2*maxdim + margin)
    int ortho_pos = 0;         // Current orthogonality center (0-based), -1 if unknown

    std::vector<z64*> sites;   // Device buffers for site tensors A[0..n-1]
    std::vector<int> cap_elems;// Capacity (in z64 elements) of sites[k]
    std::vector<int> dL;       // Current left bond dim of site k
    std::vector<int> dR;       // Current right bond dim of site k

    // Reusable device workspaces (zero hipMalloc in hot loops!)
    z64* ws_A = nullptr;       // up to (2*cap_chi) * cap_chi
    z64* ws_B = nullptr;       // up to (2*cap_chi) * cap_chi
    z64* ws_U = nullptr;       // up to cap_chi * cap_chi
    z64* ws_Vh = nullptr;      // up to cap_chi * (2*cap_chi)
    z64* ws_tau = nullptr;     // up to 2*cap_chi
    double* ws_S = nullptr;    // up to 2*cap_chi
    double* ws_E = nullptr;    // up to 2*cap_chi
    double* ws_p01 = nullptr;  // 2 doubles
    rocblas_int* ws_info = nullptr;
    size_t ws_mat_elems = 0;

    // Host scratch for singular values
    std::vector<double> h_S;
};

static inline int grid_for(int n, int block = 256) {
    return (n + block - 1) / block;
}

static int ensure_site_capacity(HipMPSContext* ctx, int k, int need_elems) {
    if (ctx->cap_elems[k] >= need_elems) return 0;
    if (ctx->sites[k]) hipFree(ctx->sites[k]);
    int alloc_elems = std::max(need_elems, ctx->cap_elems[k] * 2);
    if (hipMalloc(&ctx->sites[k], (size_t)alloc_elems * sizeof(z64)) != hipSuccess) {
        ctx->sites[k] = nullptr;
        ctx->cap_elems[k] = 0;
        return -1;
    }
    ctx->cap_elems[k] = alloc_elems;
    return 0;
}

static int ensure_workspace(HipMPSContext* ctx, int need_cap_chi) {
    if (ctx->cap_chi >= need_cap_chi && ctx->ws_A != nullptr) return 0;
    int c = std::max(need_cap_chi, 64);
    if (ctx->ws_A) hipFree(ctx->ws_A);
    if (ctx->ws_B) hipFree(ctx->ws_B);
    if (ctx->ws_U) hipFree(ctx->ws_U);
    if (ctx->ws_Vh) hipFree(ctx->ws_Vh);
    if (ctx->ws_tau) hipFree(ctx->ws_tau);
    if (ctx->ws_S) hipFree(ctx->ws_S);
    if (ctx->ws_E) hipFree(ctx->ws_E);
    if (ctx->ws_p01) hipFree(ctx->ws_p01);
    if (ctx->ws_info) hipFree(ctx->ws_info);

    // Largest matrix: (2*c) x (2*c)
    size_t mat_elems = (size_t)(2 * c) * (size_t)(2 * c);
    if (hipMalloc(&ctx->ws_A, mat_elems * sizeof(z64)) != hipSuccess) return -1;
    if (hipMalloc(&ctx->ws_B, mat_elems * sizeof(z64)) != hipSuccess) return -2;
    if (hipMalloc(&ctx->ws_U, mat_elems * sizeof(z64)) != hipSuccess) return -3;
    if (hipMalloc(&ctx->ws_Vh, mat_elems * sizeof(z64)) != hipSuccess) return -4;
    if (hipMalloc(&ctx->ws_tau, (size_t)(2 * c) * sizeof(z64)) != hipSuccess) return -5;
    if (hipMalloc(&ctx->ws_S, (size_t)(2 * c) * sizeof(double)) != hipSuccess) return -6;
    if (hipMalloc(&ctx->ws_E, (size_t)(2 * c) * sizeof(double)) != hipSuccess) return -7;
    if (hipMalloc(&ctx->ws_p01, 2 * sizeof(double)) != hipSuccess) return -8;
    if (hipMalloc(&ctx->ws_info, sizeof(rocblas_int)) != hipSuccess) return -9;

    ctx->cap_chi = c;
    ctx->ws_mat_elems = mat_elems;
    ctx->h_S.resize(2 * c);
    return 0;
}

// Single-bond QR step moving orthogonality center from k to k+1
static int qr_step_right(HipMPSContext* ctx, int k) {
    int m = 2 * ctx->dL[k];
    int n = ctx->dR[k];
    int r = std::min(m, n);
    int n_next = 2 * ctx->dR[k + 1];

    if (ensure_workspace(ctx, std::max({ctx->dL[k], ctx->dR[k], ctx->dR[k + 1], r})) != 0) return -10;

    // Copy A[k] (m x n) into ws_A
    hipMemcpy(ctx->ws_A, ctx->sites[k], (size_t)m * (size_t)n * sizeof(z64), hipMemcpyDeviceToDevice);

    // QR factorization in-place on ws_A (m x n)
    if (rocsolver_zgeqrf(ctx->blas, m, n, ctx->ws_A, m, ctx->ws_tau) != rocblas_status_success) return -11;

    // Extract R (r x n) into ws_B
    hipLaunchKernelGGL(k_extract_upper_R, dim3(grid_for(r * n)), dim3(256), 0, 0,
                       ctx->ws_A, m, ctx->ws_B, r, n);

    // Form thin Q (m x r) in ws_A
    if (rocsolver_zungqr(ctx->blas, m, r, r, ctx->ws_A, m, ctx->ws_tau) != rocblas_status_success) return -12;

    // Store Q back into sites[k] as (dL[k], 2, r)
    if (ensure_site_capacity(ctx, k, m * r) != 0) return -13;
    hipMemcpy(ctx->sites[k], ctx->ws_A, (size_t)m * (size_t)r * sizeof(z64), hipMemcpyDeviceToDevice);
    ctx->dR[k] = r;

    // Contract ws_B (r x n) * sites[k+1] (n x n_next) -> ws_U (r x n_next)
    z64 one = z_make(1.0, 0.0), zero = z_make(0.0, 0.0);
    if (rocblas_zgemm(ctx->blas, rocblas_operation_none, rocblas_operation_none,
                      r, n_next, n,
                      &one, ctx->ws_B, r,
                      ctx->sites[k + 1], n,
                      &zero, ctx->ws_U, r) != rocblas_status_success) return -14;

    if (ensure_site_capacity(ctx, k + 1, r * n_next) != 0) return -15;
    hipMemcpy(ctx->sites[k + 1], ctx->ws_U, (size_t)r * (size_t)n_next * sizeof(z64), hipMemcpyDeviceToDevice);
    ctx->dL[k + 1] = r;
    return 0;
}

// Single-bond LQ step moving orthogonality center from k to k-1
static int lq_step_left(HipMPSContext* ctx, int k) {
    int m = ctx->dL[k];
    int n = 2 * ctx->dR[k];
    int r = std::min(m, n);
    int m_prev = 2 * ctx->dL[k - 1];

    if (ensure_workspace(ctx, std::max({ctx->dL[k], ctx->dR[k], ctx->dL[k - 1], r})) != 0) return -20;

    // Copy A[k] (m x n) into ws_A
    hipMemcpy(ctx->ws_A, ctx->sites[k], (size_t)m * (size_t)n * sizeof(z64), hipMemcpyDeviceToDevice);

    // LQ factorization in-place on ws_A (m x n)
    if (rocsolver_zgelqf(ctx->blas, m, n, ctx->ws_A, m, ctx->ws_tau) != rocblas_status_success) return -21;

    // Extract L (m x r) into ws_B
    hipLaunchKernelGGL(k_extract_lower_L, dim3(grid_for(m * r)), dim3(256), 0, 0,
                       ctx->ws_A, m, ctx->ws_B, m, r);

    // Copy top r rows of ws_A (m x n) into contiguous ws_Vh (r x n) and form thin Q (r x n)
    hipLaunchKernelGGL(k_copy_top_rows, dim3(grid_for(r * n)), dim3(256), 0, 0,
                       ctx->ws_A, m, ctx->ws_Vh, r, n);
    if (rocsolver_zunglq(ctx->blas, r, n, r, ctx->ws_Vh, r, ctx->ws_tau) != rocblas_status_success) return -22;

    // Store Q into sites[k] as (r, 2, dR[k])
    if (ensure_site_capacity(ctx, k, r * n) != 0) return -23;
    hipMemcpy(ctx->sites[k], ctx->ws_Vh, (size_t)r * (size_t)n * sizeof(z64), hipMemcpyDeviceToDevice);
    ctx->dL[k] = r;

    // Contract sites[k-1] (m_prev x m) * ws_B (m x r) -> ws_U (m_prev x r)
    z64 one = z_make(1.0, 0.0), zero = z_make(0.0, 0.0);
    if (rocblas_zgemm(ctx->blas, rocblas_operation_none, rocblas_operation_none,
                      m_prev, r, m,
                      &one, ctx->sites[k - 1], m_prev,
                      ctx->ws_B, m,
                      &zero, ctx->ws_U, m_prev) != rocblas_status_success) return -24;

    if (ensure_site_capacity(ctx, k - 1, m_prev * r) != 0) return -25;
    hipMemcpy(ctx->sites[k - 1], ctx->ws_U, (size_t)m_prev * (size_t)r * sizeof(z64), hipMemcpyDeviceToDevice);
    ctx->dR[k - 1] = r;
    return 0;
}

// Single-bond SVD truncation step moving orthogonality center from k to k-1
static int svd_step_left(
    HipMPSContext* ctx, int k,
    int maxdim, double cutoff,
    double* out_discarded
) {
    int m = ctx->dL[k];
    int n = 2 * ctx->dR[k];
    int ksvd = std::min(m, n);
    int m_prev = 2 * ctx->dL[k - 1];

    if (ensure_workspace(ctx, std::max({ctx->dL[k], ctx->dR[k], ctx->dL[k - 1], ksvd})) != 0) return -30;

    // Copy A[k] (m x n) into ws_A (zgesvd overwrites input)
    hipMemcpy(ctx->ws_A, ctx->sites[k], (size_t)m * (size_t)n * sizeof(z64), hipMemcpyDeviceToDevice);

    // Thin SVD: ws_A (m x n) = ws_U (m x ksvd) * diag(ws_S) * ws_Vh (ksvd x n)
    rocblas_status st = rocsolver_zgesvd(
        ctx->blas,
        rocblas_svect_singular, rocblas_svect_singular,
        m, n,
        ctx->ws_A, m,
        ctx->ws_S,
        ctx->ws_U, m,
        ctx->ws_Vh, ksvd,
        ctx->ws_E,
        rocblas_outofplace,
        ctx->ws_info
    );
    if (st != rocblas_status_success) return -31;

    // Download only ksvd doubles (tiny!) + info
    rocblas_int h_info = 0;
    hipMemcpy(ctx->h_S.data(), ctx->ws_S, (size_t)ksvd * sizeof(double), hipMemcpyDeviceToHost);
    hipMemcpy(&h_info, ctx->ws_info, sizeof(rocblas_int), hipMemcpyDeviceToHost);
    if (h_info != 0) return -32;

    // Determine truncated rank r according to ITensor relative cutoff & maxdim
    double total_w = 0.0;
    for (int i = 0; i < ksvd; ++i) total_w += ctx->h_S[i] * ctx->h_S[i];
    int r_max = std::min(ksvd, std::max(1, maxdim));
    int r = r_max;
    double tail_w = 0.0;
    for (int i = r_max; i < ksvd; ++i) tail_w += ctx->h_S[i] * ctx->h_S[i];
    if (cutoff > 0.0 && total_w > 0.0) {
        double thresh = cutoff * total_w;
        while (r > 1) {
            double next_w = ctx->h_S[r - 1] * ctx->h_S[r - 1];
            if (tail_w + next_w <= thresh) {
                tail_w += next_w;
                --r;
            } else {
                break;
            }
        }
    }
    if (out_discarded) {
        *out_discarded = (total_w > 0.0) ? (tail_w / total_w) : 0.0;
    }

    // Store top r rows of ws_Vh (ksvd x n) into sites[k] (r x n)
    if (ensure_site_capacity(ctx, k, r * n) != 0) return -33;
    hipLaunchKernelGGL(k_copy_top_rows, dim3(grid_for(r * n)), dim3(256), 0, 0,
                       ctx->ws_Vh, ksvd, ctx->sites[k], r, n);
    ctx->dL[k] = r;

    // Form ws_B = ws_U[:, 0:r] * diag(S[0:r])  (m x r)
    hipLaunchKernelGGL(k_scale_cols_real, dim3(grid_for(m * r)), dim3(256), 0, 0,
                       ctx->ws_U, m, ctx->ws_S, ctx->ws_B, m, r);

    // Contract sites[k-1] (m_prev x m) * ws_B (m x r) -> ws_A (m_prev x r)
    z64 one = z_make(1.0, 0.0), zero = z_make(0.0, 0.0);
    if (rocblas_zgemm(ctx->blas, rocblas_operation_none, rocblas_operation_none,
                      m_prev, r, m,
                      &one, ctx->sites[k - 1], m_prev,
                      ctx->ws_B, m,
                      &zero, ctx->ws_A, m_prev) != rocblas_status_success) return -34;

    if (ensure_site_capacity(ctx, k - 1, m_prev * r) != 0) return -35;
    hipMemcpy(ctx->sites[k - 1], ctx->ws_A, (size_t)m_prev * (size_t)r * sizeof(z64), hipMemcpyDeviceToDevice);
    ctx->dR[k - 1] = r;
    return 0;
}

static int move_ortho_to(HipMPSContext* ctx, int target) {
    if (target < 0 || target >= ctx->n) return -40;
    if (ctx->ortho_pos < 0) {
        // Bring full chain right-canonical to 0 first
        for (int k = ctx->n - 1; k > 0; --k) {
            int rc = lq_step_left(ctx, k);
            if (rc != 0) return rc;
        }
        ctx->ortho_pos = 0;
    }
    while (ctx->ortho_pos < target) {
        int rc = qr_step_right(ctx, ctx->ortho_pos);
        if (rc != 0) return rc;
        ctx->ortho_pos += 1;
    }
    while (ctx->ortho_pos > target) {
        int rc = lq_step_left(ctx, ctx->ortho_pos);
        if (rc != 0) return rc;
        ctx->ortho_pos -= 1;
    }
    return 0;
}

// =============================================================================
// Exported C ABI
// =============================================================================

MPS_EXPORT int hip_mps_device_name(char* out, int maxlen) {
    hipDeviceProp_t prop;
    if (hipGetDeviceProperties(&prop, 0) != hipSuccess) return -1;
    std::snprintf(out, (size_t)maxlen, "%s", prop.name);
    return 0;
}

MPS_EXPORT void* hip_mps_create(int n, int maxdim_hint) {
    HipMPSContext* ctx = new HipMPSContext();
    ctx->n = n;
    ctx->ortho_pos = 0;
    ctx->sites.assign(n, nullptr);
    ctx->cap_elems.assign(n, 0);
    ctx->dL.assign(n, 1);
    ctx->dR.assign(n, 1);
    if (rocblas_create_handle(&ctx->blas) != rocblas_status_success) {
        delete ctx;
        return nullptr;
    }
    if (ensure_workspace(ctx, std::max(2 * maxdim_hint, 64)) != 0) {
        rocblas_destroy_handle(ctx->blas);
        delete ctx;
        return nullptr;
    }
    return (void*)ctx;
}

MPS_EXPORT void hip_mps_destroy(void* handle) {
    if (!handle) return;
    HipMPSContext* ctx = (HipMPSContext*)handle;
    for (auto* p : ctx->sites) if (p) hipFree(p);
    if (ctx->ws_A) hipFree(ctx->ws_A);
    if (ctx->ws_B) hipFree(ctx->ws_B);
    if (ctx->ws_U) hipFree(ctx->ws_U);
    if (ctx->ws_Vh) hipFree(ctx->ws_Vh);
    if (ctx->ws_tau) hipFree(ctx->ws_tau);
    if (ctx->ws_S) hipFree(ctx->ws_S);
    if (ctx->ws_E) hipFree(ctx->ws_E);
    if (ctx->ws_p01) hipFree(ctx->ws_p01);
    if (ctx->ws_info) hipFree(ctx->ws_info);
    if (ctx->blas) rocblas_destroy_handle(ctx->blas);
    delete ctx;
}

MPS_EXPORT int hip_mps_set_product_zero(void* handle) {
    HipMPSContext* ctx = (HipMPSContext*)handle;
    z64 state0[2] = {z_make(1.0, 0.0), z_make(0.0, 0.0)};
    for (int k = 0; k < ctx->n; ++k) {
        if (ensure_site_capacity(ctx, k, 2) != 0) return -1;
        hipMemcpy(ctx->sites[k], state0, 2 * sizeof(z64), hipMemcpyHostToDevice);
        ctx->dL[k] = 1;
        ctx->dR[k] = 1;
    }
    ctx->ortho_pos = 0;
    return 0;
}

MPS_EXPORT int hip_mps_set_site(void* handle, int k, int dL, int dR, const z64* h_data) {
    HipMPSContext* ctx = (HipMPSContext*)handle;
    if (k < 0 || k >= ctx->n) return -1;
    int elems = dL * 2 * dR;
    if (ensure_site_capacity(ctx, k, elems) != 0) return -2;
    hipMemcpy(ctx->sites[k], h_data, (size_t)elems * sizeof(z64), hipMemcpyHostToDevice);
    ctx->dL[k] = dL;
    ctx->dR[k] = dR;
    ctx->ortho_pos = -1;
    return 0;
}

MPS_EXPORT int hip_mps_get_site_dims(void* handle, int k, int* out_dL, int* out_dR) {
    HipMPSContext* ctx = (HipMPSContext*)handle;
    if (k < 0 || k >= ctx->n) return -1;
    *out_dL = ctx->dL[k];
    *out_dR = ctx->dR[k];
    return 0;
}

MPS_EXPORT int hip_mps_get_site(void* handle, int k, z64* h_out) {
    HipMPSContext* ctx = (HipMPSContext*)handle;
    if (k < 0 || k >= ctx->n) return -1;
    int elems = ctx->dL[k] * 2 * ctx->dR[k];
    hipMemcpy(h_out, ctx->sites[k], (size_t)elems * sizeof(z64), hipMemcpyDeviceToHost);
    return 0;
}

MPS_EXPORT int hip_mps_clone_into(void* dst_handle, void* src_handle) {
    HipMPSContext* dst = (HipMPSContext*)dst_handle;
    HipMPSContext* src = (HipMPSContext*)src_handle;
    if (dst->n != src->n) return -1;
    for (int k = 0; k < src->n; ++k) {
        int elems = src->dL[k] * 2 * src->dR[k];
        if (ensure_site_capacity(dst, k, elems) != 0) return -2;
        hipMemcpy(dst->sites[k], src->sites[k], (size_t)elems * sizeof(z64), hipMemcpyDeviceToDevice);
        dst->dL[k] = src->dL[k];
        dst->dR[k] = src->dR[k];
    }
    dst->ortho_pos = src->ortho_pos;
    return 0;
}

MPS_EXPORT int hip_mps_maxlinkdim(void* handle) {
    HipMPSContext* ctx = (HipMPSContext*)handle;
    int mx = 1;
    for (int k = 0; k < ctx->n - 1; ++k) mx = std::max(mx, ctx->dR[k]);
    return mx;
}

// U_host has 4*n complex numbers: for site k, column-major [u00, u10, u01, u11]
MPS_EXPORT int hip_mps_apply_local_unitaries(void* handle, const z64* U_host) {
    HipMPSContext* ctx = (HipMPSContext*)handle;
    for (int k = 0; k < ctx->n; ++k) {
        z64 u00 = U_host[4 * k + 0];
        z64 u10 = U_host[4 * k + 1];
        z64 u01 = U_host[4 * k + 2];
        z64 u11 = U_host[4 * k + 3];
        int total = ctx->dL[k] * ctx->dR[k];
        hipLaunchKernelGGL(k_apply_local_u, dim3(grid_for(total)), dim3(256), 0, 0,
                           ctx->sites[k], ctx->dL[k], ctx->dR[k], u00, u01, u10, u11);
    }
    return 0;
}

// Apply one localized diagonal Phase-Star on [center, far] (0-based, far > center)
// phases_host has length (far - center): phases_host[k - center - 1] = exp(-i V_{center,k} dt)
MPS_EXPORT int hip_mps_apply_phase_star(
    void* handle,
    int center,
    int far,
    const z64* phases_host,
    int maxdim,
    double cutoff,
    double* out_max_disc,
    double* out_sum_disc
) {
    HipMPSContext* ctx = (HipMPSContext*)handle;
    if (center < 0 || far >= ctx->n || far <= center) return -1;

    // 1. Move orthogonality center to `center`
    int rc = move_ortho_to(ctx, center);
    if (rc != 0) return rc;

    // 2. Expand bond-dim-2 star in-place on [center .. far]
    for (int k = center; k <= far; ++k) {
        int dL = ctx->dL[k];
        int dR = ctx->dR[k];
        int new_dL = (k == center) ? dL : 2 * dL;
        int new_dR = (k == far) ? dR : 2 * dR;
        int need = new_dL * 2 * new_dR;
        if (ensure_workspace(ctx, std::max(new_dL, new_dR)) != 0) return -50;

        if (k == center) {
            hipLaunchKernelGGL(k_expand_star_center, dim3(grid_for(need)), dim3(256), 0, 0,
                               ctx->sites[k], ctx->ws_A, dL, dR);
        } else if (k < far) {
            z64 ph = phases_host[k - center - 1];
            hipLaunchKernelGGL(k_expand_star_mid, dim3(grid_for(need)), dim3(256), 0, 0,
                               ctx->sites[k], ctx->ws_A, dL, dR, ph);
        } else {
            z64 ph = phases_host[far - center - 1];
            hipLaunchKernelGGL(k_expand_star_far, dim3(grid_for(need)), dim3(256), 0, 0,
                               ctx->sites[k], ctx->ws_A, dL, dR, ph);
        }
        if (ensure_site_capacity(ctx, k, need) != 0) return -51;
        hipMemcpy(ctx->sites[k], ctx->ws_A, (size_t)need * sizeof(z64), hipMemcpyDeviceToDevice);
        ctx->dL[k] = new_dL;
        ctx->dR[k] = new_dR;
    }

    // 3. Left-to-right QR sweep: center -> far
    for (int k = center; k < far; ++k) {
        rc = qr_step_right(ctx, k);
        if (rc != 0) return rc;
    }
    ctx->ortho_pos = far;

    // 4. Right-to-left SVD truncation sweep: far -> center
    double max_d = 0.0, sum_d = 0.0;
    for (int k = far; k > center; --k) {
        double d = 0.0;
        rc = svd_step_left(ctx, k, maxdim, cutoff, &d);
        if (rc != 0) return rc;
        if (d > max_d) max_d = d;
        sum_d += d;
    }
    ctx->ortho_pos = center;

    if (out_max_disc) *out_max_disc = max_d;
    if (out_sum_disc) *out_sum_disc = sum_d;
    return 0;
}

MPS_EXPORT int hip_mps_normalize(void* handle, double* out_norm) {
    HipMPSContext* ctx = (HipMPSContext*)handle;
    int pos = (ctx->ortho_pos >= 0 && ctx->ortho_pos < ctx->n) ? ctx->ortho_pos : 0;
    int rc = move_ortho_to(ctx, pos);
    if (rc != 0) return rc;
    int elems = ctx->dL[pos] * 2 * ctx->dR[pos];
    double nrm = 0.0;
    if (rocblas_dznrm2(ctx->blas, elems, ctx->sites[pos], 1, &nrm) != rocblas_status_success) return -60;
    if (nrm > 0.0) {
        double inv_nrm = 1.0 / nrm;
        hipLaunchKernelGGL(k_scale_real, dim3(grid_for(elems)), dim3(256), 0, 0,
                           ctx->sites[pos], elems, inv_nrm);
    }
    if (out_norm) *out_norm = nrm;
    return 0;
}

// Compute local Rydberg occupation <n_k> = <ProjDn_k> for all k=0..n-1
MPS_EXPORT int hip_mps_occupations(void* handle, double* out_occ) {
    HipMPSContext* ctx = (HipMPSContext*)handle;
    for (int k = 0; k < ctx->n; ++k) {
        int rc = move_ortho_to(ctx, k);
        if (rc != 0) return rc;
        double zero2[2] = {0.0, 0.0};
        hipMemcpy(ctx->ws_p01, zero2, 2 * sizeof(double), hipMemcpyHostToDevice);
        int total = ctx->dL[k] * ctx->dR[k];
        hipLaunchKernelGGL(k_site_probs, dim3(grid_for(total)), dim3(256), 0, 0,
                           ctx->sites[k], ctx->dL[k], ctx->dR[k], ctx->ws_p01);
        double h_p[2] = {0.0, 0.0};
        hipMemcpy(h_p, ctx->ws_p01, 2 * sizeof(double), hipMemcpyDeviceToHost);
        double denom = h_p[0] + h_p[1];
        out_occ[k] = (denom > 0.0) ? (h_p[1] / denom) : 0.0;
    }
    return 0;
}

// Compute per-site 2x2 transition matrices M_k[s', s] = <chi | (|s'><s|)_k | psi>
// where M_k is stored in column-major out_M[4*k + s' + 2*s] (4*n z64 elements).
// Uses O(N * chi^3) GPU left/right environment sweep via rocblas_zgemm!
MPS_EXPORT int hip_mps_local_transitions(void* chi_handle, void* psi_handle, z64* out_M) {
    HipMPSContext* chi = (HipMPSContext*)chi_handle;
    HipMPSContext* psi = (HipMPSContext*)psi_handle;
    int n = psi->n;
    if (chi->n != n) return -70;

    // Max bond dim across both states
    int mx = 1;
    for (int k = 0; k < n; ++k) {
        mx = std::max({mx, psi->dL[k], psi->dR[k], chi->dL[k], chi->dR[k]});
    }
    if (ensure_workspace(psi, mx) != 0) return -71;

    // Allocate right environments R_env[0..n]: R_env[k] has shape (dL_chi[k] x dL_psi[k])
    // Base R_env[n] is 1x1 identity.
    std::vector<z64*> R_env(n + 1, nullptr);
    z64 one = z_make(1.0, 0.0), zero = z_make(0.0, 0.0);
    if (hipMalloc(&R_env[n], sizeof(z64)) != hipSuccess) return -72;
    hipMemcpy(R_env[n], &one, sizeof(z64), hipMemcpyHostToDevice);

    // Scratch buffers for physical slices & temp products
    z64* d_Bs = nullptr;
    z64* d_As = nullptr;
    z64* d_tmp = nullptr;
    z64* d_L = nullptr;
    z64* d_Lnext = nullptr;
    size_t sz = (size_t)mx * (size_t)mx * sizeof(z64);
    hipMalloc(&d_Bs, sz);
    hipMalloc(&d_As, sz);
    hipMalloc(&d_tmp, sz);
    hipMalloc(&d_L, sz);
    hipMalloc(&d_Lnext, sz);

    // Build R_env[k] = sum_s conj(B_k^s) * R_env[k+1] * (A_k^s)^T
    // Notice: if R_env[k+1] has shape (dR_chi x dR_psi):
    //   For fixed s: B_k^s is (dL_chi x dR_chi), A_k^s is (dL_psi x dR_psi).
    //   We want R_env[k](a', a) = sum_{s, b', b} conj(B_k^s(a', b')) * R_env[k+1](b', b) * A_k^s(a, b)
    //   Step 1: tmp(b', a) = R_env[k+1](b', b) * (A_k^s)^T(b, a)  [dR_chi x dL_psi]
    //   Step 2: R_env[k](a', a) += conj(B_k^s)(a', b') * tmp(b', a)
    //   Wait: rocblas_zgemm has rocblas_operation_conjugate_transpose (B^H), not bare conj(B)!
    //   Store R_env_T[k](a, a') = R_env[k](a', a)^T? Better yet:
    //   Define E_R[k](a, a') = sum_{b, b', s} A_k^s(a, b) * E_R[k+1](b, b') * conj(B_k^s(a', b'))
    //                        = sum_s (A_k^s * E_R[k+1]) * (B_k^s)^H !!
    //   CHECK THAT!
    //     tmp(a, b') = A_k^s(a, b) * E_R[k+1](b, b')          -> zgemm(N, N, dL_psi, dR_chi, dR_psi)
    //     E_R[k](a, a') += tmp(a, b') * (B_k^s)^H(b', a')     -> zgemm(N, C, dL_psi, dL_chi, dR_chi)
    //   PURE STANDARD rocblas_zgemm(N, N) + rocblas_zgemm(N, C)!! ZERO MANUAL CONJUGATES!!
    for (int k = n - 1; k >= 0; --k) {
        int dLp = psi->dL[k], dRp = psi->dR[k];
        int dLc = chi->dL[k], dRc = chi->dR[k];
        hipMalloc(&R_env[k], (size_t)dLp * (size_t)dLc * sizeof(z64));
        hipMemset(R_env[k], 0, (size_t)dLp * (size_t)dLc * sizeof(z64));
        for (int s = 0; s < 2; ++s) {
            hipLaunchKernelGGL(k_extract_phys_slice, dim3(grid_for(dLp * dRp)), dim3(256), 0, 0,
                               psi->sites[k], dLp, dRp, s, d_As);
            hipLaunchKernelGGL(k_extract_phys_slice, dim3(grid_for(dLc * dRc)), dim3(256), 0, 0,
                               chi->sites[k], dLc, dRc, s, d_Bs);
            // tmp (dLp x dRc) = d_As (dLp x dRp) * R_env[k+1] (dRp x dRc)
            rocblas_zgemm(psi->blas, rocblas_operation_none, rocblas_operation_none,
                          dLp, dRc, dRp, &one, d_As, dLp, R_env[k + 1], dRp, &zero, d_tmp, dLp);
            // R_env[k] (dLp x dLc) += tmp (dLp x dRc) * d_Bs^H (dRc x dLc)
            rocblas_zgemm(psi->blas, rocblas_operation_none, rocblas_operation_conjugate_transpose,
                          dLp, dLc, dRc, &one, d_tmp, dLp, d_Bs, dLc, &one, R_env[k], dLp);
        }
    }

    // Left-to-right sweep:
    // Define E_L[k](b', b) = sum_{a', a, s} conj(B^s(a', b')) * E_L[k-1](a', a) * A^s(a, b)
    //                      = sum_s (B^s)^H * (E_L[k-1] * A^s) !!
    //   Step 1: tmp(a', b) = E_L[k-1](a', a) * A^s(a, b)          -> zgemm(N, N, dLc, dRp, dLp)
    //   Step 2: E_L[k](b', b) += (B^s)^H(b', a') * tmp(a', b)     -> zgemm(C, N, dRc, dRp, dLc)
    // And for open site k, for each (sp, s) in {0,1}x{0,1}:
    //   M_k(sp, s) = sum_{a',a,b',b} conj(B_k^{sp}(a', b')) * E_L[k](a', a) * A_k^s(a, b) * E_R[k+1](b, b')
    //              = Tr[ (B_k^{sp})^H * (E_L[k] * A_k^s * E_R[k+1]) ]
    //              = < B_k^{sp}, E_L[k] * A_k^s * E_R[k+1] >_F  (zdotc of vectorized matrices!)
    hipMemcpy(d_L, &one, sizeof(z64), hipMemcpyHostToDevice);

    z64* d_AR = nullptr;
    z64* d_LAR = nullptr;
    hipMalloc(&d_AR, sz);
    hipMalloc(&d_LAR, sz);

    for (int k = 0; k < n; ++k) {
        int dLp = psi->dL[k], dRp = psi->dR[k];
        int dLc = chi->dL[k], dRc = chi->dR[k];

        // Compute M_k(sp, s) for s=0,1 and sp=0,1
        for (int s = 0; s < 2; ++s) {
            hipLaunchKernelGGL(k_extract_phys_slice, dim3(grid_for(dLp * dRp)), dim3(256), 0, 0,
                               psi->sites[k], dLp, dRp, s, d_As);
            // d_AR (dLp x dRc) = d_As (dLp x dRp) * R_env[k+1] (dRp x dRc)
            rocblas_zgemm(psi->blas, rocblas_operation_none, rocblas_operation_none,
                          dLp, dRc, dRp, &one, d_As, dLp, R_env[k + 1], dRp, &zero, d_AR, dLp);
            // d_LAR (dLc x dRc) = d_L (dLc x dLp) * d_AR (dLp x dRc)
            rocblas_zgemm(psi->blas, rocblas_operation_none, rocblas_operation_none,
                          dLc, dRc, dLp, &one, d_L, dLc, d_AR, dLp, &zero, d_LAR, dLc);
            for (int sp = 0; sp < 2; ++sp) {
                hipLaunchKernelGGL(k_extract_phys_slice, dim3(grid_for(dLc * dRc)), dim3(256), 0, 0,
                                   chi->sites[k], dLc, dRc, sp, d_Bs);
                z64 val = z_make(0.0, 0.0);
                // zdotc computes sum conj(x_i) * y_i = sum conj(B^{sp}) * (L * A^s * R)
                rocblas_zdotc(psi->blas, dLc * dRc, d_Bs, 1, d_LAR, 1, &val);
                out_M[4 * k + sp + 2 * s] = val;
            }
        }

        // Advance E_L -> d_Lnext (dRc x dRp)
        if (k < n - 1) {
            hipMemset(d_Lnext, 0, (size_t)dRc * (size_t)dRp * sizeof(z64));
            for (int s = 0; s < 2; ++s) {
                hipLaunchKernelGGL(k_extract_phys_slice, dim3(grid_for(dLp * dRp)), dim3(256), 0, 0,
                                   psi->sites[k], dLp, dRp, s, d_As);
                hipLaunchKernelGGL(k_extract_phys_slice, dim3(grid_for(dLc * dRc)), dim3(256), 0, 0,
                                   chi->sites[k], dLc, dRc, s, d_Bs);
                // tmp (dLc x dRp) = d_L (dLc x dLp) * d_As (dLp x dRp)
                rocblas_zgemm(psi->blas, rocblas_operation_none, rocblas_operation_none,
                              dLc, dRp, dLp, &one, d_L, dLc, d_As, dLp, &zero, d_tmp, dLc);
                // d_Lnext (dRc x dRp) += d_Bs^H (dRc x dLc) * tmp (dLc x dRp)
                rocblas_zgemm(psi->blas, rocblas_operation_conjugate_transpose, rocblas_operation_none,
                              dRc, dRp, dLc, &one, d_Bs, dLc, d_tmp, dLc, &one, d_Lnext, dRc);
            }
            std::swap(d_L, d_Lnext);
        }
    }

    for (auto* p : R_env) if (p) hipFree(p);
    hipFree(d_Bs); hipFree(d_As); hipFree(d_tmp);
    hipFree(d_L); hipFree(d_Lnext); hipFree(d_AR); hipFree(d_LAR);
    return 0;
}

MPS_EXPORT int hip_mps_sync() {
    return (hipDeviceSynchronize() == hipSuccess) ? 0 : -1;
}
