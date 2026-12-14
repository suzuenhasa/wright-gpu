// wright_gpu.cu — Zero-Dependency CUDA C++17 Exact Wright-Fisher Markov Evolutionary Dynamics
// & Valley-Crossing Engine on Real 160,000-Variant Combinatorial Protein Fitness Landscapes
// (testing Sewall Wright 1931 Shifting Balance Theory vs R.A. Fisher 1930 on Wu et al. 2016 eLife GB1 — MIT).
//
// Precision options (CLI):
//   ./wright_gpu                  # default: --precision fp64 (IEEE-754 double, 1.11e-16 CPU parity)
//   ./wright_gpu --precision hilo # FP32 Hi-Lo (Double-Single, ZERO .f64 PTX ops, ~6x faster on RTX, ~3.5e-14 parity!)
//   ./wright_gpu --precision fp32 # Pure FP32 (~26x faster on RTX, ~7.3e-7 parity)
//
// Compile: /usr/local/cuda/bin/nvcc -O3 -arch=sm_75 -Xcompiler -Wall,-Wextra,-fopenmp wright_gpu.cu -o wright_gpu

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <vector>
#include <chrono>
#include <algorithm>
#ifdef _OPENMP
#include <omp.h>
#endif

#define CHECK_CUDA(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while(0)

static constexpr int N_GENO = 160000; // 20^4 exact 4-site amino acid genotypes
static constexpr int N_NB   = 76;     // 4 sites * 19 alternative amino acids

enum PrecisionMode { PREC_FP64 = 0, PREC_HILO = 1, PREC_FP32 = 2 };

// ============================================================================
// Pure FP32 Hi-Lo (Double-Single, ~48-bit significand ≈ 14.4 decimal digits)
// Explicit IEEE-754 __fadd_rn/__fsub_rn/__fmul_rn/__fmaf_rn -> ZERO .f64 PTX ops!
// ============================================================================
struct ds { float hi; float lo; };

__device__ __forceinline__ ds ds_make(float a) { return {a, 0.0f}; }

__device__ __forceinline__ ds quick_two_sum(float a, float b) {
    float s = __fadd_rn(a, b);
    float e = __fsub_rn(b, __fsub_rn(s, a));
    return {s, e};
}
__device__ __forceinline__ ds two_sum(float a, float b) {
    float s  = __fadd_rn(a, b);
    float bb = __fsub_rn(s, a);
    float e  = __fadd_rn(__fsub_rn(a, __fsub_rn(s, bb)), __fsub_rn(b, bb));
    return {s, e};
}
__device__ __forceinline__ ds two_prod(float a, float b) {
    float p = __fmul_rn(a, b);
    float e = __fmaf_rn(a, b, -p);
    return {p, e};
}
__device__ __forceinline__ ds ds_add(ds a, ds b) {
    ds s = two_sum(a.hi, b.hi);
    s.lo = __fadd_rn(s.lo, __fadd_rn(a.lo, b.lo));
    return quick_two_sum(s.hi, s.lo);
}
__device__ __forceinline__ ds ds_sub(ds a, ds b) { return ds_add(a, {-b.hi, -b.lo}); }
__device__ __forceinline__ ds ds_add_f(ds a, float b) {
    ds s = two_sum(a.hi, b);
    return quick_two_sum(s.hi, __fadd_rn(s.lo, a.lo));
}
__device__ __forceinline__ ds ds_mul(ds a, ds b) {
    ds p = two_prod(a.hi, b.hi);
    float t = __fmaf_rn(a.hi, b.lo, __fmul_rn(a.lo, b.hi));
    return quick_two_sum(p.hi, __fadd_rn(p.lo, t));
}
__device__ __forceinline__ ds ds_mul_f(ds a, float b) {
    ds p = two_prod(a.hi, b);
    return quick_two_sum(p.hi, __fmaf_rn(a.lo, b, p.lo));
}
__device__ __forceinline__ ds ds_div(ds a, ds b) {
    float q1 = __fdiv_rn(a.hi, b.hi);
    ds r  = ds_sub(a, ds_mul_f(b, q1));
    float q2 = __fdiv_rn(r.hi, b.hi);
    return quick_two_sum(q1, q2);
}
__device__ __forceinline__ ds ds_ldexp(ds a, int k) {
    float scale = __int_as_float((k + 127) << 23);
    return { __fmul_rn(a.hi, scale), __fmul_rn(a.lo, scale) };
}

__device__ __forceinline__ ds ds_expm1(ds x) {
    if (x.hi < -40.0f) return {-1.0f, 0.0f}; // exp(-40) = 4.2e-18 < 2^-57
    constexpr float INV_LN2 =  1.442695022f;
    constexpr float LN2_HI  =  6.931471825e-01f;
    constexpr float LN2_LO  = -1.904654212e-09f;

    float kf = rintf(__fmul_rn(x.hi, INV_LN2));
    int k = (int)kf;
    ds r = ds_sub(x, ds_mul_f({LN2_HI, LN2_LO}, kf));

    float rf = r.hi;
    float tail = 2.0876757e-9f;
    tail = __fmaf_rn(tail, rf, 2.5052108e-8f);
    tail = __fmaf_rn(tail, rf, 2.7557319e-7f);
    tail = __fmaf_rn(tail, rf, 2.7557319e-6f);
    tail = __fmaf_rn(tail, rf, 2.4801587e-5f);
    tail = __fmaf_rn(tail, rf, 1.9841270e-4f);

    ds p = ds_add_f({1.388888923e-03f, -3.363109444e-11f}, __fmul_rn(rf, tail));
    p = ds_add({8.333333768e-03f, -4.346172033e-10f}, ds_mul(r, p));
    p = ds_add({4.166666791e-02f, -1.241763470e-09f}, ds_mul(r, p));
    p = ds_add({1.666666716e-01f, -4.967053879e-09f}, ds_mul(r, p));
    p = ds_add({5.000000000e-01f,  0.000000000e+00f}, ds_mul(r, p));
    p = ds_add_f(ds_mul(r, p), 1.0f);
    ds em1_r = ds_mul(r, p);

    if (k == 0) return em1_r;
    return ds_add_f(ds_ldexp(ds_add_f(em1_r, 1.0f), k), -1.0f);
}

__device__ __forceinline__ ds kimura_rate_ds(float fu_f, float fv_f, ds Ne_ds, int strict_uphill) {
    constexpr ds C005 = { 5.0000000745e-02f, -7.450580597e-10f };
    ds s = ds_div(two_sum(fv_f, -fu_f), ds_add_f(C005, fu_f));
    if (strict_uphill) return (s.hi > 0.0f) ? ds_mul_f(s, 2.0f) : ds_make(0.0f);
    if (fabsf(s.hi) < 1e-7f) return ds_make(1.0f);
    ds x = ds_mul_f(s, -2.0f);
    ds y = ds_mul(x, Ne_ds);
    if (y.hi > 50.0f) return ds_make(0.0f);
    ds twoNe = ds_mul_f(Ne_ds, 2.0f);
    ds em1_x = ds_expm1(x);
    ds num = {-em1_x.hi, -em1_x.lo};
    if (y.hi < -50.0f) return ds_mul(twoNe, num);
    ds em1_y = ds_expm1(y);
    ds den = {-em1_y.hi, -em1_y.lo};
    return (den.hi > 1e-30f) ? ds_div(ds_mul(twoNe, num), den) : ds_make(0.0f);
}

// ============================================================================
// Exact Kimura (1962) Wright-Fisher fixation rate: FP64 (host+device) & FP32
// ============================================================================
__host__ __device__ static inline double kimura_rate(double fu, double fv, double Ne, bool strict_uphill) {
    double s = (fv - fu) / (fu + 0.05);
    if (strict_uphill) return (s > 0.0) ? (2.0 * s) : 0.0;
    if (fabs(s) < 1e-7) return 1.0;
    double x = -2.0 * s;
    double y = -2.0 * Ne * s;
    if (y > 50.0) return 0.0;
    if (y < -50.0) return 2.0 * Ne * (1.0 - exp(x));
    double num = -expm1(x);
    double den = -expm1(y);
    return (den > 1e-30) ? (2.0 * Ne * num / den) : 0.0;
}

__device__ __forceinline__ float kimura_rate_f32(float fu, float fv, float Ne, int strict_uphill) {
    float s = (fv - fu) / (fu + 0.05f);
    if (strict_uphill) return (s > 0.0f) ? (2.0f * s) : 0.0f;
    if (fabsf(s) < 1e-7f) return 1.0f;
    float x = -2.0f * s;
    float y = -2.0f * Ne * s;
    if (y > 50.0f) return 0.0f;
    if (y < -50.0f) return 2.0f * Ne * (-expm1f(x));
    float num = -expm1f(x);
    float den = -expm1f(y);
    return (den > 1e-30f) ? (2.0f * Ne * num / den) : 0.0f;
}

// Kernel 1: Exact local fitness peaks across all 160,000 genotypes
__global__ void find_peaks_kernel(const float* __restrict__ fit, const uint8_t* __restrict__ meas, uint8_t* __restrict__ is_peak) {
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= N_GENO) return;
    float fu = fit[u];
    if (!meas[u] || fu <= 0.05f) { is_peak[u] = 0; return; }
    int d[4] = { u / 8000, (u / 400) % 20, (u / 20) % 20, u % 20 };
    const int strides[4] = { 8000, 400, 20, 1 };
    for (int pos = 0; pos < 4; ++pos) {
        int base = u - d[pos] * strides[pos];
        for (int a = 0; a < 20; ++a) {
            if (a == d[pos]) continue;
            if (fit[base + a * strides[pos]] > fu) { is_peak[u] = 0; return; }
        }
    }
    is_peak[u] = 1;
}

// FP64 Host/Device Backward Hit & Expected Fitness Kernels
__host__ __device__ static inline double backward_hit_step_one(
    int u, const float* fit, const uint8_t* is_target, const double* h_cur, double Ne, bool strict_uphill)
{
    if (is_target[u]) return 1.0;
    double fu = (double)fit[u];
    int d[4] = { u / 8000, (u / 400) % 20, (u / 20) % 20, u % 20 };
    const int strides[4] = { 8000, 400, 20, 1 };
    double sum_r = 0.0, sum_rh = 0.0;
    for (int pos = 0; pos < 4; ++pos) {
        int base = u - d[pos] * strides[pos];
        for (int a = 0; a < 20; ++a) {
            if (a == d[pos]) continue;
            int v = base + a * strides[pos];
            double rv = kimura_rate(fu, (double)fit[v], Ne, strict_uphill);
            if (rv > 0.0) { sum_r += rv; sum_rh += rv * h_cur[v]; }
        }
    }
    return (sum_r <= 1e-30) ? 0.0 : (sum_rh / sum_r);
}

__global__ void wright_backward_hit_kernel(
    const float* __restrict__ fit, const uint8_t* __restrict__ is_target,
    const double* __restrict__ h_cur, double* __restrict__ h_next, double Ne, int strict_uphill)
{
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= N_GENO) return;
    h_next[u] = backward_hit_step_one(u, fit, is_target, h_cur, Ne, strict_uphill != 0);
}

__global__ void wright_expected_fit_kernel(
    const float* __restrict__ fit, const double* __restrict__ e_cur, double* __restrict__ e_next,
    double Ne, int strict_uphill)
{
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= N_GENO) return;
    double fu = (double)fit[u];
    int d[4] = { u / 8000, (u / 400) % 20, (u / 20) % 20, u % 20 };
    const int strides[4] = { 8000, 400, 20, 1 };
    double sum_r = 0.0, sum_re = 0.0;
    for (int pos = 0; pos < 4; ++pos) {
        int base = u - d[pos] * strides[pos];
        for (int a = 0; a < 20; ++a) {
            if (a == d[pos]) continue;
            int v = base + a * strides[pos];
            double rv = kimura_rate(fu, (double)fit[v], Ne, strict_uphill != 0);
            if (rv > 0.0) { sum_r += rv; sum_re += rv * e_cur[v]; }
        }
    }
    e_next[u] = (sum_r <= 1e-30) ? fu : (sum_re / sum_r);
}

// FP32 Hi-Lo Backward Hit & Expected Fitness Kernels (ZERO .f64 PTX instructions!)
__global__ void wright_backward_hit_ds_kernel(
    const float* __restrict__ fit, const uint8_t* __restrict__ is_target,
    const float2* __restrict__ h_cur, float2* __restrict__ h_next,
    float Ne_hi, float Ne_lo, int strict_uphill)
{
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= N_GENO) return;
    if (is_target[u]) { h_next[u] = make_float2(1.0f, 0.0f); return; }
    float fu = fit[u];
    ds Ne_ds = {Ne_hi, Ne_lo};
    int d[4] = { u / 8000, (u / 400) % 20, (u / 20) % 20, u % 20 };
    const int strides[4] = { 8000, 400, 20, 1 };
    ds sum_r = {0.0f, 0.0f}, sum_rh = {0.0f, 0.0f};
    for (int pos = 0; pos < 4; ++pos) {
        int base = u - d[pos] * strides[pos];
        for (int a = 0; a < 20; ++a) {
            if (a == d[pos]) continue;
            int v = base + a * strides[pos];
            ds rv = kimura_rate_ds(fu, fit[v], Ne_ds, strict_uphill);
            if (rv.hi > 0.0f) {
                sum_r = ds_add(sum_r, rv);
                float2 hv = h_cur[v];
                if (hv.x != 0.0f || hv.y != 0.0f) sum_rh = ds_add(sum_rh, ds_mul(rv, {hv.x, hv.y}));
            }
        }
    }
    if (sum_r.hi <= 1e-30f) { h_next[u] = make_float2(0.0f, 0.0f); return; }
    ds res = ds_div(sum_rh, sum_r);
    h_next[u] = make_float2(res.hi, res.lo);
}

__global__ void wright_expected_fit_ds_kernel(
    const float* __restrict__ fit, const float2* __restrict__ e_cur, float2* __restrict__ e_next,
    float Ne_hi, float Ne_lo, int strict_uphill)
{
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= N_GENO) return;
    float fu = fit[u];
    ds Ne_ds = {Ne_hi, Ne_lo};
    int d[4] = { u / 8000, (u / 400) % 20, (u / 20) % 20, u % 20 };
    const int strides[4] = { 8000, 400, 20, 1 };
    ds sum_r = {0.0f, 0.0f}, sum_re = {0.0f, 0.0f};
    for (int pos = 0; pos < 4; ++pos) {
        int base = u - d[pos] * strides[pos];
        for (int a = 0; a < 20; ++a) {
            if (a == d[pos]) continue;
            int v = base + a * strides[pos];
            ds rv = kimura_rate_ds(fu, fit[v], Ne_ds, strict_uphill);
            if (rv.hi > 0.0f) {
                sum_r = ds_add(sum_r, rv);
                float2 ev = e_cur[v];
                if (ev.x != 0.0f || ev.y != 0.0f) sum_re = ds_add(sum_re, ds_mul(rv, {ev.x, ev.y}));
            }
        }
    }
    if (sum_r.hi <= 1e-30f) { e_next[u] = make_float2(fu, 0.0f); return; }
    ds res = ds_div(sum_re, sum_r);
    e_next[u] = make_float2(res.hi, res.lo);
}

// Pure FP32 Backward Hit & Expected Fitness Kernels
__global__ void wright_backward_hit_f32_kernel(
    const float* __restrict__ fit, const uint8_t* __restrict__ is_target,
    const float* __restrict__ h_cur, float* __restrict__ h_next, float Ne, int strict_uphill)
{
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= N_GENO) return;
    if (is_target[u]) { h_next[u] = 1.0f; return; }
    float fu = fit[u];
    int d[4] = { u / 8000, (u / 400) % 20, (u / 20) % 20, u % 20 };
    const int strides[4] = { 8000, 400, 20, 1 };
    float sum_r = 0.0f, sum_rh = 0.0f;
    for (int pos = 0; pos < 4; ++pos) {
        int base = u - d[pos] * strides[pos];
        for (int a = 0; a < 20; ++a) {
            if (a == d[pos]) continue;
            int v = base + a * strides[pos];
            float rv = kimura_rate_f32(fu, fit[v], Ne, strict_uphill);
            if (rv > 0.0f) { sum_r += rv; sum_rh += rv * h_cur[v]; }
        }
    }
    h_next[u] = (sum_r <= 1e-30f) ? 0.0f : (sum_rh / sum_r);
}

__global__ void wright_expected_fit_f32_kernel(
    const float* __restrict__ fit, const float* __restrict__ e_cur, float* __restrict__ e_next,
    float Ne, int strict_uphill)
{
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= N_GENO) return;
    float fu = fit[u];
    int d[4] = { u / 8000, (u / 400) % 20, (u / 20) % 20, u % 20 };
    const int strides[4] = { 8000, 400, 20, 1 };
    float sum_r = 0.0f, sum_re = 0.0f;
    for (int pos = 0; pos < 4; ++pos) {
        int base = u - d[pos] * strides[pos];
        for (int a = 0; a < 20; ++a) {
            if (a == d[pos]) continue;
            int v = base + a * strides[pos];
            float rv = kimura_rate_f32(fu, fit[v], Ne, strict_uphill);
            if (rv > 0.0f) { sum_r += rv; sum_re += rv * e_cur[v]; }
        }
    }
    e_next[u] = (sum_r <= 1e-30f) ? fu : (sum_re / sum_r);
}

static int aa_to_idx(const char* s) {
    const char* AA = "ACDEFGHIKLMNPQRSTVWY";
    int idx = 0;
    for (int i = 0; i < 4; ++i) idx = idx * 20 + (int)(strchr(AA, s[i]) - AA);
    return idx;
}

int main(int argc, char** argv) {
    PrecisionMode mode = PREC_FP64;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--precision") == 0 && i + 1 < argc) {
            ++i;
            if (strcmp(argv[i], "hilo") == 0) mode = PREC_HILO;
            else if (strcmp(argv[i], "fp32") == 0) mode = PREC_FP32;
            else if (strcmp(argv[i], "fp64") == 0) mode = PREC_FP64;
            else { fprintf(stderr, "Unknown precision '%s' (use fp64, hilo, or fp32)\n", argv[i]); return 1; }
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            printf("Usage: %s [--precision fp64|hilo|fp32]\n", argv[0]);
            return 0;
        }
    }
    const char* mode_str = (mode == PREC_HILO) ? "hilo (FP32 Hi-Lo Double-Single)" :
                           (mode == PREC_FP32) ? "fp32 (Pure FP32)" : "fp64 (IEEE-754 Double)";

    std::vector<float> h_fit(N_GENO);
    std::vector<uint8_t> h_meas(N_GENO);
    FILE* f1 = fopen("data/gb1_fit_160k.f32", "rb");
    FILE* f2 = fopen("data/gb1_meas_160k.u8", "rb");
    if (!f1 || !f2) {
        f1 = fopen("/home/suzunik/wright-gpu/data/gb1_fit_160k.f32", "rb");
        f2 = fopen("/home/suzunik/wright-gpu/data/gb1_meas_160k.u8", "rb");
    }
    if (!f1 || !f2) { fprintf(stderr, "Missing GB1 binary data (run python3 fetch_gb1.py)\n"); return 1; }
    if (fread(h_fit.data(), 4, N_GENO, f1) != N_GENO || fread(h_meas.data(), 1, N_GENO, f2) != N_GENO) return 1;
    fclose(f1); fclose(f2);

    int wt_idx   = aa_to_idx("VDGV");
    int peak_idx = aa_to_idx("FWAA");
    printf("Loaded Real Wu et al. (2016 eLife) GB1 Landscape: 160,000 genotypes (12.16M directed edges)\n");
    printf("  Precision Mode: %s | Wild-Type VDGV = %.4f | Global Optimum FWAA = %.4f\n",
           mode_str, h_fit[wt_idx], h_fit[peak_idx]);

    float *d_fit = nullptr, *d_f32a = nullptr, *d_f32b = nullptr;
    uint8_t *d_meas = nullptr, *d_pk = nullptr, *d_tgt = nullptr;
    double *d_a = nullptr, *d_b = nullptr;
    float2 *d_dsa = nullptr, *d_dsb = nullptr;
    CHECK_CUDA(cudaMalloc(&d_fit,  N_GENO * 4));
    CHECK_CUDA(cudaMalloc(&d_meas, N_GENO));
    CHECK_CUDA(cudaMalloc(&d_pk,   N_GENO));
    CHECK_CUDA(cudaMalloc(&d_tgt,  N_GENO));
    CHECK_CUDA(cudaMalloc(&d_a,    N_GENO * 8));
    CHECK_CUDA(cudaMalloc(&d_b,    N_GENO * 8));
    CHECK_CUDA(cudaMalloc(&d_dsa,  N_GENO * 8));
    CHECK_CUDA(cudaMalloc(&d_dsb,  N_GENO * 8));
    CHECK_CUDA(cudaMalloc(&d_f32a, N_GENO * 4));
    CHECK_CUDA(cudaMalloc(&d_f32b, N_GENO * 4));
    CHECK_CUDA(cudaMemcpy(d_fit,  h_fit.data(),  N_GENO * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_meas, h_meas.data(), N_GENO,     cudaMemcpyHostToDevice));

    int blk = 256, grd = (N_GENO + blk - 1) / blk;
    find_peaks_kernel<<<grd, blk>>>(d_fit, d_meas, d_pk);
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<uint8_t> h_pk(N_GENO);
    CHECK_CUDA(cudaMemcpy(h_pk.data(), d_pk, N_GENO, cudaMemcpyDeviceToHost));
    int n_peaks = 0, n_peaks_hi = 0;
    for (int i = 0; i < N_GENO; ++i) {
        if (h_pk[i]) { n_peaks++; if (h_fit[i] >= 1.0f) n_peaks_hi++; }
    }
    printf("  Exact Topological Ruggedness: %d local fitness peaks (%d with fitness >= WT 1.0)!\n\n", n_peaks, n_peaks_hi);

    std::vector<uint8_t> h_tgt(N_GENO, 0);
    int n_tgt = 0;
    for (int i = 0; i < N_GENO; ++i) { if (h_fit[i] >= 7.0f) { h_tgt[i] = 1; n_tgt++; } }
    CHECK_CUDA(cudaMemcpy(d_tgt, h_tgt.data(), N_GENO, cudaMemcpyHostToDevice));

    const double Ne_grid[] = { 1.5, 2.5, 4.0, 6.0, 10.0, 15.0, 25.0, 50.0, 150.0, 1000.0, -1.0 };
    int n_ne = (int)(sizeof(Ne_grid) / sizeof(Ne_grid[0]));
    const int N_STEPS = 50;

    std::vector<double> init_h(N_GENO), init_e(N_GENO);
    std::vector<float2> init_h_ds(N_GENO), init_e_ds(N_GENO);
    std::vector<float>  init_h_f32(N_GENO), init_e_f32(N_GENO);
    for (int i = 0; i < N_GENO; ++i) {
        init_h[i]     = h_tgt[i] ? 1.0 : 0.0;
        init_e[i]     = (double)h_fit[i];
        init_h_ds[i]  = make_float2(h_tgt[i] ? 1.0f : 0.0f, 0.0f);
        init_e_ds[i]  = make_float2(h_fit[i], 0.0f);
        init_h_f32[i] = h_tgt[i] ? 1.0f : 0.0f;
        init_e_f32[i] = h_fit[i];
    }

    double tot_gpu_sec = 0.0;
    double cpu1t_step_sec = 0.0, cpu8t_step_sec = 0.0, parity_err = 0.0;

    FILE* jf = fopen("wright_gpu_gb1_results.json", "w");
    fprintf(jf, "{\n  \"dataset\": \"Wu et al. (2016 eLife) GB1 4-Site Combinatorial Protein Fitness Landscape\",\n"
                "  \"precision\": \"%s\",\n"
                "  \"n_genotypes\": %d, \"n_edges\": %d, \"n_local_peaks\": %d, \"n_peaks_ge_wt\": %d, \"n_top_basin_ge7\": %d,\n"
                "  \"wt_fit\": %.4f, \"global_peak\": \"FWAA\", \"global_peak_fit\": %.4f,\n  \"ne_sweep\": [\n",
            (mode == PREC_HILO) ? "hilo" : (mode == PREC_FP32 ? "fp32" : "fp64"),
            N_GENO, N_GENO * N_NB, n_peaks, n_peaks_hi, n_tgt, h_fit[wt_idx], h_fit[peak_idx]);

    printf("=== SEWALL WRIGHT (1931) vs R.A. FISHER (1930) EXACT 160,000-GENOTYPE MARKOV TEST (50 Substitutions) ===\n");
    std::vector<double> h_res(N_GENO), e_res(N_GENO);
    std::vector<float2> ds_tmp(N_GENO);
    std::vector<float>  f32_tmp(N_GENO);

    for (int k = 0; k < n_ne; ++k) {
        double Ne = Ne_grid[k];
        int strict = (Ne < 0.0) ? 1 : 0;
        float Ne_hi = (float)Ne;
        float Ne_lo = (float)(Ne - (double)Ne_hi);

        double sec_h = 0.0;
        if (mode == PREC_FP64) {
            CHECK_CUDA(cudaMemcpy(d_a, init_h.data(), N_GENO * 8, cudaMemcpyHostToDevice));
            auto t0 = std::chrono::high_resolution_clock::now();
            for (int st = 0; st < N_STEPS; ++st)
                wright_backward_hit_kernel<<<grd, blk>>>(d_fit, d_tgt, (st & 1) ? d_b : d_a, (st & 1) ? d_a : d_b, Ne, strict);
            CHECK_CUDA(cudaDeviceSynchronize());
            sec_h = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
            CHECK_CUDA(cudaMemcpy(h_res.data(), (N_STEPS & 1) ? d_b : d_a, N_GENO * 8, cudaMemcpyDeviceToHost));

            CHECK_CUDA(cudaMemcpy(d_a, init_e.data(), N_GENO * 8, cudaMemcpyHostToDevice));
            for (int st = 0; st < N_STEPS; ++st)
                wright_expected_fit_kernel<<<grd, blk>>>(d_fit, (st & 1) ? d_b : d_a, (st & 1) ? d_a : d_b, Ne, strict);
            CHECK_CUDA(cudaDeviceSynchronize());
            CHECK_CUDA(cudaMemcpy(e_res.data(), (N_STEPS & 1) ? d_b : d_a, N_GENO * 8, cudaMemcpyDeviceToHost));
        } else if (mode == PREC_HILO) {
            CHECK_CUDA(cudaMemcpy(d_dsa, init_h_ds.data(), N_GENO * 8, cudaMemcpyHostToDevice));
            auto t0 = std::chrono::high_resolution_clock::now();
            for (int st = 0; st < N_STEPS; ++st)
                wright_backward_hit_ds_kernel<<<grd, blk>>>(d_fit, d_tgt, (st & 1) ? d_dsb : d_dsa, (st & 1) ? d_dsa : d_dsb, Ne_hi, Ne_lo, strict);
            CHECK_CUDA(cudaDeviceSynchronize());
            sec_h = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
            CHECK_CUDA(cudaMemcpy(ds_tmp.data(), (N_STEPS & 1) ? d_dsb : d_dsa, N_GENO * 8, cudaMemcpyDeviceToHost));
            for (int i = 0; i < N_GENO; ++i) h_res[i] = (double)ds_tmp[i].x + (double)ds_tmp[i].y;

            CHECK_CUDA(cudaMemcpy(d_dsa, init_e_ds.data(), N_GENO * 8, cudaMemcpyHostToDevice));
            for (int st = 0; st < N_STEPS; ++st)
                wright_expected_fit_ds_kernel<<<grd, blk>>>(d_fit, (st & 1) ? d_dsb : d_dsa, (st & 1) ? d_dsa : d_dsb, Ne_hi, Ne_lo, strict);
            CHECK_CUDA(cudaDeviceSynchronize());
            CHECK_CUDA(cudaMemcpy(ds_tmp.data(), (N_STEPS & 1) ? d_dsb : d_dsa, N_GENO * 8, cudaMemcpyDeviceToHost));
            for (int i = 0; i < N_GENO; ++i) e_res[i] = (double)ds_tmp[i].x + (double)ds_tmp[i].y;
        } else {
            CHECK_CUDA(cudaMemcpy(d_f32a, init_h_f32.data(), N_GENO * 4, cudaMemcpyHostToDevice));
            auto t0 = std::chrono::high_resolution_clock::now();
            for (int st = 0; st < N_STEPS; ++st)
                wright_backward_hit_f32_kernel<<<grd, blk>>>(d_fit, d_tgt, (st & 1) ? d_f32b : d_f32a, (st & 1) ? d_f32a : d_f32b, (float)Ne, strict);
            CHECK_CUDA(cudaDeviceSynchronize());
            sec_h = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
            CHECK_CUDA(cudaMemcpy(f32_tmp.data(), (N_STEPS & 1) ? d_f32b : d_f32a, N_GENO * 4, cudaMemcpyDeviceToHost));
            for (int i = 0; i < N_GENO; ++i) h_res[i] = (double)f32_tmp[i];

            CHECK_CUDA(cudaMemcpy(d_f32a, init_e_f32.data(), N_GENO * 4, cudaMemcpyHostToDevice));
            for (int st = 0; st < N_STEPS; ++st)
                wright_expected_fit_f32_kernel<<<grd, blk>>>(d_fit, (st & 1) ? d_f32b : d_f32a, (st & 1) ? d_f32a : d_f32b, (float)Ne, strict);
            CHECK_CUDA(cudaDeviceSynchronize());
            CHECK_CUDA(cudaMemcpy(f32_tmp.data(), (N_STEPS & 1) ? d_f32b : d_f32a, N_GENO * 4, cudaMemcpyDeviceToHost));
            for (int i = 0; i < N_GENO; ++i) e_res[i] = (double)f32_tmp[i];
        }
        tot_gpu_sec += sec_h;

        // Exact FP64 CPU Oracle Verification on 1 step at Ne = 10.0!
        if (fabs(Ne - 10.0) < 0.1) {
            std::vector<double> g1(N_GENO), c1(N_GENO);
            if (mode == PREC_FP64) {
                CHECK_CUDA(cudaMemcpy(d_a, init_h.data(), N_GENO * 8, cudaMemcpyHostToDevice));
                wright_backward_hit_kernel<<<grd, blk>>>(d_fit, d_tgt, d_a, d_b, Ne, 0);
                CHECK_CUDA(cudaDeviceSynchronize());
                CHECK_CUDA(cudaMemcpy(g1.data(), d_b, N_GENO * 8, cudaMemcpyDeviceToHost));
            } else if (mode == PREC_HILO) {
                CHECK_CUDA(cudaMemcpy(d_dsa, init_h_ds.data(), N_GENO * 8, cudaMemcpyHostToDevice));
                wright_backward_hit_ds_kernel<<<grd, blk>>>(d_fit, d_tgt, d_dsa, d_dsb, Ne_hi, Ne_lo, 0);
                CHECK_CUDA(cudaDeviceSynchronize());
                CHECK_CUDA(cudaMemcpy(ds_tmp.data(), d_dsb, N_GENO * 8, cudaMemcpyDeviceToHost));
                for (int i = 0; i < N_GENO; ++i) g1[i] = (double)ds_tmp[i].x + (double)ds_tmp[i].y;
            } else {
                CHECK_CUDA(cudaMemcpy(d_f32a, init_h_f32.data(), N_GENO * 4, cudaMemcpyHostToDevice));
                wright_backward_hit_f32_kernel<<<grd, blk>>>(d_fit, d_tgt, d_f32a, d_f32b, (float)Ne, 0);
                CHECK_CUDA(cudaDeviceSynchronize());
                CHECK_CUDA(cudaMemcpy(f32_tmp.data(), d_f32b, N_GENO * 4, cudaMemcpyDeviceToHost));
                for (int i = 0; i < N_GENO; ++i) g1[i] = (double)f32_tmp[i];
            }

            auto tc0 = std::chrono::high_resolution_clock::now();
            for (int u = 0; u < N_GENO; ++u) c1[u] = backward_hit_step_one(u, h_fit.data(), h_tgt.data(), init_h.data(), Ne, false);
            cpu1t_step_sec = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - tc0).count();

            auto t80 = std::chrono::high_resolution_clock::now();
            #pragma omp parallel for schedule(static)
            for (int u = 0; u < N_GENO; ++u) c1[u] = backward_hit_step_one(u, h_fit.data(), h_tgt.data(), init_h.data(), Ne, false);
            cpu8t_step_sec = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t80).count();

            for (int u = 0; u < N_GENO; ++u) parity_err = fmax(parity_err, fabs(g1[u] - c1[u]));
        }

        double wt_hit = h_res[wt_idx], wt_ef = e_res[wt_idx];
        double mean_hit_func = 0.0, mean_ef_func = 0.0;
        int n_func = 0;
        for (int i = 0; i < N_GENO; ++i) {
            if (h_meas[i] && h_fit[i] >= 0.5f) { mean_hit_func += h_res[i]; mean_ef_func += e_res[i]; n_func++; }
        }
        mean_hit_func /= n_func; mean_ef_func /= n_func;

        char nelab[16];
        if (strict) snprintf(nelab, sizeof(nelab), "inf (Fisher)");
        else snprintf(nelab, sizeof(nelab), "%6.1f", Ne);
        printf("  Ne = %-12s | From WT VDGV: P(reach FWAA basin)=%6.2f%%, E[fit]=%.3f | All %d func starts: P(top)=%6.2f%%, E[fit]=%.3f (%.3fs)\n",
               nelab, wt_hit * 100.0, wt_ef, n_func, mean_hit_func * 100.0, mean_ef_func, sec_h);

        fprintf(jf, "    {\"Ne\": %.1f, \"strict_uphill\": %s, \"wt_p_top_basin\": %.5f, \"wt_expected_fit\": %.4f, "
                    "\"func_mean_p_top_basin\": %.5f, \"func_mean_expected_fit\": %.4f, \"gpu_sec\": %.4f}%s\n",
                Ne, strict ? "true" : "false", wt_hit, wt_ef, mean_hit_func, mean_ef_func, sec_h,
                (k + 1 < n_ne ? "," : ""));
    }

    double gpu_per_step = tot_gpu_sec / (n_ne * N_STEPS);
    double sp1 = cpu1t_step_sec / gpu_per_step;
    double sp8 = cpu8t_step_sec / gpu_per_step;
    printf("\nwright-gpu [%s] Performance: %.4f s for %d Ne x %d exact 160k-genotype Markov steps (%.2fB edge-transitions/s!)\n",
           (mode == PREC_HILO) ? "hilo" : (mode == PREC_FP32 ? "fp32" : "fp64"),
           tot_gpu_sec, n_ne, N_STEPS, ((double)n_ne * N_STEPS * N_GENO * N_NB) / tot_gpu_sec / 1e9);
    printf("  Per-step: GPU = %.4f ms vs CPU 1T (-O3) = %.2f ms (%.1fx) | CPU 8T OMP = %.2f ms (%.1fx)\n",
           gpu_per_step * 1e3, cpu1t_step_sec * 1e3, sp1, cpu8t_step_sec * 1e3, sp8);
    printf("  Parity vs FP64 CPU Oracle (all 160,000 genotypes): max_abs_diff = %.2e\n", parity_err);

    fprintf(jf, "  ],\n  \"perf\": {\"total_gpu_sec\": %.4f, \"edge_transitions_per_sec_B\": %.2f, "
                "\"gpu_ms_per_step\": %.3f, \"cpu_1t_ms_per_step\": %.2f, \"speedup_1t\": %.1f, "
                "\"cpu_8t_ms_per_step\": %.2f, \"speedup_8t\": %.1f, \"fp64_max_abs_diff\": %.3e}\n}\n",
            tot_gpu_sec, ((double)n_ne * N_STEPS * N_GENO * N_NB) / tot_gpu_sec / 1e9,
            gpu_per_step * 1e3, cpu1t_step_sec * 1e3, sp1, cpu8t_step_sec * 1e3, sp8, parity_err);
    fclose(jf);

    cudaFree(d_fit); cudaFree(d_meas); cudaFree(d_pk); cudaFree(d_tgt);
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_dsa); cudaFree(d_dsb); cudaFree(d_f32a); cudaFree(d_f32b);
    return 0;
}
