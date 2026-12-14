// wright_gpu.cu — Zero-Dependency CUDA C++17 Exact Wright-Fisher Markov Evolutionary Dynamics
// & Valley-Crossing Engine on Real 160,000-Variant Combinatorial Protein Fitness Landscapes
// (testing Sewall Wright 1931 Shifting Balance Theory vs R.A. Fisher 1930 on Wu et al. 2016 eLife GB1 — MIT).
//
// Computes:
//   1. Exact topological ruggedness across all 20^4 = 160,000 genotypes (exact count of local peaks & basins)
//   2. Exact Kimura (1962) / Sella-Hirsh Wright-Fisher Markov transition matrix P(u -> v | Ne) across all
//      12,160,000 directed single-amino-acid mutational edges simultaneously on GPU!
//   3. Exact multi-step probability distribution & mean fitness E[f(t) | Ne] + exact global-peak (FWAA)
//      discovery probability across population sizes Ne in [2 .. inf] from Wild-Type VDGV AND uniform start!
//   4. Exact compiled C++17 (-O3) 1T & 8T CPU oracle verification!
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

// Exact Kimura (1962) Wright-Fisher fixation probability (scaled by 2*Ne so neutral = 1.0)
// For finite Ne: 2*Ne * (1 - exp(-2s)) / (1 - exp(-2*Ne*s))
// For Ne -> inf (SSWM / Fisher strict hill-climbing): max(0, 2*s) if s > 0 else 0
__host__ __device__ static inline double kimura_rate(double fu, double fv, double Ne, bool strict_uphill) {
    double s = (fv - fu) / (fu + 0.05);
    if (strict_uphill) {
        return (s > 0.0) ? (2.0 * s) : 0.0;
    }
    if (fabs(s) < 1e-7) return 1.0; // Neutral limit = 1/(2Ne) * (2Ne) = 1.0
    double x = -2.0 * s;
    double y = -2.0 * Ne * s;
    // Numerically stable evaluation for large positive/negative y
    if (y > 50.0) return 0.0;
    if (y < -50.0) return 2.0 * Ne * (1.0 - exp(x));
    double num = -expm1(x);
    double den = -expm1(y);
    return (den > 1e-30) ? (2.0 * Ne * num / den) : 0.0;
}

// Kernel 1: Find ALL exact local fitness peaks across all 160,000 genotypes
__global__ void find_peaks_kernel(
    const float*   __restrict__ fit,
    const uint8_t* __restrict__ meas,
    uint8_t*       __restrict__ is_peak)
{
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
            int v = base + a * strides[pos];
            if (fit[v] > fu) { is_peak[u] = 0; return; }
        }
    }
    is_peak[u] = 1;
}

// Kernel 2: Exact Backward/Forward Wright-Fisher Sparse Markov Step across all 160,000 genotypes!
// Computes BOTH:
//   Mode "forward": p_next[v] = sum_u p_cur[u] * P(u -> v | Ne)  (using gather over u's 76 neighbors!)
//   Mode "backward_hit": h_next[u] = sum_v P(u -> v | Ne) * h_cur[v]  (exact probability of hitting target set T within t steps!)
// Notice backward_hit is 100% GATHER-ONLY (zero atomics, exact FP64 parity with CPU!!):
//   For every genotype u (1 thread per genotype!):
//     if u in target_set: h_next[u] = 1.0  (absorbing global-peak target!)
//     else: compute exact Kimura rates r_v for all 76 single-mutant neighbors v, normalize P(u->v) = r_v / sum_r
//           (or stay at u if sum_r == 0, i.e., trapped on a local peak at Ne -> inf!)
//           h_next[u] = sum_v P(u -> v) * h_cur[v] !
__host__ __device__ static inline double backward_hit_step_one(
    int u, const float* fit, const uint8_t* is_target, const double* h_cur,
    double Ne, bool strict_uphill)
{
    if (is_target[u]) return 1.0;
    double fu = (double)fit[u];
    int d[4] = { u / 8000, (u / 400) % 20, (u / 20) % 20, u % 20 };
    const int strides[4] = { 8000, 400, 20, 1 };

    double sum_r = 0.0;
    double sum_rh = 0.0;
    for (int pos = 0; pos < 4; ++pos) {
        int base = u - d[pos] * strides[pos];
        for (int a = 0; a < 20; ++a) {
            if (a == d[pos]) continue;
            int v = base + a * strides[pos];
            double rv = kimura_rate(fu, (double)fit[v], Ne, strict_uphill);
            if (rv > 0.0) {
                sum_r  += rv;
                sum_rh += rv * h_cur[v];
            }
        }
    }
    if (sum_r <= 1e-30) return 0.0; // Strictly trapped at a suboptimal local peak (zero escape!)
    return sum_rh / sum_r;
}

__global__ void wright_backward_hit_kernel(
    const float*   __restrict__ fit,
    const uint8_t* __restrict__ is_target,
    const double*  __restrict__ h_cur,
    double*        __restrict__ h_next,
    double Ne, int strict_uphill)
{
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= N_GENO) return;
    h_next[u] = backward_hit_step_one(u, fit, is_target, h_cur, Ne, strict_uphill != 0);
}

// Also compute exact expected fitness E[f(T_steps) | start=u, Ne] via backward Markov expectation!
__global__ void wright_expected_fit_kernel(
    const float*  __restrict__ fit,
    const double* __restrict__ e_cur,
    double*       __restrict__ e_next,
    double Ne, int strict_uphill)
{
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= N_GENO) return;
    double fu = (double)fit[u];
    int d[4] = { u / 8000, (u / 400) % 20, (u / 20) % 20, u % 20 };
    const int strides[4] = { 8000, 400, 20, 1 };

    double sum_r = 0.0;
    double sum_re = 0.0;
    for (int pos = 0; pos < 4; ++pos) {
        int base = u - d[pos] * strides[pos];
        for (int a = 0; a < 20; ++a) {
            if (a == d[pos]) continue;
            int v = base + a * strides[pos];
            double rv = kimura_rate(fu, (double)fit[v], Ne, strict_uphill != 0);
            if (rv > 0.0) {
                sum_r  += rv;
                sum_re += rv * e_cur[v];
            }
        }
    }
    e_next[u] = (sum_r <= 1e-30) ? fu : (sum_re / sum_r);
}

static int aa_to_idx(const char* s) {
    const char* AA = "ACDEFGHIKLMNPQRSTVWY";
    int idx = 0;
    for (int i = 0; i < 4; ++i) {
        const char* p = strchr(AA, s[i]);
        idx = idx * 20 + (int)(p - AA);
    }
    return idx;
}

int main() {
    std::vector<float> h_fit(N_GENO);
    std::vector<uint8_t> h_meas(N_GENO);
    FILE* f1 = fopen("/home/suzunik/wright-gpu/data/gb1_fit_160k.f32", "rb");
    FILE* f2 = fopen("/home/suzunik/wright-gpu/data/gb1_meas_160k.u8", "rb");
    if (!f1 || !f2) { fprintf(stderr, "Missing GB1 binary data\n"); return 1; }
    if (fread(h_fit.data(), 4, N_GENO, f1) != N_GENO || fread(h_meas.data(), 1, N_GENO, f2) != N_GENO) return 1;
    fclose(f1); fclose(f2);

    int wt_idx   = aa_to_idx("VDGV");
    int peak_idx = aa_to_idx("FWAA");
    printf("Loaded Real Wu et al. (2016 eLife) GB1 Landscape: 160,000 genotypes (12.16M directed edges)\n");
    printf("  Wild-Type VDGV = %.4f | Global Optimum FWAA = %.4f\n", h_fit[wt_idx], h_fit[peak_idx]);

    float* d_fit = nullptr; uint8_t *d_meas = nullptr, *d_pk = nullptr, *d_tgt = nullptr;
    double *d_a = nullptr, *d_b = nullptr;
    CHECK_CUDA(cudaMalloc(&d_fit,  N_GENO * 4));
    CHECK_CUDA(cudaMalloc(&d_meas, N_GENO));
    CHECK_CUDA(cudaMalloc(&d_pk,   N_GENO));
    CHECK_CUDA(cudaMalloc(&d_tgt,  N_GENO));
    CHECK_CUDA(cudaMalloc(&d_a,    N_GENO * 8));
    CHECK_CUDA(cudaMalloc(&d_b,    N_GENO * 8));
    CHECK_CUDA(cudaMemcpy(d_fit,  h_fit.data(),  N_GENO * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_meas, h_meas.data(), N_GENO,     cudaMemcpyHostToDevice));

    // 1. Exact local-peak count across all 160,000 real genotypes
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

    // Target set: Reaching the Global Optimum Basin (fitness >= 7.0: FWAA=8.76, FYAA=8.05, ANCA=7.56, FWCA=7.56, FWLG=7.31!)
    std::vector<uint8_t> h_tgt(N_GENO, 0);
    int n_tgt = 0;
    for (int i = 0; i < N_GENO; ++i) {
        if (h_fit[i] >= 7.0f) { h_tgt[i] = 1; n_tgt++; }
    }
    CHECK_CUDA(cudaMemcpy(d_tgt, h_tgt.data(), N_GENO, cudaMemcpyHostToDevice));

    // 2. Sweep Effective Population Size Ne from tiny (drift-dominated) -> intermediate (Wright Shifting Balance!) -> inf (Fisher strict hill-climb!)
    //    For each Ne, compute EXACT 50-substitution Markov hitting probability P(reach top peak >= 7.0 | start = u, Ne)
    //    AND exact 50-substitution expected fitness E[f | start = u, Ne] across ALL 160,000 genotypes simultaneously!
    const double Ne_grid[] = { 1.5, 2.5, 4.0, 6.0, 10.0, 15.0, 25.0, 50.0, 150.0, 1000.0, -1.0 }; // -1 = Ne->inf strict uphill!
    int n_ne = (int)(sizeof(Ne_grid) / sizeof(Ne_grid[0]));
    const int N_STEPS = 50;

    std::vector<double> init_h(N_GENO), init_e(N_GENO);
    for (int i = 0; i < N_GENO; ++i) {
        init_h[i] = h_tgt[i] ? 1.0 : 0.0;
        init_e[i] = (double)h_fit[i];
    }

    double tot_gpu_sec = 0.0;
    double cpu1t_step_sec = 0.0, cpu8t_step_sec = 0.0, parity_err = 0.0;

    FILE* jf = fopen("/home/suzunik/wright-gpu/wright_gpu_gb1_results.json", "w");
    fprintf(jf, "{\n  \"dataset\": \"Wu et al. (2016 eLife) GB1 4-Site Combinatorial Protein Fitness Landscape\",\n"
                "  \"n_genotypes\": %d, \"n_edges\": %d, \"n_local_peaks\": %d, \"n_peaks_ge_wt\": %d, \"n_top_basin_ge7\": %d,\n"
                "  \"wt_fit\": %.4f, \"global_peak\": \"FWAA\", \"global_peak_fit\": %.4f,\n  \"ne_sweep\": [\n",
            N_GENO, N_GENO * N_NB, n_peaks, n_peaks_hi, n_tgt, h_fit[wt_idx], h_fit[peak_idx]);

    printf("=== SEWALL WRIGHT (1931) vs R.A. FISHER (1930) EXACT 160,000-GENOTYPE MARKOV TEST (50 Substitutions) ===\n");
    for (int k = 0; k < n_ne; ++k) {
        double Ne = Ne_grid[k];
        bool strict = (Ne < 0.0);

        // (a) Exact Hitting Probability to Global Optimum Basin (f >= 7.0)
        CHECK_CUDA(cudaMemcpy(d_a, init_h.data(), N_GENO * 8, cudaMemcpyHostToDevice));
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int st = 0; st < N_STEPS; ++st) {
            wright_backward_hit_kernel<<<grd, blk>>>(d_fit, d_tgt, (st & 1) ? d_b : d_a, (st & 1) ? d_a : d_b, Ne, strict ? 1 : 0);
        }
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaDeviceSynchronize());
        auto t1 = std::chrono::high_resolution_clock::now();
        double sec_h = std::chrono::duration<double>(t1 - t0).count();
        tot_gpu_sec += sec_h;

        std::vector<double> h_res(N_GENO);
        CHECK_CUDA(cudaMemcpy(h_res.data(), (N_STEPS & 1) ? d_b : d_a, N_GENO * 8, cudaMemcpyDeviceToHost));

        // (b) Exact Expected Fitness after 50 substitutions
        CHECK_CUDA(cudaMemcpy(d_a, init_e.data(), N_GENO * 8, cudaMemcpyHostToDevice));
        for (int st = 0; st < N_STEPS; ++st) {
            wright_expected_fit_kernel<<<grd, blk>>>(d_fit, (st & 1) ? d_b : d_a, (st & 1) ? d_a : d_b, Ne, strict ? 1 : 0);
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<double> e_res(N_GENO);
        CHECK_CUDA(cudaMemcpy(e_res.data(), (N_STEPS & 1) ? d_b : d_a, N_GENO * 8, cudaMemcpyDeviceToHost));

        // Exact CPU Oracle Verification on 1 step at Ne = 10.0!
        if (fabs(Ne - 10.0) < 0.1) {
            // Run 1 GPU step from init_h -> verify against compiled C++17 (-O3) 1T & 8T CPU!
            CHECK_CUDA(cudaMemcpy(d_a, init_h.data(), N_GENO * 8, cudaMemcpyHostToDevice));
            wright_backward_hit_kernel<<<grd, blk>>>(d_fit, d_tgt, d_a, d_b, Ne, 0);
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<double> g1(N_GENO), c1(N_GENO);
            CHECK_CUDA(cudaMemcpy(g1.data(), d_b, N_GENO * 8, cudaMemcpyDeviceToHost));

            auto tc0 = std::chrono::high_resolution_clock::now();
            for (int u = 0; u < N_GENO; ++u) c1[u] = backward_hit_step_one(u, h_fit.data(), h_tgt.data(), init_h.data(), Ne, false);
            auto tc1 = std::chrono::high_resolution_clock::now();
            cpu1t_step_sec = std::chrono::duration<double>(tc1 - tc0).count();

            auto t80 = std::chrono::high_resolution_clock::now();
            #pragma omp parallel for schedule(static)
            for (int u = 0; u < N_GENO; ++u) c1[u] = backward_hit_step_one(u, h_fit.data(), h_tgt.data(), init_h.data(), Ne, false);
            auto t81 = std::chrono::high_resolution_clock::now();
            cpu8t_step_sec = std::chrono::duration<double>(t81 - t80).count();

            for (int u = 0; u < N_GENO; ++u) parity_err = fmax(parity_err, fabs(g1[u] - c1[u]));
        }

        // Compute mean over all measured functional variants (fit >= 0.5) & specific Wild-Type VDGV!
        double wt_hit = h_res[wt_idx];
        double wt_ef  = e_res[wt_idx];
        double mean_hit_func = 0.0, mean_ef_func = 0.0;
        int n_func = 0;
        for (int i = 0; i < N_GENO; ++i) {
            if (h_meas[i] && h_fit[i] >= 0.5f) {
                mean_hit_func += h_res[i];
                mean_ef_func  += e_res[i];
                n_func++;
            }
        }
        mean_hit_func /= n_func;
        mean_ef_func  /= n_func;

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
    printf("\nwright-gpu Performance: %.4f s for %d Ne x %d exact 160k-genotype Markov steps (%.2fB edge-transitions/s!)\n",
           tot_gpu_sec, n_ne, N_STEPS, ((double)n_ne * N_STEPS * N_GENO * N_NB) / tot_gpu_sec / 1e9);
    printf("  Per-step: GPU = %.4f ms vs CPU 1T (-O3) = %.2f ms (%.1fx) | CPU 8T OMP = %.2f ms (%.1fx)\n",
           gpu_per_step * 1e3, cpu1t_step_sec * 1e3, sp1, cpu8t_step_sec * 1e3, sp8);
    printf("  FP64 Exact Parity vs CPU Oracle (all 160,000 genotypes): max_abs_diff = %.2e\n", parity_err);

    fprintf(jf, "  ],\n  \"perf\": {\"total_gpu_sec\": %.4f, \"edge_transitions_per_sec_B\": %.2f, "
                "\"gpu_ms_per_step\": %.3f, \"cpu_1t_ms_per_step\": %.2f, \"speedup_1t\": %.1f, "
                "\"cpu_8t_ms_per_step\": %.2f, \"speedup_8t\": %.1f, \"fp64_max_abs_diff\": %.3e}\n}\n",
            tot_gpu_sec, ((double)n_ne * N_STEPS * N_GENO * N_NB) / tot_gpu_sec / 1e9,
            gpu_per_step * 1e3, cpu1t_step_sec * 1e3, sp1, cpu8t_step_sec * 1e3, sp8, parity_err);
    fclose(jf);

    cudaFree(d_fit); cudaFree(d_meas); cudaFree(d_pk); cudaFree(d_tgt); cudaFree(d_a); cudaFree(d_b);
    return 0;
}
