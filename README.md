> [!WARNING]
> **Experimental GPU Acceleration Demo — Not a Source of Truth**
>
> This repository is a **research prototype and proof-of-concept demonstrating GPU/CUDA speedup potential**. It has **not** been formally validated for clinical, diagnostic, operational, or production scientific use — please **do not** use it as a sole source of truth or for medical, clinical, or mission-critical decisions.
>
> I'd love to explore **independent validation, edge-case testing, and comparisons against reference CPU pipelines** — if you're a domain expert or researcher interested in verifying or extending these results, please open an issue or PR!

# wright-gpu

**Zero-dependency CUDA C++17 FP64 Exact Markov Chain Engine Testing Sewall Wright (1931) Shifting Balance vs. R.A. Fisher (1930) Uphill Selection Across All 160,000 Real Protein G (`GB1`) Variants.**

## Why This Exists
For nearly a century, evolutionary biology has debated **Sewall Wright's (1931) Shifting Balance Theory** (finite-population genetic drift helps evolving populations escape inferior local fitness peaks by crossing deleterious fitness valleys) versus **R.A. Fisher's (1930) Fundamental Theorem** (large populations climb smoothly via strict uphill selection). Historically, exact Markov transition dynamics across realistic combinatorial sequence spaces ($20^L$ proteins) were intractable, forcing simplified 2-locus models or small-sample simulations.

`wright-gpu` computes **exact FP64 sparse Kimura fixation-probability Markov chains** directly over the complete combinatorial wet-lab landscape of **Wu et al. (*eLife* 2016)** — all **`20^4 = 160,000` Protein G `GB1` 4-site variants** (`149,361` experimentally measured variants, **`12.16 million`** directed single-mutation edges) — across an entire logarithmic sweep of effective population sizes $N_e \in [1.5, 1000]$ plus the exact $N_e \to \infty$ Fisherian limit.

## Result on the Complete 160,000-Variant GB1 Wet-Lab Landscape (RTX 2070)
- **Empirical Landscape Ruggedness (Wu et al. 2016 *eLife*):** Wild-Type `VDGV` (`fitness = 1.000`), global optimum `FWAA` (`fitness = 8.762`), and **`31` exact local fitness peaks** trapping greedy adaptation.
- **Sewall Wright (1931) Quantitative Proof:**
  - Starting from Wild-Type `VDGV`, strict uphill Fisherian selection ($N_e \to \infty$) reaches the global-optimum `FWAA` basin (`fitness ≥ 7.0`) in 50 mutational steps only **`4.38%`** of the time (**`>95.6%`** trapped on inferior local peaks).
  - Finite-population **Sewall Wright drift ($N_e = 1.5$)** **more than doubles (`2.24×`)** the exact hitting probability to **`9.82%`** — and even large finite populations ($N_e = 1,000$) gain **`+56%`** (`6.83%`) via nearly-neutral epistatic bridges.
- **Throughput & Exact Verification (RTX 2070 — 3 Precision Modes):**

| Precision Flag | Total Time (550 Steps) | Throughput | Speedup vs C++ `-O3` 1T / 8T | Exact Parity vs FP64 CPU |
| :--- | :---: | :---: | :---: | :---: |
| `--precision fp64` *(default)* | `4.91 s` | `1.36B` edges/s | `47.4×` / `9.9×` | `1.11e-16` |
| `--precision hilo` *(0 `.f64` ops!)* | **`0.99 s`** | **`6.77B` edges/s** | **`250.5×` / `43.7×`** | **`9.77e-15`** *(50-step max `3.46e-14`)* |
| `--precision fp32` | **`0.21 s`** | **`32.59B` edges/s** | **`1,195×` / `285.6×`** | `8.41e-08` *(50-step max `7.32e-07`)* |

  *On consumer RTX GPUs (`1/32`-rate hardware FP64), `--precision hilo` uses IEEE-754 `__fadd_rn`/`__fmaf_rn` Double-Single arithmetic (`float2`) + a pure-FP32 Hi-Lo `ds_expm1()` (`0` `.f64` PTX instructions) to achieve a **~5–6× wall-clock speedup over FP64** while preserving ~14–15 decimal digits of precision.*

## Build & Run
```bash
make
python3 fetch_gb1.py          # Downloads & parses official Wu et al. (2016 eLife) 160k GB1 dataset
./wright_gpu                  # Default IEEE-754 FP64
./wright_gpu --precision hilo # FP32 Hi-Lo Double-Single (~5-6x faster on RTX, ~1e-14 parity!)
./wright_gpu --precision fp32 # Pure FP32 (~24x faster on RTX, ~1e-7 parity)
```

## References & License
- Dataset: **Wu, Dai, Olson, Lloyd-Smith & Sun (2016)**, *"Adaptation in protein fitness landscapes is facilitated by indirect paths"*, *eLife* 5:e16965 (CC-BY 4.0).
- Theory: **Wright (1931)** (*Genetics*), **Fisher (1930)** (*The Genetical Theory of Natural Selection*), **Kimura (1962)** (*Genetics*).
- Licensed under **MIT License** — see [`LICENSE`](LICENSE).
