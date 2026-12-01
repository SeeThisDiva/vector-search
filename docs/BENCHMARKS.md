# Benchmark Results

Detailed benchmark tables and empirical analysis for `vector-search` across exact baselines, `SIFT1M` parameter sweeps, metadata-filtered search, scalar/product quantization, and head-to-head comparisons against FAISS `IndexHNSWFlat`.

All numbers below trace to committed JSON artifacts under [`results/`](../results/) and are cross-checked by [`bench/python/scripts/check_claims.py`](../bench/python/scripts/check_claims.py) against [`results/CLAIMS.md`](../results/CLAIMS.md).

---

## 1. Test Environment & Measurement Controls

| Property | Value | Source |
|---|---|---|
| CPU | `12th Gen Intel(R) Core(TM) i7-12650H` (`16 logical cores`: 6 P-cores + 4 E-cores) | [`results/sift1m/sift1m_1m_report.json`](../results/sift1m/sift1m_1m_report.json) |
| System RAM / OS | `15.78 GB` usable (`15.8 GB RAM`), `windows/x86_64`, `balanced` power plan | [`results/sift1m/sift1m_1m_report.json`](../results/sift1m/sift1m_1m_report.json) |
| Rust Profile | `--release` (`opt-level = 3, lto = "thin", codegen-units = 1`), default target (SSE2 baseline, `#![forbid(unsafe_code)]`, `std`-only) | [`Cargo.toml`](../Cargo.toml) |
| FAISS Baseline Wheel | `faiss-cpu 1.15.1`, `SIMDLevel_NONE` (`avx2_available: false`, Windows SSE2 wheel) | [`results/compare/faiss_n1000000_C2.json`](../results/compare/faiss_n1000000_C2.json) |
| Affinity & RSS Protocol | P-core pin (`0x0004`), 1 warmup + 3–5 timed reps, isolated child-process `PeakWorkingSet64` | [`docs/design-notes/benchmark-methodology.md`](design-notes/benchmark-methodology.md) |

> **Important disclosure:** Current head-to-head numbers reflect Windows `x86_64` with stock `faiss-cpu 1.15.1` built with `SIMD=NONE` (no AVX2) and default `rustc` targets. A Linux AVX2 + `hnswlib` + `RUSTFLAGS="-C target-cpu=native"` runner is wired at [`bench/scripts/run_linux_compare.sh`](../bench/scripts/run_linux_compare.sh); Linux measurements will be added separately once collected on Linux hardware.

---

## 2. Exact Baseline, `SIFT1M` Scaling & Compact Adjacency

### 2.1 Exact Baseline & 10k `siftsmall` ([`siftsmall_10k.json`](../results/sift1m/siftsmall_10k.json))

- **Exact Brute-Force (`10,000` base x `128`-d `f32`, `100` queries, `k = 10`):** `4,033.2 QPS`, `p50 = 0.244 ms`, `p95 = 0.264 ms`, `p99 = 0.317 ms`, `100.00%` self-recall and official Texmex alignment (`1000/1000`).
- **HNSW (`M=16, efC=100, seed=42`, build `1.41 s`, top layer `3`, entry `#3015`):** reaches `98.6%` Recall@10 at `efSearch=20` (`0.027 ms` mean, `0.037 ms` p99, `9.1x` speedup over exact scan).

| `efSearch` | `10` | `20` | `50` | `100` | `200` |
|---|---:|---:|---:|---:|---:|
| Recall@10 | `95.1%` | `98.6%` | `100.0%` | `100.0%` | `100.0%` |
| Mean / p99 (ms) | `0.018` / `0.027` | `0.027` / `0.037` | `0.057` / `0.082` | `0.096` / `0.135` | `0.165` / `0.242` |
| Speedup vs Exact | `13.5x` | `9.1x` | `4.4x` | `2.6x` | `1.5x` |

### 2.2 Isolated Multi-Scale Profile & `SIFT1M` `efSearch` Sweep

Source: [`results/sift1m/multi_scale_profile.json`](../results/sift1m/multi_scale_profile.json), [`results/sift1m/sift1m_1m_report.json`](../results/sift1m/sift1m_1m_report.json), and golden fingerprint fixtures [`results/sift1m/golden_10k.json`](../results/sift1m/golden_10k.json) (`0x7eb9ba68df12b0a0`) & [`results/sift1m/golden_100k.json`](../results/sift1m/golden_100k.json) (`0x80af03bd7aebaade`).

| Scale (`N`) | Build Time (s) | Build QPS | Isolated Peak RSS (MiB) | Graph-Only (B/vec) | Graph Total (B/vec) | Total Footprint (B/vec) | Recall@10 (`ef=50`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `10,000` | `1.494` | `6,693.9` | `11.94` | `146.96` | `150.96` | `662.96` | `99.750%` |
| `100,000` | `28.564` | `3,500.9` | `69.21` | `145.57` | `149.57` | `661.57` | `98.140%` |
| `1,000,000` | `493.783` | `2,025.2` | `646.05` | `148.91` | `152.91` | `664.91` | `94.703%` |

| `efSearch` (1M `M=16, efC=100`, 5 reps) | Recall@10 | Mean (ms) | Mean Spread (ms) | p50 (ms) | p99 (ms) | p99 Spread (ms) | Median QPS |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `10` | `73.315%` | `0.100` | `0.007` | `0.097` | `0.175` | `0.020` | `9,942.1` |
| `20` | `84.949%` | `0.153` | `0.003` | `0.150` | `0.255` | `0.013` | `6,523.0` |
| `50` | `94.703%` | `0.299` | `0.030` | `0.299` | `0.477` | `0.270` | `3,344.9` |
| `100` | `98.061%` | `0.490` | `0.033` | `0.501` | `0.723` | `0.096` | `2,040.4` |
| `200` | `99.376%` | `0.828` | `0.035` | `0.861` | `1.177` | `0.098` | `1,208.0` |

- **Official GT cross-check (first 100 queries via `ExactKnn`):** `999/1000` ID match (`991` exact rank matches, 1 integer $L_2^2$ distance tie), `100%` bounded top-10 distance compliance (`sift1m_1m_report.json`).

### 2.3 Compact `u32` Adjacency & Instrumented Build Profile

Source: [`results/sift1m/sift1m_1m_instrumented.json`](../results/sift1m/sift1m_1m_instrumented.json), [`results/sift1m/sift1m_1m_report.json`](../results/sift1m/sift1m_1m_report.json), and [`results/sift1m/ablation_no_keep_pruned_1m.json`](../results/sift1m/ablation_no_keep_pruned_1m.json).

- **Compact `u32` Arena Impact:** Replacing per-node `Vec<Vec<u32>>` neighbor lists with flat `layer0` + sparse `upper_arena` storage reduced 1M graph-only memory from `338.67 B/vector` to `148.91 B/vector` (`56.0%` reduction; `142.01 MiB` graph-only, `145.83 MiB` incl. `4 B/vec` visited tags) and cut Peak RSS from `845.75 MiB` to `646.05 MiB` (`199.7 MiB` reduction), while keeping top layer `5`, entry point `#829262`, and graph fingerprint `0x44044886c62bca5e` bit-identical.
- **1M Build Distance-Eval Breakdown (`--features instrument`):** Building 1M vectors executed `3,744,913,479` total distance evaluations (`3,744.91` per insert):
  - `search_layer`: `1,715,511,861` evals (`45.8%`), `5,111,179` calls, `403.01 s` (`78.83%` of build time — pointer-chasing L3/DRAM latency bound).
  - `shrink` (reverse-edge pruning): `1,747,274,139` evals (`46.7%`), `7,564,342` calls, `72.57 s` (`14.19%` of build time — contiguous node neighborhood cache hits).
  - `heuristic`: `282,127,479` evals (`7.5%`), `8,631,013` calls, `24.56 s` (`4.80%` of build time).
- **Shrink Backfill Ablation:** Disabling reverse-edge pruned backfill (`--no-keep-pruned-shrink`) cuts 1M build time from `493.8 s` (`2,025.2 vec/s`) to `415.1 s` (`2,409.2 vec/s`), motivating the `C2-nkp` control in Section 6.

---

## 3. Hyperparameter Sweep & Pareto Frontier

A 23-configuration sweep (`M in {8, 12, 16, 24, 32, 48}`, `efConstruction in {40, 100, 200, 400}` with `efC >= M`) was run at `100k` ([`scale_100000_m8_efc100.json`](../results/sweep/scale_100000_m8_efc100.json): `ef=100` recall `0.97911`; [`scale_100000_m16_efc100.json`](../results/sweep/scale_100000_m16_efc100.json): `0.99367`; [`scale_100000_m32_efc200.json`](../results/sweep/scale_100000_m32_efc200.json): `0.99939`), and 4 Pareto configurations were measured at `1M` (`5` timed passes, P-core `0x0004`, [`results/sweep/summary.json`](../results/sweep/summary.json)):

| 1M Config | Source | Build (s / vec/s) | Graph Memory | Peak RSS | `ef=10 / 50 / 100 / 200 / 600` Recall@10 | Single-Thread QPS | p99 Latency (ms) |
|---|---|---:|---:|---:|---|---|---|
| `M=8, efC=100` *(Low RAM / Max QPS)* | [`scale_1000000_m8_efc100.json`](../results/sweep/scale_1000000_m8_efc100.json) | `266.541 s` / `3,751.8` | `85.44 B/vec` (`81.5 MiB`) | `583.42 MiB` | `0.57222` / `0.86072` / `0.93304` / `0.97330` / `0.99470` | `20,150.7` / `6,743.3` / `3,861.6` / `2,071.0` / `781.7` | `0.0830` / `0.2109` / `0.3390` / `0.6434` / `1.6119` |
| `M=16, efC=100` *(Standard)* | [`scale_1000000_m16_efc100.json`](../results/sweep/scale_1000000_m16_efc100.json) | `450.301 s` / `2,220.7` | `148.91 B/vec` (`142.0 MiB`) | `647.26 MiB` | `0.73315` / `0.94703` / `0.98061` / `0.99376` / `0.99804` | `12,711.7` / `4,209.0` / `2,383.9` / `1,296.0` / `515.5` | `0.1284` / `0.3230` / `0.5515` / `1.0673` / `2.6370` |
| `M=32, efC=200` *(High Recall)* | [`scale_1000000_m32_efc200.json`](../results/sweep/scale_1000000_m32_efc200.json) | `1,288.897 s` / `775.9` | `272.33 B/vec` (`259.7 MiB`) | `767.40 MiB` | `0.84614` / `0.98278` / `0.99572` / `0.99881` / `0.99944` | `7,953.7` / `2,579.7` / `1,476.8` / `842.2` / `348.6` | `0.2041` / `0.5304` / `0.9404` / `1.6854` / `4.2463` |
| `M=48, efC=400` *(Saturated)* | [`scale_1000000_m48_efc400.json`](../results/sweep/scale_1000000_m48_efc400.json) | `2,827.980 s` / `353.6` | `402.42 B/vec` (`383.8 MiB`) | `889.69 MiB` | `0.89372` / `0.99165` / `0.99803` / `0.99922` / `0.99944` | `5,905.2` / `1,918.8` / `1,110.1` / `643.9` / `273.0` | `0.2685` / `0.7254` / `1.2947` / `2.3104` / `5.7290` |

- **Scale effect (`100k -> 1M`):** Graph bytes per vector stay essentially scale-invariant (`81.9 -> 85.4`, `145.6 -> 148.9`, `273.4 -> 272.3`), while `ef=50` recall at `M=16, efC=100` drops from `0.98019` (`100k`) to `0.94703` (`1M`), requiring `efSearch=100..150` at 1M to hold `>= 98%` recall.

---

## 4. Metadata-Filtered Search & Selectivity Crossover

Compares `S1_post_filter` (`overfetch_cap = 4,096`, plus uncapped `K'_max = N` for $\sigma \ge 0.05$), `S2_in_traversal` (unmodified graph + bridge-node routing), and `S3_pre_filter` (`DenseBitset` exact scan) across 12 selectivities $\sigma \in [0.0005, 0.50]$ under independent Bernoulli (Mode A) and cluster-correlated Voronoi (Mode B) predicates (`M=16, efC=100, k=10, reps=5`).

### 4.1 Cost Model & Matched-Recall Crossover Selectivity $\sigma^*$

Microbenchmarked primitives ([`results/filtered/microbench_cost.json`](../results/filtered/microbench_cost.json)): `t_word = 0.3042 ns` per 64-bit bitset word, `t_cand = 23.878 ns` per matching candidate (`dim=128, k=10`). Crossover summaries ([`summary_n100000.json`](../results/filtered/summary_n100000.json), [`summary_n1000000.json`](../results/filtered/summary_n1000000.json)):

| Scale ($N$) | Metadata Mode | Crossover $\sigma^*$ (`R@10 >= 0.95`) | Bracket | Shift / Empirical Observation |
|---:|---|---:|---|---|
| `100,000` | Mode A (`independent`) | `0.079149` | `[0.075, 0.10]` | `S2_ef20` (`R@10 >= 0.99` crossover identical) |
| `1,000,000` | Mode A (`independent`) | `0.023799` | `[0.020, 0.035]` | `3.33x` leftward shift vs 100k; at `0.035` [`cell_n1000000_independent_s0.035000.json`](../results/filtered/cell_n1000000_independent_s0.035000.json), `S2_ef20` hits `92.37 QPS` (`R@10=0.990700`) vs `S3` `55.38 QPS`; at `0.50` ([`cell_n1000000_independent_s0.500000.json`](../results/filtered/cell_n1000000_independent_s0.500000.json)), `S2_ef50` hits `1,328.34 QPS` (`83.9x` vs `S3` `15.84 QPS`) |
| `100,000` | Mode B (`correlated`) | `0.252372` | `[0.20, 0.50]` | `S2` transitions from `ef=400` to `ef=50` |
| `1,000,000` | Mode B (`correlated`) | `0.120868` | `[0.10, 0.20]` | `2.09x` leftward shift vs 100k (`~5.1x` higher than 1M Mode A); `S3` wins for $\sigma \le 0.10$ (`1.0000` recall, `0%` under-fill) |

All 24 `1M` cell files (`results/filtered/cell_n1000000_{correlated,independent}_s{0.000500,0.001000,0.002000,0.005000,0.010000,0.020000,0.035000,0.050000,0.075000,0.100000,0.200000,0.500000}.json`) feed [`plot_filter_collapse.py`](../bench/python/scripts/plot_filter_collapse.py).

### 4.2 Why Post-Filtering Collapses & Key `1M` Cells

| `1M` Workload (`ef=100`) | `S1_cap4096` R@10 / `p99` (`cap%`) | `S1_uncap` R@10 / `p99` | `S2` R@10 / `p99` (`<k%`) | `S3` `DenseBitset` R@10 / `p99` | Source Cell JSON |
|---|---|---|---|---|---|
| Mode A, $\sigma=0.0005$ | `0.2110` (`100.0%` capped) | — | — | `1.0000` | [`cell_n1000000_independent_s0.000500.json`](../results/filtered/cell_n1000000_independent_s0.000500.json) |
| Mode A, $\sigma=0.001$ | `0.4220` / `54.718 ms` (`98.7%`) | — | `0.7753` / `183.791 ms` (`34.0%`) | `1.0000` / `0.250 ms` (`0%`) | [`cell_n1000000_independent_s0.001000.json`](../results/filtered/cell_n1000000_independent_s0.001000.json) |
| Mode A, $\sigma=0.01$ | `0.9977` (`0.0%` capped) | — | — | `1.0000` | [`cell_n1000000_independent_s0.010000.json`](../results/filtered/cell_n1000000_independent_s0.010000.json) |
| Mode B, $\sigma=0.01$ | `0.2197` / `27.558 ms` (`79.7%`) | — | `0.2923` / `96.721 ms` (`71.3%`) | `1.0000` / `2.585 ms` (`0%`) | [`cell_n1000000_correlated_s0.010000.json`](../results/filtered/cell_n1000000_correlated_s0.010000.json) |
| Mode B, $\sigma=0.05$ | `0.4482` | `0.9938` (`183.4 ms`, `5.45 QPS`) | `0.7860` (`ef=600` max) | `1.0000` (`131.50 QPS`) | [`cell_n1000000_correlated_s0.050000.json`](../results/filtered/cell_n1000000_correlated_s0.050000.json) |
| Mode B, $\sigma=0.075$ | `0.5539` / `47.658 ms` (`47.3%`) | `0.9880` / `2,619.118 ms` (`3.17 QPS`) | `0.6643` / `127.462 ms` (`34.2%`) | `1.0000` / `13.106 ms` (`0%`) | [`cell_n1000000_correlated_s0.075000.json`](../results/filtered/cell_n1000000_correlated_s0.075000.json) |
| Mode B, $\sigma=0.50$ | `0.9635` / `6.636 ms` (`0.0%`) | `0.9635` / `6.629 ms` | `0.9882` / `6.393 ms` (`0.0%`) | `1.0000` / `60.197 ms` (`0%`) | [`cell_n1000000_correlated_s0.500000.json`](../results/filtered/cell_n1000000_correlated_s0.500000.json) |

### 4.3 Sensitivity Analysis (`H_max`, Over-Fetch $\gamma$, and Opaque `eval_limit`)

Sources: [`results/filtered/sensitivity_n100000.json`](../results/filtered/sensitivity_n100000.json) and [`results/filtered/sensitivity_n1000000.json`](../results/filtered/sensitivity_n1000000.json):
- **Bridge-Hop Budget $H_{\max}$ (`1M` `ef=100`, $\sigma=0.001$):** Sweeping `H_max in {1, 3, 10} * ef` on independent predicates improves `S2` recall from `0.3000 -> 0.8046 -> 0.9920` (at `11.8 -> 121.8 ms` mean latency). On correlated Mode B (`0.001`), even `10 * ef` caps at `0.2548` because matching clusters are disconnected in Layer 0 — confirming pre-filter `S3` is required for sparse correlated predicates.
- **Over-Fetch Factor $\gamma$ (1M correlated $\sigma=0.01$):** Sweeping $\gamma \in \{\text{formula}, 1, 2, 5\}$ stalls uniformly at `0.2288–0.2304` recall (`79.4%` cap hit at `4,096`), proving cap starvation cannot be fixed by inflating $\gamma$.
- **Opaque Predicate `eval_limit = 16,384` Guardrail:** Preserves `Recall@10 = 0.998500` on 1M independent $\sigma=0.10$ (`1.0%` limit hit vs `69.0%` at `limit = 10,000`) while cutting runaway 1M correlated $\sigma=0.01$ evaluation worst-case (`196,017 -> 16,384` evals) and slashing `p99` from `53.729 ms` to `4.797 ms` (`11.20x` tail bound). At `100k` (`sensitivity_n100000.json`), `16,384` preserves `0.9913` (`ef=100`) and bounds `1.0` exact brute probes safely.

---

## 5. Vector Quantization (`SQ8` & `PQ16`/`PQ32`)

All quantized structures in [`src/quantized/`](../src/quantized/mod.rs) leave [`src/hnsw/`](../src/hnsw/mod.rs) `f32` paths untouched (`0x80af03bd7aebaade` at 100k, `0x44044886c62bca5e` at 1M).

### 5.1 Distance Kernel Microbenchmark ([`microbench_kernels.json`](../results/quantized/microbench_kernels.json))

| Kernel (`4,096` x `128`-d, 200k evals) | Bytes/Vec | Median (`ns/eval`) | Speedup vs `f32` | Std Max Rel Error | Adversarial Offset Abs Error | Disposition |
|---|---:|---:|---:|---:|---:|---|
| `f32_l2_squared` | `512` | `39.6600` | `1.00x` | exact ref | exact ref | Baseline |
| `sq8_query_shifted` **(Way A)** | `128` | `47.1285` | `0.84x` | `1.7156e-7` | `4.6115e-5` | **Selected Default** (zero cancellation) |
| `sq8_norm_expanded` *(Way B)* | `132` | `36.9335` | `1.07x` (`1.2760x` Way A) | `3.9406e-6` | `63.9910` | **Rejected** (`1.39e6x` adversarial cancellation error) |
| `pq16_adc` *(16x256 LUT)* | `16` | `9.8310` | `4.03x` | — | — | Selected for `PQ16` |
| `pq32_adc` *(32x256 LUT)* | `32` | `20.1700` | `1.97x` | — | — | Selected for `PQ32` |

### 5.2 `1M` & `100k` Quantization Arms

Sources: [`summary_n100000.json`](../results/quantized/summary_n100000.json), [`summary_n1000000.json`](../results/quantized/summary_n1000000.json), and per-arm files `arm_n{100000,1000000}_*.json`:

| `1M` Arm (`M=16, efC=100` unless noted) | Payload (`B/vec`) | Build / Query RSS (`MiB`) | Ceiling (`ef=600`) | `ef=100` R@10 / QPS / `p99` | Highlight | Source JSON |
|---|---:|---:|---:|---|---|---|
| `f32_m16` *(2-core sharded ref)* | `660.91` | `642.71` / `642.71` | `0.99804` | `0.98061` / `1,676.2` / `1.1951 ms` | Reference baseline | [`arm_n1000000_f32_m16.json`](../results/quantized/arm_n1000000_f32_m16.json) |
| `sq8_only_f32graph` | `272.54` (`-58.8%`) | `778.37` / `276.02` (`-57.1%`) | `0.98764` | `0.97196` / `2,256.4` / `0.6402 ms` | `-58.8%` RAM payload; `1,619.8 QPS` @ `R>=0.98` | [`arm_n1000000_sq8_only_f32graph.json`](../results/quantized/arm_n1000000_sq8_only_f32graph.json) |
| `sq8_only_qbuild` *(streaming)* | `272.54` (`-58.8%`) | `277.29` (`-64.4%`) / `276.18` | `0.98767` | `0.97220` / `2,145.2` / `0.6740 ms` | `< 300 MiB` build & query RSS; matches `f32graph` (`+0.00024` @ `ef=100`) | [`arm_n1000000_sq8_only_qbuild.json`](../results/quantized/arm_n1000000_sq8_only_qbuild.json) |
| `sq8_rerank_f32graph` (`R=20`..`FB`) | `784.54` (`+18.7%`) | `778.41` / `778.41` | `0.99804` | `0.98060` / `2,172.2` / `0.6256 ms` | `R=20` recovers `100%` of `f32` recall | [`arm_n1000000_sq8_rerank_f32graph.json`](../results/quantized/arm_n1000000_sq8_rerank_f32graph.json) |
| `sq8_only_m32` (`M=32, efC=200`) | `400.28` (`-39.4%`) | `1,022.15` / `398.04` | `0.98898` | `0.98567` / `939.7` / `6.3654 ms`\* | `+3.38 pp` @ `ef=50` vs `M=16` | [`arm_n1000000_sq8_only_m32.json`](../results/quantized/arm_n1000000_sq8_only_m32.json) |
| `pq16_only_f32graph` | `160.67` (`-75.7%`) | `779.20` / `169.55` (`-73.6%`) | `0.54520` *(pk)* | `0.54429` / `4,181.3` / `0.3587 ms` | Extreme RAM compression (`89.96%` graph) | [`arm_n1000000_pq16_only_f32graph.json`](../results/quantized/arm_n1000000_pq16_only_f32graph.json) |
| `pq32_only_f32graph` | `176.67` (`-73.3%`) | `768.55` / `184.67` (`-71.3%`) | `0.72305` | `0.71898` / `2,207.7` / `1.2880 ms` | Unreranked PQ saturates near `0.72` | [`arm_n1000000_pq32_only_f32graph.json`](../results/quantized/arm_n1000000_pq32_only_f32graph.json) |
| `pq16_rerank_f32graph` | `672.67` (`+1.8%`) | `778.37` / `778.37` | `0.99675` (`FB`) | `0.95032` / `3,978.2` / `0.3356 ms` | `R>=0.99`: `1,553.9 QPS` (`+27.0%`) / `0.8536 ms` (`-40.2%`) | [`arm_n1000000_pq16_rerank_f32graph.json`](../results/quantized/arm_n1000000_pq16_rerank_f32graph.json) |
| `pq32_rerank_f32graph` | `688.67` (`+4.2%`) | `778.41` / `778.41` | `0.99762` (`FB`) | `0.97643` / `2,338.8` / `0.5911 ms` | `R>=0.995`: `994.0 QPS` (`+49.8%` vs sharded `f32_m16`) | [`arm_n1000000_pq32_rerank_f32graph.json`](../results/quantized/arm_n1000000_pq32_rerank_f32graph.json) |

- **100k Arm Summary (`620.80 s` build + `4,025.75 s` sweep across 11 arms vs 1M `244.06` core-min sharded across 9 arms):** [`arm_n100000_f32_m16.json`](../results/quantized/arm_n100000_f32_m16.json) (`657.57 B/vec`, `74.95 MiB`), [`arm_n100000_sq8_only_f32graph.json`](../results/quantized/arm_n100000_sq8_only_f32graph.json) (`272.55 B/vec`, `38.61 MiB`, `0.987780` ceiling), [`arm_n100000_sq8_only_qbuild.json`](../results/quantized/arm_n100000_sq8_only_qbuild.json) (`48.90 MiB` build RSS, `0x3ba635aefd6d2449`, `0.987760` ceiling), [`arm_n100000_sq8_rerank_f32graph.json`](../results/quantized/arm_n100000_sq8_rerank_f32graph.json) (`0.993700`–`0.997120`), [`arm_n100000_sq8_only_m32.json`](../results/quantized/arm_n100000_sq8_only_m32.json) (`400.22 B/vec`, `51.06 MiB`, `0.990600` ceiling, `0xa57cab3db2d6766f`), [`arm_n100000_sq8_rerank_m32.json`](../results/quantized/arm_n100000_sq8_rerank_m32.json) (`912.22 B/vec`, `0.999380`–`0.999990`), [`arm_n100000_pq16_only_f32graph.json`](../results/quantized/arm_n100000_pq16_only_f32graph.json) (`161.84 B/vec`, `28.13 MiB`, `0.615190` peak), [`arm_n100000_pq16_only_qbuild.json`](../results/quantized/arm_n100000_pq16_only_qbuild.json) (`28.32 MiB`, `0x7328beaf5527e6d4`, `0.616130`), [`arm_n100000_pq32_only_f32graph.json`](../results/quantized/arm_n100000_pq32_only_f32graph.json) (`177.84 B/vec`, `29.22 MiB`, `0.764610`), [`arm_n100000_pq16_rerank_f32graph.json`](../results/quantized/arm_n100000_pq16_rerank_f32graph.json) (`673.84 B/vec`, `+40.9%` QPS `5,269.0` vs `3,738.9` @ `R>=0.99`, `0.997260` ceiling), [`arm_n100000_pq32_rerank_f32graph.json`](../results/quantized/arm_n100000_pq32_rerank_f32graph.json) (`689.84 B/vec`, `0.99178` / `5,449.6 QPS` @ `ef=100, R=100`).
- \* *Note:* 2-P-core sharding under Windows `balanced` power caused memory-bus contention on `f32_m16` and tail jitter on `1M sq8_only_m32`.

---

## 6. Head-to-Head vs FAISS `IndexHNSWFlat` (Windows SSE2 Baseline)

All 22 run files and [`matched_recall_summary.json`](../results/compare/matched_recall_summary.json) compare `#![forbid(unsafe_code)]` Rust `HnswIndex` against PyPI `faiss-cpu 1.15.1` (`SIMDLevel_NONE`, SSE2 baseline).

### 6.1 Single-Thread Build, Graph Footprint & Isolated Peak RSS

Sources: `results/compare/{rust,faiss}_n{100000,1000000}_{C1,C2,C3}.json`, `rust_n{100000,1000000}_C2-nkp.json`, and multi-thread `*_C2_t{6,16}.json`:

| Scale | Config (`T=1` unless noted) | Build Time (Rust vs FAISS `s`) | Graph-Only (`B/vec`) | Isolated Peak RSS (Rust vs FAISS `MiB`) |
|---:|---|---|---|---|
| `100k` | `C1` (`M=8, efC=100`) | `18.163` vs `18.040` | `81.90` vs `80.55` | `75.96` vs `167.89` (`-91.93 MiB`) |
| `100k` | `C2` (`M=16, efC=100`) | `29.926` vs `20.368` | `145.57` vs `144.25` | `82.11` vs `174.00` (`-91.89 MiB`) |
| `100k` | `C2-nkp` (`keep_pruned_shrink=false`) | `22.876` (`-23.56%`) | `145.57` | `81.99` |
| `100k` | `C3` (`M=32, efC=200`) | `79.651` vs `41.807` | `273.41` vs `272.09` | `93.68` vs `186.09` (`-92.41 MiB`) |
| `100k` | `C2` (`T=6` `0x0555` / `T=16` `0xffff`) | `26.977` (1T) vs `4.116` (`T=6`) / `3.339` (`T=16`, `8.96x` vs `0x0004`) | `145.57` vs `144.25` | `95.23` vs `174.34` (`T=16`) |
| `1M` | `C1` (`M=8, efC=100`) | `313.285` vs `277.695` | `85.44` vs `80.57` | `594.31` vs `1,118.32` (`-524.01 MiB`) |
| `1M` | `C2` (`M=16, efC=100`) | `625.665`\* vs `404.120` | `148.91` vs `144.26` | `654.53` vs `1,180.04` (`-525.51 MiB`) |
| `1M` | `C2-nkp` (`keep_pruned_shrink=false`) | `428.827` (`-31.46%`) | `148.91` | `654.32` |
| `1M` | `C3` (`M=32, efC=200`) | `1,562.147` vs `782.080` | `272.33` vs `272.11` | `776.42` vs `1,301.15` (`-524.73 MiB`) |
| `1M` | `C2` (`T=6` `0x0555` / `T=16` `0xffff`) | `526.070` / `520.115` (1T) vs `99.225` (`T=6`) / `76.360` (`T=16`, `8.19x` vs `0x0004`) | `148.91` vs `144.26` | `673.78` / `719.87` vs `1,185.52` / `1,196.62` |

*\* Concurrent P-core pairing (`0x0004`/`0x0400`) under Windows `balanced` power inflated paired `1M C2` build compared to solo Phase 4 `450.301 s`.*

### 6.2 Matched-Recall Throughput & Tail-Latency Ratios (`Mode 1` QPS & `Mode 2` p99)

Ratios $> 1.0\text{x}$ favor Rust (`Rust QPS / FAISS QPS` or `FAISS p99 / Rust p99`), evaluated strictly without extrapolation ([`results/compare/matched_recall_summary.json`](../results/compare/matched_recall_summary.json)):

| Workload (`Mode 1` QPS Ratio / `Mode 2` p99 Ratio) | `R* = 0.90` | `R* = 0.95` | `R* = 0.98` | `R* = 0.99` | `R* = 0.995` |
|---|---:|---:|---:|---:|---:|
| `100k C1` (`M=8`) | `0.8655x` | `0.9058x` | `1.0392x` | `1.1562x` (`1.1213x` p99) | `1.2582x` (`1.1671x` p99) |
| `100k C2` (`M=16`, default) | `0.7159x` | `0.7552x` | `0.7987x` | `0.7955x` | `0.7039x` |
| `100k C2-nkp` (`no backfill`) | `0.7568x` | `0.8016x` | `0.8552x` | `0.9208x` | `0.9772x` |
| `100k C3` (`M=32`) | *out of range* (`0.90974` min) | `0.7045x` | `0.7368x` | `0.7850x` | `0.8255x` |
| `1M C1` (`M=8`) | `0.8121x` (`1.1956x` p99) | `0.9224x` (`0.9984x` p99) | `1.2546x` (`1.3793x` p99) | *FAISS caps at `0.98955`* | *FAISS caps at `0.98955`* |
| `1M C2` (`M=16`, default) | `0.6539x` | `0.6334x` | `0.6241x` | `0.6618x` | `0.6781x` (`1.2278x` p99) |
| `1M C2-nkp` (`no backfill`) | `0.7648x` (`1.1524x` p99) | `0.7845x` (`1.6258x` p99) | `0.8539x` | `0.9279x` (`1.4113x` p99) | `1.0371x` (`1.5661x` p99) |
| `1M C3` (`M=32`) | `0.5023x` | `0.5870x` | `0.7058x` | `0.6921x` | `0.7223x` |
| `100k C2` Multi-Thread (`T=6` / `T=16`) | `T=6`: `0.8991x`..`0.6827x` | `T=16`: `0.6547x`..`0.9736x`..`0.8136x` | — | — | `T=16`: `86.2k..23.3k` QPS |
| `1M C2` Multi-Thread `T=6` (`0x0555`) | `0.8884x` | `0.8731x` | `0.9393x` | `0.8746x` | `0.9163x` |
| `1M C2` Multi-Thread `T=16` (`0xffff`) | `0.8351x` | `0.8838x` | `0.8856x` | `0.9054x` | `0.8738x` (`ef=600`: `2590.72` vs `2580.75`) |

- **Why `C2-nkp` closes the default `C2` gap:** Default `HnswIndex` sets `keep_pruned_shrink = true`, backfilling reverse-edge shrink lists and creating denser Layer-0 neighborhoods that cost more distance evaluations per hop. Setting `keep_pruned_shrink = Some(false)` matches FAISS's `shrink_neighbor_list` behavior, recovers `0.99914` max recall at `1M` (vs `0.99872` for FAISS `C2`), and puts Rust ahead at `R*=0.995` (`1,107.94` vs `1,068.30` QPS; `1.5661x` lower `p99`).
- **FFI Overhead & Memory-Hierarchy Scaling (`100k -> 1M`):** FAISS Mode 2 per-query SWIG `ffi_delta_us` medians are `6.3050 us/q` (`100k`), `7.9195 us/q` (`1M`), and `7.0058 us/q` overall (vs Rust `0.0000 us/q` and `-0.4528` / `0.0272 us/q` `Instant::now()` tax) — `12x–100x` smaller than claimed `p99` margins (`95.6–766.2 us`). Moving from `100k` (`48.8 MiB`) to `1M` (`488.3 MiB`, `>20x` the `24 MiB` L3 cache) multiplies FAISS `ndis/q` by `1.17x–1.62x` and `ns/ndis` by `1.26x–1.53x` (`ef <= 100`).
- **Complete retained comparison JSON set:** [`rust_n100000_C1.json`](../results/compare/rust_n100000_C1.json), [`rust_n100000_C2.json`](../results/compare/rust_n100000_C2.json), [`rust_n100000_C2-nkp.json`](../results/compare/rust_n100000_C2-nkp.json), [`rust_n100000_C3.json`](../results/compare/rust_n100000_C3.json), [`rust_n100000_C2_t6.json`](../results/compare/rust_n100000_C2_t6.json), [`rust_n100000_C2_t16.json`](../results/compare/rust_n100000_C2_t16.json), [`faiss_n100000_C1.json`](../results/compare/faiss_n100000_C1.json), [`faiss_n100000_C2.json`](../results/compare/faiss_n100000_C2.json), [`faiss_n100000_C3.json`](../results/compare/faiss_n100000_C3.json), [`faiss_n100000_C2_t6.json`](../results/compare/faiss_n100000_C2_t6.json), [`faiss_n100000_C2_t16.json`](../results/compare/faiss_n100000_C2_t16.json), [`rust_n1000000_C1.json`](../results/compare/rust_n1000000_C1.json), [`rust_n1000000_C2.json`](../results/compare/rust_n1000000_C2.json), [`rust_n1000000_C2-nkp.json`](../results/compare/rust_n1000000_C2-nkp.json), [`rust_n1000000_C3.json`](../results/compare/rust_n1000000_C3.json), [`rust_n1000000_C2_t6.json`](../results/compare/rust_n1000000_C2_t6.json), [`rust_n1000000_C2_t16.json`](../results/compare/rust_n1000000_C2_t16.json), [`faiss_n1000000_C1.json`](../results/compare/faiss_n1000000_C1.json), [`faiss_n1000000_C2.json`](../results/compare/faiss_n1000000_C2.json), [`faiss_n1000000_C3.json`](../results/compare/faiss_n1000000_C3.json), [`faiss_n1000000_C2_t6.json`](../results/compare/faiss_n1000000_C2_t6.json), [`faiss_n1000000_C2_t16.json`](../results/compare/faiss_n1000000_C2_t16.json), [`matched_recall_summary.json`](../results/compare/matched_recall_summary.json).
