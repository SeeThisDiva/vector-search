# Head-to-Head Benchmark Methodology (`vector-search` vs. FAISS vs. `hnswlib`)

> **Scope:** Cross-engine `float32` HNSW (`Metric::L2Squared` / `METRIC_L2`) benchmarking protocol ensuring fair timing boundaries, hardware pinning, FFI tax transparency, and matched-recall evaluation. For recorded empirical measurements, see [`docs/BENCHMARKS.md`](../BENCHMARKS.md).

---

## 1. Five Fairness Principles

1. **Identical Corpus, Queries, Metric, and Ground Truth:** Evaluations use authentic INRIA Texmex `SIFT1M` ($100\text{k}$ prefix and full $1\text{M}$ base, $128$-d `float32`, $Q = 10,000$, $k = 10$, squared Euclidean $L_2^2$), scored using the exact same `compute_recall_at_k` definition (`(1/Q) * sum |pred[:k] ∩ gt[:k]| / k`) against identical ground-truth files (`data/gt_100000_k100.ivecs` at `100k`, official `sift_groundtruth.ivecs` at `1M`).
2. **Matched-Recall Evaluation (Never Fixed-`efSearch`):** Because Rust `HnswIndex`, FAISS `IndexHNSWFlat`, and `hnswlib` differ in level RNGs and neighbor-pruning rules, equal `efSearch` produces different recall. All throughput (`QPS`) and tail-latency (`p99_ms`) comparisons evaluate curves continuously (`Recall@10` vs latency/QPS) and interpolate without extrapolation across observed `[min_recall, max_recall]` at standardized targets:
   $$R^* \in \{0.90,\ 0.95,\ 0.98,\ 0.99,\ 0.995\}, \qquad \log \hat{y}(R^*) = (1 - \alpha)\log y_{\text{lo}} + \alpha \log y_{\text{hi}}$$
3. **FFI Overhead Isolation:** Python wrappers pay C++/SWIG/pybind11 call overhead on single-query loops. Every benchmark separates pure C++/Rust batch execution (**Mode 1**) from per-query distribution timing (**Mode 2**) and explicitly reports `ffi_delta_us = (loop_total_ms - batch_total_ms) * 1000 / Q`.
4. **Thread Symmetry & Build Asymmetry Disclosure:** Primary runs execute single-threaded (`omp_set_num_threads(1)` / `set_num_threads(1)` / single Rust thread) pinned to an isolated core. Multi-thread comparisons benchmark parallel batch search (`search_batch_parallel` vs OpenMP / `hnswlib` threads) while plainly disclosing that Rust `HnswIndex::build` is strictly single-threaded for deterministic bit-exact graphs whereas FAISS and `hnswlib` parallelize graph construction.
5. **No Hidden Tuning:** All config diffs (including shrink-backfill ablations) and environments where Rust trails are reported alongside areas where Rust matches or leads.

---

## 2. Paired Measurement Modes & Provenance Controls

| Measurement Mode | Rust (`bench-vs-faiss`) | Python Reference (`benchmark_faiss.py` / `benchmark_hnswlib.py`) | Primary Output |
|---|---|---|---|
| **Mode 1: Pure Batch Throughput** | `search_batch_parallel(&queries, k, ef, T)` timed once over all $Q$ | `idx.search(Q, k)` / `idx.knn_query(Q, k)` timed once over all $Q$ | Headline `QPS` and `mean_ms` (zero per-query timer or FFI tax) |
| **Mode 2: Per-Query Tail Distribution** | `search_batch_timed_with_tracker` (`Instant::now()` per query) | Preallocated per-query C++ loop (`search_c(1, ...)` / `knn_query(q[i:i+1], k)`) | `p50_ms`, `p95_ms`, `p99_ms`, plus `ffi_delta_us` |
| **Memory Accounting** | Analytical `graph_only_bytes_per_vector` + OS child-process `peak_rss_mb` | Analytical `levels + offsets + neighbors` / link-list bytes + isolated RSS | Both index memory and true OS working-set footprint |

### Environment & SIMD Provenance

- **Process Affinity & Power State:** Windows runs pin processes via explicit 64-bit `ctypes.wintypes` `SetProcessAffinityMask` + `GetProcessAffinityMask` verification (`0x0004` single P-core, `0x0555` 6 non-SMT P-cores, `0xFFFF` all logical threads) and record `powercfg /getactivescheme`. Linux runs record `/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor` and verify `SIFT1M` resides on local Linux storage (never `/mnt/c/` under WSL).
- **SIMD Disclosure:** Each report stamps FAISS compile/SIMD capabilities (`SIMDConfig` + `get_compile_options()`) and Rust compile-time target features (`rust_target_features`, distinguishing default portable baseline builds from `-C target-cpu=native` builds).

---

## 3. Structural Differences Across Engines & `C2-nkp` Control

| Dimension | Rust `HnswIndex` (Default) | Rust `C2-nkp` Control | FAISS `IndexHNSWFlat` (`1.15.1`) |
|---|---|---|---|
| **Reverse-Edge Shrink Backfill** | `keep_pruned = true` in forward select & reverse `shrink` | `keep_pruned_shrink = Some(false)` (matches FAISS) | No `keep_pruned` backfill in `shrink_neighbor_list`; `prune_headroom = 0.2` |
| **Layer Sampling RNG** | `SplitMix64 + Xoshiro256**` (`seed = 42`), $m_L = 1 / \ln(M)$ | Same as Rust default | C++ `faiss::RandomGenerator(42)` (`mt19937`), `(1 - 1/M)(1/M)^l` |
| **Distance Ties** | Canonical `(distance, id)` via `f32::total_cmp` | Canonical `(distance, id)` | Float heap distance (non-deterministic ID ties across OpenMP build threads) |
| **Raw Vector Ownership** | Borrows `&RowMatrix<f32>` zero-copy | Borrows `&RowMatrix<f32>` zero-copy | Copies raw `float32` vectors into `storage` (`+488.28 MiB` at 1M) |

Including **`C2-nkp`** (`M=16, efC=100, keep_pruned_shrink = false`) isolates reverse-edge shrink policy from kernel/runtime implementation efficiency: matching FAISS's shrink rule reduces Rust build time (`-31.5%` at 1M) and recovers higher recall ceilings (`0.99914` vs `0.99872` for FAISS `C2`).
