# Benchmark Claims Ledger & Verification Mapping (`results/CLAIMS.md`)

This document establishes the authoritative provenance and claim-verification ledger for quantitative metrics published in `README.md` and `docs/BENCHMARKS.md`.

Every documented number is mapped to its document reference, source JSON report path, JSON key path, actual serialized value, generating Git commit, and test environment.

---

## 1. Provenance & Execution Environment

| Metric / Parameter | Documented Value | Doc + Line | Source Report JSON | JSON Key Path | Actual JSON Value | Generating Commit | Environment |
|---|---|---|---|---|---|---|---|
| CPU Model | `12th Gen Intel(R) Core(TM) i7-12650H` | `docs/BENCHMARKS.md` §1 | `results/sift1m/sift1m_1m_report.json` | `hardware.cpu_model` | `"12th Gen Intel(R) Core(TM) i7-12650H"` | `78e8fcb` | Windows 11 / x86_64 |
| Logical Cores | `16 logical cores` | `docs/BENCHMARKS.md` §1 | `results/sift1m/sift1m_1m_report.json` | `hardware.logical_cores` | `16` | `78e8fcb` | 6 P-cores + 4 E-cores (16 threads) |
| Usable System RAM | `15.78 GB` | `docs/BENCHMARKS.md` §1 | `results/sift1m/sift1m_1m_report.json` | `hardware.total_ram_gb` | `15.78` | `78e8fcb` | Host RAM (16 GB physical) |
| Host Operating System | `windows` | `docs/BENCHMARKS.md` §1 | `results/sift1m/sift1m_1m_report.json` | `hardware.os` | `"windows"` | `78e8fcb` | Windows 11 Home / PowerShell |
| Host Architecture | `x86_64` | `docs/BENCHMARKS.md` §1 | `results/sift1m/sift1m_1m_report.json` | `hardware.arch` | `"x86_64"` | `78e8fcb` | AMD64 / AVX2 supported |
| Hardware Summary String | `12th Gen Intel(R) Core(TM) i7-12650H` (`16 logical cores`) | `docs/BENCHMARKS.md` §1 | `results/sift1m/sift1m_1m_report.json` | `hardware.summary` | `"12th Gen Intel(R) Core(TM) i7-12650H (16 logical cores, 15.8 GB RAM, windows/x86_64)"` | `78e8fcb` | Standardized hardware probe |

---

## 2. Exact Brute-Force Baseline Claims (`siftsmall` 10k x 128-d)

Documented in [`docs/BENCHMARKS.md` §2.1](../docs/BENCHMARKS.md#21-exact-baseline--10k-siftsmall-siftsmall_10kjson) from exact baseline validation against INRIA Texmex ground truth and `faiss.IndexFlatL2`:

| Metric Name | Documented Value | Doc + Line | Source Report JSON | JSON Key Path | Actual JSON Value | Generating Commit | Notes / Status |
|---|---|---|---|---|---|---|---|
| Base Vectors ($N$) | `10,000` | `docs/BENCHMARKS.md` §2.1 | `results/sift1m/siftsmall_10k.json` | `dataset.num_base` | `10000` | `027b2d5` | Authentic `siftsmall` base vectors |
| Query Vectors ($Q$) | `100` | `docs/BENCHMARKS.md` §2.1 | `results/sift1m/siftsmall_10k.json` | `dataset.num_query` | `100` | `027b2d5` | Authentic `siftsmall` query vectors |
| Vector Dimension ($D$) | `128` | `docs/BENCHMARKS.md` §2.1 | `results/sift1m/siftsmall_10k.json` | `dataset.dim` | `128` | `027b2d5` | 128-d single-precision float32 |
| Query $k$ | `k = 10` | `docs/BENCHMARKS.md` §2.1 | `results/sift1m/siftsmall_10k.json` | `dataset.k` | `10` | `027b2d5` | Top-$k$ nearest neighbors |
| Exact Brute-Force Throughput | `4,033.2 QPS` | `docs/BENCHMARKS.md` §2.1 | `results/sift1m/siftsmall_10k.json` | `exact_knn_baseline.qps` | `4033.169` | `027b2d5` | Single-threaded sequential exact search |
| Exact Latency p50 | `0.244 ms` | `docs/BENCHMARKS.md` §2.1 | `results/sift1m/siftsmall_10k.json` | `exact_knn_baseline.p50_ms` | `0.244150` | `027b2d5` | Baseline query latency median |
| Exact Latency p95 | `0.264 ms` | `docs/BENCHMARKS.md` §2.1 | `results/sift1m/siftsmall_10k.json` | `exact_knn_baseline.p95_ms` | `0.264035` | `027b2d5` | Baseline 95th percentile latency |
| Exact Latency p99 | `0.317 ms` | `docs/BENCHMARKS.md` §2.1 | `results/sift1m/siftsmall_10k.json` | `exact_knn_baseline.p99_ms` | `0.317117` | `027b2d5` | Baseline 99th percentile latency |
| Self-Recall Invariant | `100.00%` | `docs/BENCHMARKS.md` §2.1 | `results/sift1m/siftsmall_10k.json` | `exact_knn_baseline.self_verified` | `true` | `96ff2a3` / `027b2d5` | `Recall@10(GT, GT) == 1.0` |
| Official Texmex Ground Truth Parity | `1000/1000` | `docs/BENCHMARKS.md` §2.1 | `results/sift1m/siftsmall_10k.json` | `exact_knn_baseline.official_gt_matched` | `true` | `96ff2a3` / `027b2d5` | Exact match on 100 queries x 10 neighbors |
| FAISS `IndexFlatL2` Parity | `100%` (`ID alignment`) | Python parity test | `bench/python/tests/test_exact_rust_parity.py` | `test_rust_siftsmall_vs_faiss_parity` | `PASSED` | `96ff2a3` | Identical IDs, distances within float32 tol |

---

## 3. HNSW Correctness & Performance Claims (`siftsmall` 10k x 128-d, $M=16$, $efC=100$, $k=10$)

Documented in [`docs/BENCHMARKS.md` §2.1](../docs/BENCHMARKS.md#21-exact-baseline--10k-siftsmall-siftsmall_10kjson). HNSW construction seed is fixed to `42`. Source report: `results/sift1m/siftsmall_10k.json`.

| Metric / Parameter | Documented Value | Doc + Line | Source Report JSON | JSON Key Path | Actual JSON Value | Generating Commit | Verification / Notes |
|---|---|---|---|---|---|---|---|
| Index Build Time | `1.41 s` | `docs/BENCHMARKS.md` §2.1 | `results/sift1m/siftsmall_10k.json` | `index_build.build_time_s` | `1.413554` | `027b2d5` | Build throughput: ~7,074 vec/s |
| Max Graph Layer | `3` | `docs/BENCHMARKS.md` §2.1 | `results/sift1m/siftsmall_10k.json` | `index_build.max_layer` | `3` | `027b2d5` | $\lfloor -\ln(U) / \ln(16) \rfloor$ |
| Graph Entry Point | `#3015` | `docs/BENCHMARKS.md` §2.1 | `results/sift1m/siftsmall_10k.json` | `index_build.entry_point` | `3015` | `027b2d5` | Highest layer entry point vector ID |
| `efSearch = 10` Recall@10 | `95.1%` | `docs/BENCHMARKS.md` §2.1 | `results/sift1m/siftsmall_10k.json` | `ef_search_sweep[0].recall_at_k` | `0.951000` | `027b2d5` | **Exact match** (deterministic) |
| `efSearch = 10` Mean / p99 Latency | `0.018` / `0.027` | `docs/BENCHMARKS.md` §2.1 | `results/sift1m/siftsmall_10k.json` | `ef_search_sweep[0].latency.{mean_ms,p99_ms}` | `0.018357`, `0.027019` | `027b2d5` | Rounds to 0.018 / 0.027 ms |
| `efSearch = 10` Speedup vs Brute Force | `13.5x` | `docs/BENCHMARKS.md` §2.1 | `results/sift1m/siftsmall_10k.json` | `ef_search_sweep[0].speedup_vs_exact` | `13.49` | `027b2d5` | Rounds to 13.5x |
| `efSearch = 20` Recall@10 | `98.6%` | `docs/BENCHMARKS.md` §2.1 | `results/sift1m/siftsmall_10k.json` | `ef_search_sweep[1].recall_at_k` | `0.986000` | `027b2d5` | **Exact match** (deterministic) |
| `efSearch = 20` Mean / p99 Latency | `0.027 ms`, `0.037 ms` | `docs/BENCHMARKS.md` §2.1 | `results/sift1m/siftsmall_10k.json` | `ef_search_sweep[1].latency.{mean_ms,p99_ms}` | `0.027308`, `0.036759` | `027b2d5` | Rounds to 0.027 / 0.037 ms |
| `efSearch = 20` Speedup vs Brute Force | `9.1x` | `docs/BENCHMARKS.md` §2.1 | `results/sift1m/siftsmall_10k.json` | `ef_search_sweep[1].speedup_vs_exact` | `9.07` | `027b2d5` | Rounds to 9.1x |
| `efSearch = 50` Recall@10 | `100.0%` | `docs/BENCHMARKS.md` §2.1 | `results/sift1m/siftsmall_10k.json` | `ef_search_sweep[2].recall_at_k` | `1.000000` | `027b2d5` | Deterministic saturation |
| `efSearch = 50` Mean / p99 Latency | `0.057` / `0.082` | `docs/BENCHMARKS.md` §2.1 | `results/sift1m/siftsmall_10k.json` | `ef_search_sweep[2].latency.{mean_ms,p99_ms}` | `0.056846`, `0.082104` | `027b2d5` | Rounds to 0.057 / 0.082 ms |
| `efSearch = 50` Speedup vs Brute Force | `4.4x` | `docs/BENCHMARKS.md` §2.1 | `results/sift1m/siftsmall_10k.json` | `ef_search_sweep[2].speedup_vs_exact` | `4.36` | `027b2d5` | Rounds to 4.4x |
| `efSearch = 100` Recall@10 | `100.0%` | `docs/BENCHMARKS.md` §2.1 | `results/sift1m/siftsmall_10k.json` | `ef_search_sweep[3].recall_at_k` | `1.000000` | `027b2d5` | Deterministic saturation |
| `efSearch = 100` Mean / p99 Latency | `0.096` / `0.135` | `docs/BENCHMARKS.md` §2.1 | `results/sift1m/siftsmall_10k.json` | `ef_search_sweep[3].latency.{mean_ms,p99_ms}` | `0.096457`, `0.134609` | `027b2d5` | Rounds to 0.096 / 0.135 ms |
| `efSearch = 100` Speedup vs Brute Force | `2.6x` | `docs/BENCHMARKS.md` §2.1 | `results/sift1m/siftsmall_10k.json` | `ef_search_sweep[3].speedup_vs_exact` | `2.57` | `027b2d5` | Rounds to 2.6x |
| `efSearch = 200` Recall@10 | `100.0%` | `docs/BENCHMARKS.md` §2.1 | `results/sift1m/siftsmall_10k.json` | `ef_search_sweep[4].recall_at_k` | `1.000000` | `027b2d5` | Deterministic saturation |
| `efSearch = 200` Mean / p99 Latency | `0.165` / `0.242` | `docs/BENCHMARKS.md` §2.1 | `results/sift1m/siftsmall_10k.json` | `ef_search_sweep[4].latency.{mean_ms,p99_ms}` | `0.164986`, `0.241539` | `027b2d5` | Rounds to 0.165 / 0.242 ms |
| `efSearch = 200` Speedup vs Brute Force | `1.5x` | `docs/BENCHMARKS.md` §2.1 | `results/sift1m/siftsmall_10k.json` | `ef_search_sweep[4].speedup_vs_exact` | `1.50` | `027b2d5` | Rounds to 1.5x |
| Performance Target / Monotonic / Repro | `true`, `true`, `true` | Invariants | `results/sift1m/siftsmall_10k.json` | `verification_status.{performance_target_met,monotonic_scaling_verified,reproducibility_verified}` | `true`, `true`, `true` | `027b2d5` | Verified deterministic invariants |

---

## 4. `SIFT1M` Search Sweep Claims (`1,000,000 x 128-d`, $M=16$, $efC=100$, $k=10$, 5-Run Sweep)

Documented in [`docs/BENCHMARKS.md` §2.2](../docs/BENCHMARKS.md#22-isolated-multi-scale-profile--sift1m-efsearch-sweep). Source report: `results/sift1m/sift1m_1m_report.json` (`78e8fcb`).

| `efSearch` | Metric | Documented Value | Doc + Line | Source Report JSON | JSON Key Path | Actual JSON Value | Generating Commit | Verification Status |
|:---:|---|---|---|---|---|---|---|---|
| **10** | Recall@10 | `73.315%` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/sift1m_1m_report.json` | `ef_search_sweep[0].recall_at_10` | `0.733150` | `78e8fcb` | **EXACT MATCH** |
| 10 | Median Mean (ms) | `0.100` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/sift1m_1m_report.json` | `ef_search_sweep[0].latency.mean_ms` | `0.100350` | `78e8fcb` | **EXACT MATCH** (rounds to 0.100) |
| 10 | Mean Spread (ms) | `0.007` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/sift1m_1m_report.json` | `ef_search_sweep[0].latency.mean_ms_spread` | `0.007304` | `78e8fcb` | **EXACT MATCH** (rounds to 0.007) |
| 10 | Median p50 (ms) | `0.097` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/sift1m_1m_report.json` | `ef_search_sweep[0].latency.p50_ms` | `0.097200` | `78e8fcb` | **EXACT MATCH** (rounds to 0.097) |
| 10 | Median p99 (ms) | `0.175` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/sift1m_1m_report.json` | `ef_search_sweep[0].latency.p99_ms` | `0.175203` | `78e8fcb` | **EXACT MATCH** (rounds to 0.175) |
| 10 | p99 Spread (ms) | `0.020` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/sift1m_1m_report.json` | `ef_search_sweep[0].latency.p99_ms_spread` | `0.019804` | `78e8fcb` | **EXACT MATCH** (rounds to 0.020) |
| 10 | Median QPS | `9,942.1` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/sift1m_1m_report.json` | `ef_search_sweep[0].latency.qps` | `9942.10` | `78e8fcb` | **EXACT MATCH** (9942.10) |
| **20** | Recall@10 | `84.949%` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/sift1m_1m_report.json` | `ef_search_sweep[1].recall_at_10` | `0.849490` | `78e8fcb` | **EXACT MATCH** |
| 20 | Median Mean (ms) | `0.153` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/sift1m_1m_report.json` | `ef_search_sweep[1].latency.mean_ms` | `0.153094` | `78e8fcb` | **EXACT MATCH** (rounds to 0.153) |
| 20 | Mean Spread (ms) | `0.003` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/sift1m_1m_report.json` | `ef_search_sweep[1].latency.mean_ms_spread` | `0.003287` | `78e8fcb` | **EXACT MATCH** (rounds to 0.003) |
| 20 | Median p50 (ms) | `0.150` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/sift1m_1m_report.json` | `ef_search_sweep[1].latency.p50_ms` | `0.150300` | `78e8fcb` | **EXACT MATCH** (rounds to 0.150) |
| 20 | Median p99 (ms) | `0.255` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/sift1m_1m_report.json` | `ef_search_sweep[1].latency.p99_ms` | `0.254701` | `78e8fcb` | **EXACT MATCH** (rounds to 0.255) |
| 20 | p99 Spread (ms) | `0.013` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/sift1m_1m_report.json` | `ef_search_sweep[1].latency.p99_ms_spread` | `0.013498` | `78e8fcb` | **EXACT MATCH** (rounds to 0.013) |
| 20 | Median QPS | `6,523.0` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/sift1m_1m_report.json` | `ef_search_sweep[1].latency.qps` | `6523.01` | `78e8fcb` | **EXACT MATCH** (6523.01) |
| **50** | Recall@10 | `94.703%` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/sift1m_1m_report.json` | `ef_search_sweep[2].recall_at_10` | `0.947030` | `78e8fcb` | **EXACT MATCH** |
| 50 | Median Mean (ms) | `0.299` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/sift1m_1m_report.json` | `ef_search_sweep[2].latency.mean_ms` | `0.298723` | `78e8fcb` | **EXACT MATCH** (rounds to 0.299) |
| 50 | Mean Spread (ms) | `0.030` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/sift1m_1m_report.json` | `ef_search_sweep[2].latency.mean_ms_spread` | `0.030087` | `78e8fcb` | **EXACT MATCH** (rounds to 0.030) |
| 50 | Median p50 (ms) | `0.299` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/sift1m_1m_report.json` | `ef_search_sweep[2].latency.p50_ms` | `0.299400` | `78e8fcb` | **EXACT MATCH** (rounds to 0.299) |
| 50 | Median p99 (ms) | `0.477` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/sift1m_1m_report.json` | `ef_search_sweep[2].latency.p99_ms` | `0.476917` | `78e8fcb` | **EXACT MATCH** (rounds to 0.477) |
| 50 | p99 Spread (ms) | `0.270` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/sift1m_1m_report.json` | `ef_search_sweep[2].latency.p99_ms_spread` | `0.270232` | `78e8fcb` | **EXACT MATCH** (rounds to 0.270) |
| 50 | Median QPS | `3,344.9` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/sift1m_1m_report.json` | `ef_search_sweep[2].latency.qps` | `3344.90` | `78e8fcb` | **EXACT MATCH** (3344.90) |
| **100** | Recall@10 | `98.061%` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/sift1m_1m_report.json` | `ef_search_sweep[3].recall_at_10` | `0.980610` | `78e8fcb` | **EXACT MATCH** |
| 100 | Median Mean (ms) | `0.490` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/sift1m_1m_report.json` | `ef_search_sweep[3].latency.mean_ms` | `0.489827` | `78e8fcb` | **EXACT MATCH** (rounds to 0.490) |
| 100 | Mean Spread (ms) | `0.033` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/sift1m_1m_report.json` | `ef_search_sweep[3].latency.mean_ms_spread` | `0.032888` | `78e8fcb` | **EXACT MATCH** (rounds to 0.033) |
| 100 | Median p50 (ms) | `0.501` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/sift1m_1m_report.json` | `ef_search_sweep[3].latency.p50_ms` | `0.501200` | `78e8fcb` | **EXACT MATCH** (rounds to 0.501) |
| 100 | Median p99 (ms) | `0.723` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/sift1m_1m_report.json` | `ef_search_sweep[3].latency.p99_ms` | `0.723405` | `78e8fcb` | **EXACT MATCH** (rounds to 0.723) |
| 100 | p99 Spread (ms) | `0.096` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/sift1m_1m_report.json` | `ef_search_sweep[3].latency.p99_ms_spread` | `0.096101` | `78e8fcb` | **EXACT MATCH** (rounds to 0.096) |
| 100 | Median QPS | `2,040.4` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/sift1m_1m_report.json` | `ef_search_sweep[3].latency.qps` | `2040.44` | `78e8fcb` | **EXACT MATCH** (2040.44) |
| **200** | Recall@10 | `99.376%` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/sift1m_1m_report.json` | `ef_search_sweep[4].recall_at_10` | `0.993760` | `78e8fcb` | **EXACT MATCH** |
| 200 | Median Mean (ms) | `0.828` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/sift1m_1m_report.json` | `ef_search_sweep[4].latency.mean_ms` | `0.827589` | `78e8fcb` | **EXACT MATCH** (rounds to 0.828) |
| 200 | Mean Spread (ms) | `0.035` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/sift1m_1m_report.json` | `ef_search_sweep[4].latency.mean_ms_spread` | `0.034641` | `78e8fcb` | **EXACT MATCH** (rounds to 0.035) |
| 200 | Median p50 (ms) | `0.861` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/sift1m_1m_report.json` | `ef_search_sweep[4].latency.p50_ms` | `0.860700` | `78e8fcb` | **EXACT MATCH** (rounds to 0.861) |
| 200 | Median p99 (ms) | `1.177` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/sift1m_1m_report.json` | `ef_search_sweep[4].latency.p99_ms` | `1.177406` | `78e8fcb` | **EXACT MATCH** (rounds to 1.177) |
| 200 | p99 Spread (ms) | `0.098` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/sift1m_1m_report.json` | `ef_search_sweep[4].latency.p99_ms_spread` | `0.098015` | `78e8fcb` | **EXACT MATCH** (rounds to 0.098) |
| 200 | Median QPS | `1,208.0` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/sift1m_1m_report.json` | `ef_search_sweep[4].latency.qps` | `1207.98` | `78e8fcb` | **EXACT MATCH** (1207.98) |

---

## 5. `SIFT1M` Build Time, Memory Footprint & Golden Fingerprint Claims

Documented in [`docs/BENCHMARKS.md` §2.2–2.3](../docs/BENCHMARKS.md#23-compact-u32-adjacency--instrumented-build-profile). Source reports: `results/sift1m/sift1m_1m_report.json` (`78e8fcb`), `results/sift1m/sift1m_1m_instrumented.json` (`170b9d7`), `results/sift1m/ablation_no_keep_pruned_1m.json` (`366f185`), and golden fixtures `results/sift1m/golden_{10k,100k}.json`.

| Metric Name | Documented Value | Doc + Line | Report JSON Path | JSON Key Path | Actual JSON Value | Generating Commit | Verification Status |
|---|---|---|---|---|---|---|---|
| Golden 10k Fingerprint | `0x7eb9ba68df12b0a0` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/golden_10k.json` | `graph_fingerprint_hex` | `"0x7eb9ba68df12b0a0"` | `027b2d5` | Deterministic 10k golden fixture |
| Golden 100k Fingerprint | `0x80af03bd7aebaade` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/golden_100k.json` | `graph_fingerprint_hex` | `"0x80af03bd7aebaade"` | `78e8fcb` | Deterministic 100k golden fixture |
| 1M Build Time | `493.8 s` | `docs/BENCHMARKS.md` §2.3 | `results/sift1m/sift1m_1m_report.json` | `index_build.build_time_s` | `493.782889` | `78e8fcb` | **EXACT MATCH** (rounds to 493.8 s) |
| 1M Build Throughput | `2,025.2 vec/s` | `docs/BENCHMARKS.md` §2.3 | `results/sift1m/sift1m_1m_report.json` | `index_build.build_qps` | `2025.18` | `78e8fcb` | **EXACT MATCH** (rounds to 2,025.2 vec/s) |
| Top Graph Layer | `5` | `docs/BENCHMARKS.md` §2.3 | `results/sift1m/sift1m_1m_report.json` | `index_build.max_layer` | `5` | `78e8fcb` | **EXACT MATCH** ($\approx \ln(10^6)/\ln(16) = 4.98$) |
| Graph Entry Point Node | `#829262` | `docs/BENCHMARKS.md` §2.3 | `results/sift1m/sift1m_1m_report.json` | `index_build.entry_point` | `829262` | `78e8fcb` | **EXACT MATCH** |
| Graph Fingerprint | `0x44044886c62bca5e` | `docs/BENCHMARKS.md` §2.3 | `results/sift1m/sift1m_1m_report.json` | `index_build.graph_fingerprint_hex` | `"0x44044886c62bca5e"` | `78e8fcb` | **EXACT MATCH** (`4901122038173518430`) |
| Build Time (`--no-keep-pruned-shrink`) | `415.1 s` | `docs/BENCHMARKS.md` §2.3 | `results/sift1m/ablation_no_keep_pruned_1m.json` | `index_build.build_time_s` | `415.075613` | `366f185` | **EXACT MATCH** (rounds to 415.1 s) |
| Build Throughput (`--no-keep-pruned-shrink`) | `2,409.2 vec/s` | `docs/BENCHMARKS.md` §2.3 | `results/sift1m/ablation_no_keep_pruned_1m.json` | `index_build.build_qps` | `2409.20` | `366f185` | **EXACT MATCH** (rounds to 2,409.2 vec/s) |
| Graph-Only Memory per Vector | `148.91 B/vector` | `docs/BENCHMARKS.md` §2.3 | `results/sift1m/sift1m_1m_report.json` | `memory_profile.bytes_per_vector_breakdown.graph_only_bytes_per_vector` | `148.91` | `78e8fcb` | **EXACT MATCH** |
| Graph-Only Total Memory | `142.01 MiB` | `docs/BENCHMARKS.md` §2.3 | `results/sift1m/sift1m_1m_report.json` | `memory_profile.bytes_per_vector_breakdown.graph_only_total_mb` | `142.01` | `78e8fcb` | **EXACT MATCH** |
| Baseline Graph-Only Memory | `338.67 B/vector` | `docs/BENCHMARKS.md` §2.3 | `results/sift1m/sift1m_1m_instrumented.json` | `memory_profile.bytes_per_vector_breakdown.graph_only_bytes_per_vector` | `338.67` | `170b9d7` | **EXACT MATCH** |
| Graph Memory Reduction Percentage | `56.0%` | `docs/BENCHMARKS.md` §2.3 | Computed from reports | `(338.67 - 148.91) / 338.67` | `56.03%` | `d6d36ff` | Compact `u32` adjacency |
| Graph Total Memory (with `4 B/vec` tag) | `145.83 MiB`, `4 B/vec` | `docs/BENCHMARKS.md` §2.3 | `results/sift1m/sift1m_1m_report.json` | `memory_profile.bytes_per_vector_breakdown.graph_total_mb` | `145.83` | `78e8fcb` | Includes 4 B/vec visited tag |
| Peak Working Set (1M) | `646.05 MiB` | `docs/BENCHMARKS.md` §2.3 | `results/sift1m/sift1m_1m_report.json` | `memory_profile.peak_rss_mb` | `646.05` | `78e8fcb` | **EXACT MATCH** (real OS `PeakWorkingSet64`) |
| Baseline Peak Working Set (1M) | `845.75 MiB` | `docs/BENCHMARKS.md` §2.3 | `results/sift1m/sift1m_1m_instrumented.json` | `memory_profile.peak_rss_mb` | `845.75` | `170b9d7` | **EXACT MATCH** |
| Peak Working Set Absolute Drop | `199.7 MiB` | `docs/BENCHMARKS.md` §2.3 | Computed from reports | `845.75 - 646.05` | `199.70 MiB` | `d6d36ff` | **EXACT MATCH** |

---

## 6. Multi-Scale Baseline Profile Claims (Isolated Process per Scale)

Documented in [`docs/BENCHMARKS.md` §2.2](../docs/BENCHMARKS.md#22-isolated-multi-scale-profile--sift1m-efsearch-sweep). Source reports: `results/sift1m/multi_scale_profile.json` and `results/sift1m/sift1m_1m_report.json` (`78e8fcb`).

| Scale ($N$) | Metric | Documented Value | Doc + Line | Source Report JSON | JSON Key Path | Actual JSON Value | Generating Commit | Verification Status |
|:---:|---|---|---|---|---|---|---|---|
| **10,000** | Build Time (s) | `1.494` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/multi_scale_profile.json` | `scale_profiles[0].build_time_s` | `1.493908` | `78e8fcb` | **EXACT MATCH** (rounds to 1.494 s) |
| 10,000 | Build QPS | `6,693.9` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/multi_scale_profile.json` | `scale_profiles[0].build_qps` | `6693.85` | `78e8fcb` | **EXACT MATCH** (rounds to 6,693.9) |
| 10,000 | Isolated Peak RSS (MiB) | `11.94` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/multi_scale_profile.json` | `scale_profiles[0].peak_rss_mb` | `11.94` | `78e8fcb` | **EXACT MATCH** |
| 10,000 | Graph-Only (B/vec) | `146.96` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/multi_scale_profile.json` | `scale_profiles[0].graph_only_bytes_per_vector` | `146.96` | `78e8fcb` | **EXACT MATCH** |
| 10,000 | Graph Total (B/vec) | `150.96` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/multi_scale_profile.json` | `scale_profiles[0].graph_bytes_per_vector` | `150.96` | `78e8fcb` | **EXACT MATCH** |
| 10,000 | Total (B/vec) | `662.96` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/multi_scale_profile.json` | `scale_profiles[0].total_bytes_per_vector` | `662.96` | `78e8fcb` | **EXACT MATCH** |
| 10,000 | Recall@10 (`ef=50`) | `99.750%` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/multi_scale_profile.json` | `scale_profiles[0].recall_at_10` | `0.997500` | `78e8fcb` | **EXACT MATCH** |
| **100,000** | Build Time (s) | `28.564` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/multi_scale_profile.json` | `scale_profiles[1].build_time_s` | `28.563818` | `78e8fcb` | **EXACT MATCH** (rounds to 28.564 s) |
| 100,000 | Build QPS | `3,500.9` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/multi_scale_profile.json` | `scale_profiles[1].build_qps` | `3500.93` | `78e8fcb` | **EXACT MATCH** (rounds to 3,500.9) |
| 100,000 | Isolated Peak RSS (MiB) | `69.21` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/multi_scale_profile.json` | `scale_profiles[1].peak_rss_mb` | `69.21` | `78e8fcb` | **EXACT MATCH** |
| 100,000 | Graph-Only (B/vec) | `145.57` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/multi_scale_profile.json` | `scale_profiles[1].graph_only_bytes_per_vector` | `145.57` | `78e8fcb` | **EXACT MATCH** |
| 100,000 | Graph Total (B/vec) | `149.57` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/multi_scale_profile.json` | `scale_profiles[1].graph_bytes_per_vector` | `149.57` | `78e8fcb` | **EXACT MATCH** |
| 100,000 | Total (B/vec) | `661.57` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/multi_scale_profile.json` | `scale_profiles[1].total_bytes_per_vector` | `661.57` | `78e8fcb` | **EXACT MATCH** |
| 100,000 | Recall@10 (`ef=50`) | `98.140%` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/multi_scale_profile.json` | `scale_profiles[1].recall_at_10` | `0.981400` | `78e8fcb` | **EXACT MATCH** |
| **1,000,000** | Build Time (s) | `493.783` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/multi_scale_profile.json` | `scale_profiles[2].build_time_s` | `493.782889` | `78e8fcb` | **EXACT MATCH** (rounds to 493.783 s) |
| 1,000,000 | Build QPS | `2,025.2` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/multi_scale_profile.json` | `scale_profiles[2].build_qps` | `2025.18` | `78e8fcb` | **EXACT MATCH** (rounds to 2,025.2) |
| 1,000,000 | Isolated Peak RSS (MiB) | `646.05` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/multi_scale_profile.json` | `scale_profiles[2].peak_rss_mb` | `646.05` | `78e8fcb` | **EXACT MATCH** |
| 1,000,000 | Graph-Only (B/vec) | `148.91` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/multi_scale_profile.json` | `scale_profiles[2].graph_only_bytes_per_vector` | `148.91` | `78e8fcb` | **EXACT MATCH** |
| 1,000,000 | Graph Total (B/vec) | `152.91` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/multi_scale_profile.json` | `scale_profiles[2].graph_bytes_per_vector` | `152.91` | `78e8fcb` | **EXACT MATCH** |
| 1,000,000 | Total (B/vec) | `664.91` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/multi_scale_profile.json` | `scale_profiles[2].total_bytes_per_vector` | `664.91` | `78e8fcb` | **EXACT MATCH** |
| 1,000,000 | Recall@10 (`ef=50`) | `94.703%` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/multi_scale_profile.json` | `scale_profiles[2].recall_at_10` | `0.947030` | `78e8fcb` | **EXACT MATCH** |

---

## 7. Ground-Truth & Invariant Verification Claims

Documented in [`docs/BENCHMARKS.md` §2.2](../docs/BENCHMARKS.md#22-isolated-multi-scale-profile--sift1m-efsearch-sweep). Source reports: `results/sift1m/sift1m_1m_report.json` and `results/sift1m/multi_scale_profile.json` (`78e8fcb`).

| Claim / Note Statement | Documented Value | Doc + Line | Source JSON Path | JSON Key Path | Actual JSON Value | Generating Commit | Verification Method / Rationale |
|---|---|---|---|---|---|---|---|
| Isolated per-scale process profiling | `true` | Invariant | `results/sift1m/multi_scale_profile.json` | `scale_profiles[*].measured_this_run` | `[true, true, true]` | `78e8fcb` | Child process loads prefix rows only |
| PeakWorkingSet64 OS RSS measurement | `PeakWorkingSet64` | `docs/BENCHMARKS.md` §1 | `results/sift1m/sift1m_1m_report.json` | `memory_profile.peak_rss_measurement_method` | `"windows_powershell_peak_working_set_64: powershell -NoProfile -NonInteractive -Command (Get-Process -Id <benchmark process id>).PeakWorkingSet64"` | `78e8fcb` | Real OS working set queried via PowerShell |
| Official Ground Truth Match | `999/1000` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/sift1m_1m_report.json` | `verification_status.official_gt_recall_at_k` | `0.999000` | `78e8fcb` | 999/1000 ID alignment (1 boundary distance tie) |
| Queries Checked Against Official GT | `100` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/sift1m_1m_report.json` | `verification_status.official_gt_check_queries` | `100` | `78e8fcb` | 100 queries $\times k=10 = 1,000$ neighbors |
| Exact Neighbor Rank Alignment | `991` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/sift1m_1m_report.json` | `verification_status.official_gt_exact_id_matches` | `991` | `78e8fcb` | 991/1000 exact rank matches |
| 100% Top-10 Bounded Distance | `100%` | `docs/BENCHMARKS.md` §2.2 | `results/sift1m/sift1m_1m_report.json` | `verification_status.official_ground_truth_matched` | `true` | `78e8fcb` | 100% of official top-10 neighbors have distance $\le d_{10}$ |
| Monotonic Recall Scaling | `true` | Invariant | `results/sift1m/sift1m_1m_report.json` | `verification_status.monotonic_scaling_verified` | `true` | `78e8fcb` | Recall non-decreasing across `efSearch` sweep |
| Reproducibility Verified | `true` | Invariant | `results/sift1m/sift1m_1m_report.json` | `verification_status.reproducibility_verified` | `true` | `78e8fcb` | Bit-exact graph construction verified |
| Forbid Unsafe Code Invariant | `true` | Invariant | `results/sift1m/sift1m_1m_report.json` | `verification_status.forbid_unsafe_code_enforced` | `true` | `78e8fcb` | `#![forbid(unsafe_code)]` compiler enforcement |
| Standard Library Only Invariant | `true` | Invariant | `results/sift1m/sift1m_1m_report.json` | `verification_status.std_only_enforced` | `true` | `78e8fcb` | Zero external algorithm crates |

---

## 8. Instrumented Build Profiling Counters (`SIFT1M` 1M Build)

Documented in [`docs/BENCHMARKS.md` §2.3](../docs/BENCHMARKS.md#23-compact-u32-adjacency--instrumented-build-profile) from `results/sift1m/sift1m_1m_instrumented.json` (`170b9d7`) using safe `--features instrument` profiling:

| Metric Name | Documented Value | Doc + Line | Source Report JSON | JSON Key Path | Actual JSON Value | Generating Commit |
|---|---|---|---|---|---|---|
| Total Distance Evaluations | `3,744,913,479` | `docs/BENCHMARKS.md` §2.3 | `results/sift1m/sift1m_1m_instrumented.json` | `build_instrumentation.distance_evaluations.total` | `3744913479` | `170b9d7` |
| Distance Evals per Insert (Mean) | `3,744.91` | `docs/BENCHMARKS.md` §2.3 | `results/sift1m/sift1m_1m_instrumented.json` | `build_instrumentation.distance_evaluations.per_insert_mean` | `3744.91` | `170b9d7` |
| `search_layer` Distance Evals | `1,715,511,861` (`45.8%`) | `docs/BENCHMARKS.md` §2.3 | `results/sift1m/sift1m_1m_instrumented.json` | `build_instrumentation.distance_evaluations.search_layer` | `1715511861` | `170b9d7` |
| `heuristic` Distance Evals | `282,127,479` (`7.5%`) | `docs/BENCHMARKS.md` §2.3 | `results/sift1m/sift1m_1m_instrumented.json` | `build_instrumentation.distance_evaluations.heuristic` | `282127479` | `170b9d7` |
| `shrink` Distance Evals | `1,747,274,139` (`46.7%`) | `docs/BENCHMARKS.md` §2.3 | `results/sift1m/sift1m_1m_instrumented.json` | `build_instrumentation.distance_evaluations.shrink` | `1747274139` | `170b9d7` |
| `search_layer` Calls | `5,111,179` | `docs/BENCHMARKS.md` §2.3 | `results/sift1m/sift1m_1m_instrumented.json` | `build_instrumentation.call_counts.search_layer_calls` | `5111179` | `170b9d7` |
| `heuristic` Calls | `8,631,013` | `docs/BENCHMARKS.md` §2.3 | `results/sift1m/sift1m_1m_instrumented.json` | `build_instrumentation.call_counts.heuristic_calls` | `8631013` | `170b9d7` |
| `shrink` Calls | `7,564,342` | `docs/BENCHMARKS.md` §2.3 | `results/sift1m/sift1m_1m_instrumented.json` | `build_instrumentation.call_counts.shrink_calls` | `7564342` | `170b9d7` |
| `search_layer` Time Share | `403.01 s` (`78.83%`) | `docs/BENCHMARKS.md` §2.3 | `results/sift1m/sift1m_1m_instrumented.json` | `build_instrumentation.phase_time_split.search_layer_s` | `403.009306` | `170b9d7` |
| `heuristic` Time Share | `24.56 s` (`4.80%`) | `docs/BENCHMARKS.md` §2.3 | `results/sift1m/sift1m_1m_instrumented.json` | `build_instrumentation.phase_time_split.heuristic_s` | `24.555598` | `170b9d7` |
| `shrink` Time Share | `72.57 s` (`14.19%`) | `docs/BENCHMARKS.md` §2.3 | `results/sift1m/sift1m_1m_instrumented.json` | `build_instrumentation.phase_time_split.shrink_s` | `72.567086` | `170b9d7` |

---

## 9. Hyperparameter Sweep & 1M Pareto Claims

Documented in [`docs/BENCHMARKS.md` §3](../docs/BENCHMARKS.md#3-hyperparameter-sweep--pareto-frontier). All benchmarks executed single-threaded, pinned to Performance core `0x0004` (`b267dd8` for 100k, `cd48e7f` for 1M).

| Metric / Parameter | Documented Value | Doc + Line | Source Report JSON | JSON Key Path | Actual JSON Value | Generating Commit | Verification / Notes |
|---|---|---|---|---|---|---|---|
| **1M Sweep Summary Config Count** | `4` | `docs/BENCHMARKS.md` §3 | `results/sweep/summary.json` | `total_configs` | `4` | `cd48e7f` | 1M Pareto grid |
| **100k `M=8, efC=100` (`ef=100`) Recall** | `0.97911` | `docs/BENCHMARKS.md` §3 | `results/sweep/scale_100000_m8_efc100.json` | `ef_search_sweep[6].recall_at_k` | `0.97911` | `b267dd8` | 100k reference |
| **100k `M=16, efC=100` (`ef=100`) Recall** | `0.99367` | `docs/BENCHMARKS.md` §3 | `results/sweep/scale_100000_m16_efc100.json` | `ef_search_sweep[6].recall_at_k` | `0.99367` | `b267dd8` | 100k reference |
| **100k `M=32, efC=200` (`ef=100`) Recall** | `0.99939` | `docs/BENCHMARKS.md` §3 | `results/sweep/scale_100000_m32_efc200.json` | `ef_search_sweep[6].recall_at_k` | `0.99939` | `b267dd8` | 100k reference |
| **$M=8, \text{efC}=100$ (1M) Build Time** | `266.541 s` | `docs/BENCHMARKS.md` §3 | `results/sweep/scale_1000000_m8_efc100.json` | `index_build.build_time_s` | `266.540707` | `cd48e7f` | Build throughput: 3,751.8 vec/s |
| **$M=8, \text{efC}=100$ (1M) Graph Memory** | `85.44 B/vec` (`81.5 MiB`) | `docs/BENCHMARKS.md` §3 | `results/sweep/scale_1000000_m8_efc100.json` | `memory_profile.graph_only_bytes_per_vector` | `85.44` | `cd48e7f` | Graph total: 81.48 MiB |
| **$M=8, \text{efC}=100$ (1M) Peak RSS** | `583.42 MiB` | `docs/BENCHMARKS.md` §3 | `results/sweep/scale_1000000_m8_efc100.json` | `memory_profile.peak_rss_mb` | `583.42` | `cd48e7f` | Lowest RSS among 1M configurations |
| **$M=8, \text{efC}=100$ (1M) Recall (ef=10)** | `0.57222` | `docs/BENCHMARKS.md` §3 | `results/sweep/scale_1000000_m8_efc100.json` | `ef_search_sweep[0].recall_at_k` | `0.572220` | `cd48e7f` | QPS: 20,150.7, p99: 0.0830 ms |
| **$M=8, \text{efC}=100$ (1M) Recall (ef=50)** | `0.86072` | `docs/BENCHMARKS.md` §3 | `results/sweep/scale_1000000_m8_efc100.json` | `ef_search_sweep[4].recall_at_k` | `0.860720` | `cd48e7f` | QPS: 6,743.3, p99: 0.2109 ms |
| **$M=8, \text{efC}=100$ (1M) Recall (ef=100)** | `0.93304` | `docs/BENCHMARKS.md` §3 | `results/sweep/scale_1000000_m8_efc100.json` | `ef_search_sweep[6].recall_at_k` | `0.933040` | `cd48e7f` | QPS: 3,861.6, p99: 0.3390 ms |
| **$M=8, \text{efC}=100$ (1M) Recall (ef=200)** | `0.97330` | `docs/BENCHMARKS.md` §3 | `results/sweep/scale_1000000_m8_efc100.json` | `ef_search_sweep[8].recall_at_k` | `0.973300` | `cd48e7f` | QPS: 2,071.0, p99: 0.6434 ms |
| **$M=8, \text{efC}=100$ (1M) Recall (ef=600)** | `0.99470` | `docs/BENCHMARKS.md` §3 | `results/sweep/scale_1000000_m8_efc100.json` | `ef_search_sweep[11].recall_at_k` | `0.994700` | `cd48e7f` | QPS: 781.7, p99: 1.6119 ms |
| **$M=16, \text{efC}=100$ (1M) Build Time** | `450.301 s` | `docs/BENCHMARKS.md` §3 | `results/sweep/scale_1000000_m16_efc100.json` | `index_build.build_time_s` | `450.301138` | `cd48e7f` | Build throughput: 2,220.7 vec/s |
| **$M=16, \text{efC}=100$ (1M) Graph Memory** | `148.91 B/vec` (`142.0 MiB`) | `docs/BENCHMARKS.md` §3 | `results/sweep/scale_1000000_m16_efc100.json` | `memory_profile.graph_only_bytes_per_vector` | `148.91` | `cd48e7f` | Matches 1M baseline memory |
| **$M=16, \text{efC}=100$ (1M) Peak RSS** | `647.26 MiB` | `docs/BENCHMARKS.md` §3 | `results/sweep/scale_1000000_m16_efc100.json` | `memory_profile.peak_rss_mb` | `647.26` | `cd48e7f` | Process lifetime high-water mark |
| **$M=16, \text{efC}=100$ (1M) Graph Fingerprint** | `0x44044886c62bca5e` | `docs/BENCHMARKS.md` §2.3 | `results/sweep/scale_1000000_m16_efc100.json` | `index_build.graph_fingerprint_hex` | `"0x44044886c62bca5e"` | `cd48e7f` | **Bit-for-bit identical** to 1M baseline |
| **$M=16, \text{efC}=100$ (1M) Recall (ef=10)** | `0.73315` | `docs/BENCHMARKS.md` §3 | `results/sweep/scale_1000000_m16_efc100.json` | `ef_search_sweep[0].recall_at_k` | `0.733150` | `cd48e7f` | QPS: 12,711.7, p99: 0.1284 ms |
| **$M=16, \text{efC}=100$ (1M) Recall (ef=50)** | `0.94703` | `docs/BENCHMARKS.md` §3 | `results/sweep/scale_1000000_m16_efc100.json` | `ef_search_sweep[4].recall_at_k` | `0.947030` | `cd48e7f` | Exact match with 1M report |
| **$M=16, \text{efC}=100$ (1M) Recall (ef=100)** | `0.98061` | `docs/BENCHMARKS.md` §3 | `results/sweep/scale_1000000_m16_efc100.json` | `ef_search_sweep[6].recall_at_k` | `0.980610` | `cd48e7f` | QPS: 2,383.9, p99: 0.5515 ms |
| **$M=16, \text{efC}=100$ (1M) Recall (ef=200)** | `0.99376` | `docs/BENCHMARKS.md` §3 | `results/sweep/scale_1000000_m16_efc100.json` | `ef_search_sweep[8].recall_at_k` | `0.993760` | `cd48e7f` | QPS: 1,296.0, p99: 1.0673 ms |
| **$M=16, \text{efC}=100$ (1M) Recall (ef=600)** | `0.99804` | `docs/BENCHMARKS.md` §3 | `results/sweep/scale_1000000_m16_efc100.json` | `ef_search_sweep[11].recall_at_k` | `0.998040` | `cd48e7f` | QPS: 515.5, p99: 2.6370 ms |
| **$M=32, \text{efC}=200$ (1M) Build Time** | `1,288.897 s` | `docs/BENCHMARKS.md` §3 | `results/sweep/scale_1000000_m32_efc200.json` | `index_build.build_time_s` | `1288.896758` | `cd48e7f` | Build throughput: 775.9 vec/s |
| **$M=32, \text{efC}=200$ (1M) Graph Memory** | `272.33 B/vec` (`259.7 MiB`) | `docs/BENCHMARKS.md` §3 | `results/sweep/scale_1000000_m32_efc200.json` | `memory_profile.graph_only_bytes_per_vector` | `272.33` | `cd48e7f` | Graph total: 259.71 MiB |
| **$M=32, \text{efC}=200$ (1M) Peak RSS** | `767.40 MiB` | `docs/BENCHMARKS.md` §3 | `results/sweep/scale_1000000_m32_efc200.json` | `memory_profile.peak_rss_mb` | `767.40` | `cd48e7f` | Lifetime high-water mark |
| **$M=32, \text{efC}=200$ (1M) Recall (ef=10)** | `0.84614` | `docs/BENCHMARKS.md` §3 | `results/sweep/scale_1000000_m32_efc200.json` | `ef_search_sweep[0].recall_at_k` | `0.846140` | `cd48e7f` | QPS: 7,953.7, p99: 0.2041 ms |
| **$M=32, \text{efC}=200$ (1M) Recall (ef=50)** | `0.98278` | `docs/BENCHMARKS.md` §3 | `results/sweep/scale_1000000_m32_efc200.json` | `ef_search_sweep[4].recall_at_k` | `0.982780` | `cd48e7f` | QPS: 2,579.7, p99: 0.5304 ms |
| **$M=32, \text{efC}=200$ (1M) Recall (ef=100)** | `0.99572` | `docs/BENCHMARKS.md` §3 | `results/sweep/scale_1000000_m32_efc200.json` | `ef_search_sweep[6].recall_at_k` | `0.995720` | `cd48e7f` | QPS: 1,476.8, p99: 0.9404 ms |
| **$M=32, \text{efC}=200$ (1M) Recall (ef=200)** | `0.99881` | `docs/BENCHMARKS.md` §3 | `results/sweep/scale_1000000_m32_efc200.json` | `ef_search_sweep[8].recall_at_k` | `0.998810` | `cd48e7f` | QPS: 842.2, p99: 1.6854 ms |
| **$M=32, \text{efC}=200$ (1M) Recall (ef=600)** | `0.99944` | `docs/BENCHMARKS.md` §3 | `results/sweep/scale_1000000_m32_efc200.json` | `ef_search_sweep[11].recall_at_k` | `0.999440` | `cd48e7f` | QPS: 348.6, p99: 4.2463 ms |
| **$M=48, \text{efC}=400$ (1M) Build Time** | `2,827.980 s` | `docs/BENCHMARKS.md` §3 | `results/sweep/scale_1000000_m48_efc400.json` | `index_build.build_time_s` | `2827.980183` | `cd48e7f` | Build throughput: 353.6 vec/s |
| **$M=48, \text{efC}=400$ (1M) Graph Memory** | `402.42 B/vec` (`383.8 MiB`) | `docs/BENCHMARKS.md` §3 | `results/sweep/scale_1000000_m48_efc400.json` | `memory_profile.graph_only_bytes_per_vector` | `402.42` | `cd48e7f` | Graph total: 383.78 MiB |
| **$M=48, \text{efC}=400$ (1M) Peak RSS** | `889.69 MiB` | `docs/BENCHMARKS.md` §3 | `results/sweep/scale_1000000_m48_efc400.json` | `memory_profile.peak_rss_mb` | `889.69` | `cd48e7f` | Safe: 5.6% of 15.78 GB host RAM |
| **$M=48, \text{efC}=400$ (1M) Recall (ef=10)** | `0.89372` | `docs/BENCHMARKS.md` §3 | `results/sweep/scale_1000000_m48_efc400.json` | `ef_search_sweep[0].recall_at_k` | `0.893720` | `cd48e7f` | QPS: 5,905.2, p99: 0.2685 ms |
| **$M=48, \text{efC}=400$ (1M) Recall (ef=50)** | `0.99165` | `docs/BENCHMARKS.md` §3 | `results/sweep/scale_1000000_m48_efc400.json` | `ef_search_sweep[4].recall_at_k` | `0.991650` | `cd48e7f` | QPS: 1,918.8, p99: 0.7254 ms |
| **$M=48, \text{efC}=400$ (1M) Recall (ef=100)** | `0.99803` | `docs/BENCHMARKS.md` §3 | `results/sweep/scale_1000000_m48_efc400.json` | `ef_search_sweep[6].recall_at_k` | `0.998030` | `cd48e7f` | QPS: 1,110.1, p99: 1.2947 ms |
| **$M=48, \text{efC}=400$ (1M) Recall (ef=200)** | `0.99922` | `docs/BENCHMARKS.md` §3 | `results/sweep/scale_1000000_m48_efc400.json` | `ef_search_sweep[8].recall_at_k` | `0.999220` | `cd48e7f` | QPS: 643.9, p99: 2.3104 ms |
| **$M=48, \text{efC}=400$ (1M) Recall (ef=600)** | `0.99944` | `docs/BENCHMARKS.md` §3 | `results/sweep/scale_1000000_m48_efc400.json` | `ef_search_sweep[11].recall_at_k` | `0.999440` | `cd48e7f` | Accuracy saturation point |

---

## 10. Filtered Search & Crossover Claims (Matrix + Sensitivity)

Documented in [`docs/BENCHMARKS.md` §4](../docs/BENCHMARKS.md#4-metadata-filtered-search--selectivity-crossover) and [`README.md`](../README.md). Executed on authentic INRIA Texmex `SIFT1M` ($M=16, \text{efConstruction}=100, \text{seed}=42, k=10, \text{reps}=5$) under clean commits (`84e3c81` for primitive timings, `a4621bc` for `100k` sensitivity & summary on solo P-core `0x0004`, `c39c92b` for `1M` matrix + sensitivity across P-cores `0x0004,0x0010,0x0040,0x0100`). Every value traces directly to a repository JSON artifact with `"git_dirty": false`.

| Metric / Claim | Documented Value | Doc Reference | Source Report JSON | JSON Key Path | Actual JSON Value | Generating Commit | Verification / Notes |
|---|---|---|---|---|---|---|---|
| **Cost Model Constants** | `t_word = 0.3042 ns`, `t_cand = 23.878 ns` | `docs/BENCHMARKS.md` §4.1 | `results/filtered/microbench_cost.json` | `measurements.{t_word_ns,t_cand_ns}` | `0.3042`, `23.878` | `84e3c81` | L1-hot primitive timings (`dim=128, k=10`) |
| **100k Matrix Graph Fingerprint** | `0x80af03bd7aebaade` | `docs/BENCHMARKS.md` §5 | `results/filtered/sensitivity_n100000.json` | `index_build.graph_fingerprint_hex` | `"0x80af03bd7aebaade"` | `a4621bc` | Bit-exact 100k M=16 parity (`sensitivity_n100000.json`: `0.9913` at `16,384`) |
| **100k Mode A Crossover (`R>=0.95` & `0.99`)** | `0.079149` (`[0.075, 0.10]`) | `docs/BENCHMARKS.md` §4.1 | `results/filtered/summary_n100000.json` | `crossovers_primary_0_95[0].crossover_sigma_loglog` | `0.079149` | `a4621bc` | `S2_ef20` (`[lo,hi]=[0.075,0.1]`); identical for `0.99` |
| **100k Mode B Crossover (`R>=0.95`)** | `0.252372` (`[0.20, 0.50]`) | `docs/BENCHMARKS.md` §4.1 | `results/filtered/summary_n100000.json` | `crossovers_primary_0_95[1].crossover_sigma_loglog` | `0.252372` | `a4621bc` | `S2` transitions `ef=400` -> `ef=50` |
| **1M Matrix Graph Fingerprint & RSS** | `0x44044886c62bca5e` | `docs/BENCHMARKS.md` §2.3 | `results/filtered/cell_n1000000_independent_s0.001000.json` | `index_build.{graph_fingerprint_hex,peak_rss_mb}` | `"0x44044886c62bca5e"`, `1015.69` | `c39c92b` | Bit-exact 1M M=16 parity (`606.488 s` build) |
| **1M Complete 24-Cell Grid** | `0.023799`, `0.120868` | `docs/BENCHMARKS.md` §4.1 | `results/filtered/cell_n1000000_{correlated,independent}_s{0.000500,0.001000,0.002000,0.005000,0.010000,0.020000,0.035000,0.050000,0.075000,0.100000,0.200000,0.500000}.json` | `arms[*].{recall_at_k,qps,p99_ms}` | 24 cell JSONs | `c39c92b` | Feeds `plot_filter_collapse.py` |
| **1M Mode A Crossover (`R>=0.95` & `0.99`)** | `0.023799` (`[0.020, 0.035]`) | `docs/BENCHMARKS.md` §4.1 | `results/filtered/summary_n1000000.json` | `crossovers_primary_0_95[0].crossover_sigma_loglog` | `0.023799` | `c39c92b` | `3.33x` leftward shift vs 100k; `S2_ef20` at both brackets |
| **1M Mode B Crossover (`R>=0.95`)** | `0.120868` (`[0.10, 0.20]`) | `docs/BENCHMARKS.md` §4.1 | `results/filtered/summary_n1000000.json` | `crossovers_primary_0_95[1].crossover_sigma_loglog` | `0.120868` | `c39c92b` | `2.09x` leftward shift vs 100k |
| **1M Mode B Crossover (`R>=0.99`)** | Bracket `[0.10, 0.20]` | `docs/BENCHMARKS.md` §4.1 | `results/filtered/summary_n1000000.json` | `crossovers_secondary_0_99[1]` | `bracket=[0.10,0.20], hi_ef=400, null` | `c39c92b` | `target_not_reached_at_lower_bracket` (`0.10`) |
| **1M Mode A `S3` vs `S2_ef20` (`sigma=0.035`)** | `55.38 QPS`, `92.37 QPS` | `docs/BENCHMARKS.md` §4.1 | `results/filtered/cell_n1000000_independent_s0.035000.json` | `arms[0].qps`, `arms[1].{qps,recall_at_k}` | `55.38`, `92.37` (`0.990700`) | `c39c92b` | Post-crossover `S2` win at `1M` `0.035` (`0x0004`) |
| **1M Mode A `S3` (`sigma=0.50`) Speedup** | `1,328.34 QPS`, `15.84 QPS`, `83.9x` | `docs/BENCHMARKS.md` §4.1 | `results/filtered/cell_n1000000_independent_s0.500000.json` | `arms[2].qps`, `arms[0].qps` | `1328.34`, `15.84` | `c39c92b` | `83.9x` speedup (`0x0010`) |
| **1M Mode B `S1_uncap` vs `S3` (`sigma=0.05`)** | `5.45 QPS`, `183.4 ms`, `131.50 QPS` | `docs/BENCHMARKS.md` §4.2 | `results/filtered/cell_n1000000_correlated_s0.050000.json` | `arms[10].{qps,mean_ms,recall_at_k}`, `arms[0].qps` | `5.45`, `183.413132`, `0.993800`, `131.50` | `c39c92b` | `S2` `ef=600` max `0.7860`, `S1_cap4096` `0.4482` |
| **1M Opaque Guardrail (Ind `0.10`, `limit=16384`)** | `0.998500`, `1.0%`, `69.0%` | `docs/BENCHMARKS.md` §4.3 | `results/filtered/sensitivity_n1000000.json` | `opaque_eval_probes[2,4].{recall_at_k,eval_limit_reached_rate}` | `0.998500`, `0.010000` (`0.690000` at `10k`) | `c39c92b` | Preserves recall of `None` (`0.998500`, max `16,503`) |
| **1M Opaque Tail Bound (Corr `0.01`, `limit=16384`)** | `53.729 ms`, `4.797 ms`, `11.20x` | `docs/BENCHMARKS.md` §4.3, `README.md` | `results/filtered/sensitivity_n1000000.json` | `opaque_eval_probes[6,8].{p99_ms,eval_count_max}` | `53.728891` (`max=196017`) -> `4.797383` (`16384`) | `c39c92b` | Bounds runaway opaque closure evaluations |
| **1M Bridge-Hop Sensitivity (`H_max`, Ind `0.001`)** | `0.3000 -> 0.8046 -> 0.9920` (`11.8 -> 121.8 ms`) | `docs/BENCHMARKS.md` §4.3 | `results/filtered/sensitivity_n1000000.json` | `sensitivity_arms[3..5].arm.{recall_at_k,mean_ms}` | `0.3000 -> 0.8046 -> 0.9920` (`11.8 -> 121.8ms`) | `c39c92b` | Mode B `0.001` capped at `0.2548` even at `10*ef` |
| **1M Mode A `S1_cap4096` (`sigma=0.0005`)** | `0.2110` (`100.0%` capped) | `docs/BENCHMARKS.md` §4.2 | `results/filtered/cell_n1000000_independent_s0.000500.json` | `arms[7].{overfetch_cap,recall_at_k,post_filter_cap_reached_rate}` | `4096`, `0.211`, `1.0` | `c39c92b` | All queries hit `overfetch_cap = 4096` |
| **1M Mode A `S1`/`S2`/`S3` (`sigma=0.001`)** | `0.4220` / `54.718 ms` (`98.7%`); `0.7753` / `183.791 ms` (`34.0%`); `1.0000` / `0.250 ms` (`0%`) | `README.md` §Why "search then filter" collapses, `docs/BENCHMARKS.md` §4.2 | `results/filtered/cell_n1000000_independent_s0.001000.json` | `arms[7,3,0].{recall_at_k,p99_ms,post_filter_cap_reached_rate,fewer_than_k_rate}` | `0.422`/`54.717598`/`0.986667`; `0.775333`/`183.790815`/`0.34`; `1.0`/`0.249502`/`0.0` | `c39c92b` | `k/sigma * gamma` exceeds `4096` cap |
| **1M Mode A `S1_cap4096` (`sigma=0.01`)** | `0.9977` (`0.0%` capped) | `docs/BENCHMARKS.md` §4.2 | `results/filtered/cell_n1000000_independent_s0.010000.json` | `arms[7].{recall_at_k,post_filter_cap_reached_rate}` | `0.997667`, `0.0` | `c39c92b` | Uniform predicates avoid cap at `sigma = 0.01` |
| **1M Mode B vs Mode A Crossover Shift** | `0.023799`, `0.120868`, `~5.1x` | `docs/BENCHMARKS.md` §4.1 | `results/filtered/summary_n1000000.json` | `crossovers_primary_0_95[1].crossover_sigma_loglog / [0].crossover_sigma_loglog` | `0.120868 / 0.023799 = 5.0787` | `c39c92b` | Correlated clusters shift `R@10 >= 0.95` crossover higher |
| **1M Mode B `S1`/`S2`/`S3` (`sigma=0.01`)** | `0.2197` / `27.558 ms` (`79.7%`); `0.2923` / `96.721 ms` (`71.3%`); `1.0000` / `2.585 ms` (`0%`) | `README.md` §Why "search then filter" collapses, `docs/BENCHMARKS.md` §4.2 | `results/filtered/cell_n1000000_correlated_s0.010000.json` | `arms[7,3,0].{recall_at_k,p99_ms,post_filter_cap_reached_rate,fewer_than_k_rate}` | `0.219667`/`27.558184`/`0.796667`; `0.292333`/`96.720505`/`0.713333`; `1.0`/`2.585057`/`0.0` | `c39c92b` | Correlated filter collapse at `sigma = 0.01` |
| **1M Mode B `gamma` Sweep (`sigma=0.01`)** | `0.2288–0.2304` (`79.4%`) | `docs/BENCHMARKS.md` §4.3 | `results/filtered/sensitivity_n1000000.json` | `sensitivity_arms[62..65].arm.{recall_at_k,post_filter_cap_reached_rate}` | `0.2296, 0.2288, 0.2294, 0.2304`, `0.794` | `c39c92b` | `gamma in {formula, 1, 2, 5}` all stall at `4096` cap |
| **1M Mode B `S1`/`S2`/`S3` (`sigma=0.075`)** | `0.5539` / `47.658 ms` (`47.3%`); `0.9880` / `2,619.118 ms` (`3.17 QPS`); `0.6643` / `127.462 ms` (`34.2%`); `1.0000` / `13.106 ms` | `README.md` §Why "search then filter" collapses, `docs/BENCHMARKS.md` §4.2 | `results/filtered/cell_n1000000_correlated_s0.075000.json` | `arms[8,10,3,0].{recall_at_k,p99_ms,qps,post_filter_cap_reached_rate,fewer_than_k_rate}` | `0.5539`/`47.657868`/`0.473`; `0.988`/`2619.117908`/`3.17`; `0.6643`/`127.461485`/`0.342`; `1.0`/`13.106245` | `c39c92b` | Uncapping rescues recall at `2.62 s` `p99` tail cost |
| **1M Mode B `S1`/`S2`/`S3` (`sigma=0.50`)** | `0.9635` / `6.636 ms` (`0.0%`); `0.9635` / `6.629 ms`; `0.9882` / `6.393 ms` (`0.0%`); `1.0000` / `60.197 ms` | `README.md` §Why "search then filter" collapses, `docs/BENCHMARKS.md` §4.2 | `results/filtered/cell_n1000000_correlated_s0.500000.json` | `arms[8,10,3,0].{recall_at_k,p99_ms,post_filter_cap_reached_rate,fewer_than_k_rate}` | `0.96345`/`6.636354`/`0.0`; `0.96345`/`6.628499`; `0.9882`/`6.393232`/`0.0`; `1.0`/`60.197334` | `c39c92b` | High-selectivity `S2` outperforms `S1` and `S3` |

---

## 11. Vector Quantization (`SQ8` & `PQ`) Claims (`100k` & `1M`)

Documented in [`docs/BENCHMARKS.md` §5](../docs/BENCHMARKS.md#5-vector-quantization-sq8--pq16pq32). Executed on authentic INRIA Texmex `SIFT1M` ($D=128$, `L2Squared`, $k=10$, $Q=10,000$, $\text{seed}=42$) across `100k` (`11` arms) and `1M` (`9` arms), plus the kernel microbenchmark. All `23` JSON files record `"git_commit": "9f79165"`, `"git_dirty": false`, `"measured_this_run": true`, and `"warmup_performed": true`.

| Metric / Claim | Documented Value | Doc Reference | Source Report JSON | JSON Key Path | Actual JSON Value | Generating Commit | Verification / Notes |
|---|---|---|---|---|---|---|---|
| **`f32_l2_squared` Microbench** | `512`, `39.6600` | `docs/BENCHMARKS.md` §5.1 | `results/quantized/microbench_kernels.json` | `kernels[0].{bytes_per_vector,median_ns_per_eval,evals_per_sec}` | `512`, `39.6600`, `25214321.73` | `9f79165` | 8-way unrolled raw `f32` baseline |
| **`sq8_query_shifted` (Way A)** | `128`, `47.1285`, `0.84x` | `docs/BENCHMARKS.md` §5.1 | `results/quantized/microbench_kernels.json` | `kernels[1].{bytes_per_vector,median_ns_per_eval,evals_per_sec}` | `128`, `47.1285`, `21218583.24` | `9f79165` | Default SQ8 kernel |
| **`sq8_norm_expanded` (Way B)** | `132`, `36.9335`, `1.2760x` | `docs/BENCHMARKS.md` §5.1 | `results/quantized/microbench_kernels.json` | `kernels[2].{bytes_per_vector,median_ns_per_eval,evals_per_sec}`, `way_a_vs_way_b.speedup_way_b_over_way_a` | `132`, `36.9335`, `27075690.09`, `1.2760` | `9f79165` | Rejected for cancellation |
| **Way A vs Way B Error** | `1.7156e-7`, `3.9406e-6`, `4.6115e-5`, `63.9910` | `docs/BENCHMARKS.md` §5.1 | `results/quantized/microbench_kernels.json` | `way_a_vs_way_b.{standard_max_rel_err_way_a,standard_max_rel_err_way_b,adversarial_offset_max_abs_err_way_a,adversarial_offset_max_abs_err_way_b,recommended_default_kernel}` | `1.715610461837e-7`, `3.940569102027e-6`, `4.611538315658e-5`, `63.99096236752`, `"query_shifted"` | `9f79165` | Way B fails catastrophic cancellation |
| **`pq16_adc` Kernel Speed** | `16`, `9.8310`, `4.03x` | `docs/BENCHMARKS.md` §5.1 | `results/quantized/microbench_kernels.json` | `kernels[3].{bytes_per_vector,median_ns_per_eval,evals_per_sec}` | `16`, `9.8310`, `101719051.98` | `9f79165` | L2-hot speedup |
| **`pq32_adc` Kernel Speed** | `32`, `20.1700`, `1.97x` | `docs/BENCHMARKS.md` §5.1 | `results/quantized/microbench_kernels.json` | `kernels[4].{bytes_per_vector,median_ns_per_eval,evals_per_sec}` | `32`, `20.1700`, `49578582.05` | `9f79165` | L2-hot speedup |
| **`100k` Observed Timing Audit** | `620.80 s`, `4,025.75 s` | `docs/BENCHMARKS.md` §5.2 | `results/quantized/arm_n100000_*.json` | `sum(total_build_time_s)`, sweep sums | `620.80 s` + `4025.75 s` = `4646.55 s` | `9f79165` | 11 `100k` arms |
| **`1M` Sharded Timing Audit** | `244.06` core-min | `docs/BENCHMARKS.md` §5.2 | `results/quantized/arm_n1000000_*.json` | `sum(total_build_time_s)`, sweep sums | `6071.93 s` + `8571.46 s` = `14643.39 s` | `9f79165` | 9 `1M` arms |
| **`100k` Steady-State `f32_m16` Payload** | `657.57 B/vec` | `docs/BENCHMARKS.md` §5.2 | `results/quantized/summary_n100000.json` | `arms[0].steady_state_bytes_per_vector` | `657.5706` | `9f79165` | `f32_m16` baseline |
| **`100k` Steady-State `SQ8-Only` (`M=16`)** | `272.55 B/vec` | `docs/BENCHMARKS.md` §5.2 | `results/quantized/summary_n100000.json` | `arms[1,2].steady_state_bytes_per_vector` | `272.5520`, `272.5520` | `9f79165` | `sq8_only_f32graph` & `qbuild` |
| **`100k` Steady-State `SQ8` `M=32` Arms** | `400.22 B/vec` | `docs/BENCHMARKS.md` §5.2 | `results/quantized/summary_n100000.json` | `arms[4,5].steady_state_bytes_per_vector` | `400.2207`, `912.2207` | `9f79165` | `sq8_only_m32` & `rerank_m32` |
| **`100k` Steady-State `PQ-Only` Arms** | `161.84 B/vec`, `177.84 B/vec` | `docs/BENCHMARKS.md` §5.2 | `results/quantized/summary_n100000.json` | `arms[6,8,7].steady_state_bytes_per_vector` | `161.8422`, `161.8422`, `177.8422` | `9f79165` | `pq16_only` & `pq32_only` |
| **`100k` Steady-State `PQ+Rerank` Arms** | `673.84 B/vec`, `689.84 B/vec` | `docs/BENCHMARKS.md` §5.2 | `results/quantized/summary_n100000.json` | `arms[9,10].steady_state_bytes_per_vector` | `673.8422`, `689.8422` | `9f79165` | `pq16_rerank` & `pq32_rerank` |
| **`1M` Steady-State `f32_m16` Payload** | `660.91` | `docs/BENCHMARKS.md` §5.2 | `results/quantized/summary_n1000000.json` | `arms[0].steady_state_bytes_per_vector` | `660.9129` | `9f79165` | `f32_m16` baseline |
| **`1M` Steady-State `SQ8-Only` (`M=16`)** | `272.54` (`-58.8%`) | `docs/BENCHMARKS.md` §5.2 | `results/quantized/summary_n1000000.json` | `arms[1,2].steady_state_bytes_per_vector` | `272.5361`, `272.5361` | `9f79165` | `sq8_only_f32graph` & `qbuild` |
| **`1M` Steady-State `SQ8+Rerank` & `M=32`** | `784.54` (`+18.7%`), `400.28` (`-39.4%`) | `docs/BENCHMARKS.md` §5.2 | `results/quantized/summary_n1000000.json` | `arms[3,4].steady_state_bytes_per_vector` | `784.5361`, `400.2836` | `9f79165` | `sq8_rerank` & `sq8_only_m32` |
| **`1M` Steady-State `PQ-Only` Arms** | `160.67` (`-75.7%`), `176.67` (`-73.3%`) | `docs/BENCHMARKS.md` §5.2 | `results/quantized/summary_n1000000.json` | `arms[5,6].steady_state_bytes_per_vector` | `160.6651`, `176.6651` | `9f79165` | `pq16_only` & `pq32_only` |
| **`1M` Steady-State `PQ+Rerank` Arms** | `672.67` (`+1.8%`), `688.67` (`+4.2%`) | `docs/BENCHMARKS.md` §5.2 | `results/quantized/summary_n1000000.json` | `arms[7,8].steady_state_bytes_per_vector` | `672.6651`, `688.6651` | `9f79165` | `pq16_rerank` & `pq32_rerank` |
| **`100k` Streaming Build Peak RSS** | `48.90 MiB` (`-44.2%`) | `docs/BENCHMARKS.md` §5.2 | `results/quantized/summary_n100000.json` | `arms[2,8].build_peak_rss_mb` | `48.90`, `48.90` | `9f79165` | `sq8_only_qbuild` & `pq16_only_qbuild` |
| **`1M` Streaming Build Peak RSS** | `277.29` (`-64.4%`) | `docs/BENCHMARKS.md` §5.2 | `results/quantized/summary_n1000000.json` | `arms[2].build_peak_rss_mb` | `277.29` (vs `778.37`, `642.71`) | `9f79165` | `sq8_only_qbuild` (`< 300 MiB`) |
| **Isolated Query RSS (`pq16_only`, `100k / 1M`)** | `28.13 MiB`, `169.55` (`-73.6%`) | `docs/BENCHMARKS.md` §5.2 | `results/quantized/summary_n{100000,1000000}.json` | `arms[6,5].query_serving_peak_rss_mb` | `28.13`, `169.55` | `9f79165` | Isolated child RSS |
| **Isolated Query RSS (`pq32_only`, `100k / 1M`)** | `29.22 MiB`, `184.67` (`-71.3%`) | `docs/BENCHMARKS.md` §5.2 | `results/quantized/summary_n{100000,1000000}.json` | `arms[7,6].query_serving_peak_rss_mb` | `29.22`, `184.67` | `9f79165` | Isolated child RSS |
| **Isolated Query RSS (`sq8_only`, `100k / 1M`)** | `38.61 MiB`, `276.02` (`-57.1%`) | `docs/BENCHMARKS.md` §5.2 | `results/quantized/summary_n{100000,1000000}.json` | `arms[1,2].query_serving_peak_rss_mb` | `38.61`, `276.02` | `9f79165` | Isolated child RSS |
| **`SQ8-Only M=16` Recall Ceilings (`100k / 1M`)** | `0.987780`, `0.98764` | `docs/BENCHMARKS.md` §5.2 | `results/quantized/arm_n{100000,1000000}_sq8_only_f32graph.json` | `sweep[11].recall_at_k` (`ef=600`) | `0.987780`, `0.987640` | `9f79165` | Also `sq8_only_qbuild` `0.987760` / `0.98767` |
| **`SQ8-Only M=32` Recall Ceilings (`100k / 1M`)** | `0.990600`, `0.98898` | `docs/BENCHMARKS.md` §5.2 | `results/quantized/arm_n{100000,1000000}_sq8_only_m32.json` | `sweep[11].recall_at_k` (`ef=600`) | `0.990600`, `0.988980` | `9f79165` | `M=32` ceiling |
| **`PQ16-Only` Recall Ceilings (`100k / 1M`)** | `0.615190`, `0.54520` | `docs/BENCHMARKS.md` §5.2 | `results/quantized/arm_n{100000,1000000}_pq16_only_f32graph.json` | `sweep[6,9].recall_at_k` | `0.615190`, `0.545200` | `9f79165` | `pq16_only_qbuild` (`100k`) `0.616130` |
| **`PQ32-Only` Recall Ceilings (`100k / 1M`)** | `0.764610`, `0.72305` | `docs/BENCHMARKS.md` §5.2 | `results/quantized/arm_n{100000,1000000}_pq32_only_f32graph.json` | `sweep[8,11].recall_at_k` | `0.764610`, `0.723050` | `9f79165` | Unreranked PQ saturation |
| **`100k` `SQ8+Rerank R=20` Recovery (`M=16,32`)** | `0.993700`–`0.997120`, `0.999380`–`0.999990` | `docs/BENCHMARKS.md` §5.2 | `results/quantized/arm_n100000_sq8_rerank_{f32graph,m32}.json` | `sweep[6,11].recall_at_k` | `0.993700`, `0.997120`; `0.999380`, `0.999990` | `9f79165` | `100%` `FullBeam` match |
| **`1M` `SQ8+Rerank R=20` Recovery (`M=16`)** | `0.98060`..`0.99804` | `docs/BENCHMARKS.md` §5.2 | `results/quantized/arm_n1000000_sq8_rerank_f32graph.json` | `sweep[6,11].recall_at_k` | `0.980600`, `0.998040` | `9f79165` | `R=20 == FullBeam` |
| **`100k` `PQ16+Rerank` Speedup (`R>=0.99`)** | `+40.9%` (`5,269.0` vs `3,738.9`) | `docs/BENCHMARKS.md` §5.2 | `results/quantized/arm_n100000_{pq16_rerank_f32graph,f32_m16}.json` | `sweep[55].qps`, `sweep[6].qps` | `5269.00` vs `3738.87` | `9f79165` | `pq16_rerank` ceiling `0.997260` |
| **`100k` `PQ32+Rerank` (`ef=100, R=100`)** | `0.99178` / `5,449.6 QPS` | `docs/BENCHMARKS.md` §5.2 | `results/quantized/arm_n100000_pq32_rerank_f32graph.json` | `sweep[36].{recall_at_k,qps}` | `0.99178`, `5449.62` | `9f79165` | High-recall 100k point |
| **`1M` `PQ16+Rerank` Speedup (`R>=0.99`)** | `+27.0%`, `-40.2%` (`1,553.9 QPS`, `0.8536 ms`) | `docs/BENCHMARKS.md` §5.2 | `results/quantized/arm_n1000000_{pq16_rerank_f32graph,f32_m16}.json` | `sweep[57].{recall_at_k,qps,p99_ms}` | `0.991800`, `1553.86`, `0.853600` | `9f79165` | Beats `f32_m16` QPS and `p99` |
| **`1M` `PQ32+Rerank` Speedup (`R>=0.995`)** | `994.0 QPS` (`+49.8%`) | `docs/BENCHMARKS.md` §5.2 | `results/quantized/arm_n1000000_{pq32_rerank_f32graph,f32_m16}.json` | `sweep[57].qps` vs `sweep[9].qps` | `994.00` vs `663.44` | `9f79165` | `ef=300, FB` |
| **`100k` `SQ8` `Q-Direct` vs `f32_graph` Parity** | `0.987760`, `0.987780` | `docs/BENCHMARKS.md` §5.2 | `results/quantized/arm_n100000_sq8_only_{qbuild,f32graph}.json` | `sweep[11].recall_at_k` | `0.987760`, `0.987780` | `9f79165` | Near-zero quantization graph drift |
| **`1M` `SQ8` `Q-Direct` vs `f32_graph` Parity** | `+0.00024` (`ef=100`), `0.98767` | `docs/BENCHMARKS.md` §5.2 | `results/quantized/arm_n1000000_sq8_only_{qbuild,f32graph}.json` | `sweep[6,11].recall_at_k` | `0.972200`, `0.987670` vs `0.971960`, `0.987640` | `9f79165` | `< 300 MiB` build RSS |
| **`100k` `PQ16` `Q-Direct` vs `f32_graph` Parity** | `0.616130`, `0.615190` | `docs/BENCHMARKS.md` §5.2 | `results/quantized/arm_n100000_pq16_only_{qbuild,f32graph}.json` | `sweep[11].recall_at_k` | `0.616130`, `0.615190` | `9f79165` | `qbuild` fingerprint `0x7328beaf5527e6d4` |
| **Fingerprint Continuity (`100k`)** | `0x80af03bd7aebaade`, `0xa57cab3db2d6766f` | `docs/BENCHMARKS.md` §5.2 | `results/quantized/summary_n100000.json`, `results/sweep/scale_100000_m{16,32}_efc{100,200}.json` | `arms[0,1,3,6,7,9,10].graph_fingerprint_hex` | `"0x80af03bd7aebaade"`, `"0xa57cab3db2d6766f"` | `9f79165` | Exact sweep parity |
| **Fingerprint Continuity (`1M`)** | `0x44044886c62bca5e`, `0xb8ddb30d73d248c5` | `docs/BENCHMARKS.md` §5.2 | `results/quantized/summary_n1000000.json`, `results/sweep/scale_1000000_m{16,32}_efc{100,200}.json` | `arms[0,1,3,5,6,7,8].graph_fingerprint_hex` | `"0x44044886c62bca5e"`, `"0xb8ddb30d73d248c5"` | `9f79165` | Exact sweep parity |

---

## 12. Head-to-Head vs FAISS `IndexHNSWFlat` Claims (`100k` & `1M`)

Documented in [`docs/BENCHMARKS.md` §6](../docs/BENCHMARKS.md#6-head-to-head-vs-faiss-indexhnswflat-windows-sse2-baseline) and [`README.md`](../README.md). Evaluates `#![forbid(unsafe_code)]`, `std`-only Rust `HnswIndex` against `faiss-cpu 1.15.1` `IndexHNSWFlat(128, M, METRIC_L2)` across all `23` JSON files in `results/compare/`.

| Metric / Claim | Documented Value | Doc Reference | Source Report JSON | JSON Key Path | Actual JSON Value | Generating Commit | Verification / Notes |
|---|---|---|---|---|---|---|---|
| **FAISS SIMD Baseline (`SIMDLevel_NONE`)** | `faiss-cpu 1.15.1`, `SIMDLevel_NONE` (`avx2_available: false`) | `docs/BENCHMARKS.md` §1 | `results/compare/faiss_*.json` | `faiss.{version,simd_level_name,simd_level,has_dynamic_dispatch,compiled_simd_levels,avx2_available}` | `"1.15.1"`, `"NONE"`, `0`, `false`, `1`, `false` | `9f79165` | Windows SSE2 baseline |
| **`100k` `T=1` Build Time (`C1`/`C2`/`C3`)** | `18.163`/`29.926`/`79.651` vs `18.040`/`20.368`/`41.807` | `docs/BENCHMARKS.md` §6.1 | `results/compare/{rust,faiss}_n100000_{C1,C2,C3}.json` | `index_build.build_time_s` | `18.162925`, `29.926087`, `79.650798` vs `18.040275`, `20.367966`, `41.807119` | `9f79165` | Single-thread build ratios |
| **`1M` `T=1` Build Time (`C1`/`C2`/`C3`)** | `313.285`/`625.665`/`1,562.147` vs `277.695`/`404.120`/`782.080` | `docs/BENCHMARKS.md` §6.1 | `results/compare/{rust,faiss}_n1000000_{C1,C2,C3}.json` | `index_build.build_time_s` | `313.285410`, `625.664806`, `1562.147163` vs `277.694973`, `404.119552`, `782.080357` | `9f79165` | Concurrent vs solo build |
| **`100k C2` OpenMP Build Asymmetry (`8.96x`)** | `4.116`, `3.339`, `8.96x` | `docs/BENCHMARKS.md` §6.1 | `results/compare/faiss_n100000_C2_{t6,t16}.json`, `results/compare/rust_n100000_C2.json` | `index_build.build_time_s` | `4.115535` (`T=6`), `3.338602` (`T=16`) vs `29.926087` | `9f79165` | OpenMP multi-thread build |
| **`1M C2` OpenMP Build Asymmetry (`8.19x`)** | `99.225`, `76.360`, `8.19x` | `docs/BENCHMARKS.md` §6.1 | `results/compare/faiss_n1000000_C2_{t6,t16}.json`, `results/compare/rust_n1000000_C2.json` | `index_build.build_time_s` | `99.225319` (`T=6`), `76.359597` (`T=16`) vs `625.664806` | `9f79165` | `6.81x` vs `0xffff` `520.115` |
| **`100k` Graph Bytes/Vec Parity (`C1`/`C2`/`C3`)** | `81.90`/`145.57`/`273.41` vs `80.55`/`144.25`/`272.09` | `docs/BENCHMARKS.md` §6.1 | `results/compare/{rust,faiss}_n100000_{C1,C2,C3}.json` | `memory_profile.graph_only_bytes_per_vector` | `81.90`, `145.57`, `273.41` vs `80.55`, `144.25`, `272.09` | `9f79165` | Graph bytes parity |
| **`1M` Graph Bytes/Vec Parity (`C1`/`C2`/`C3`)** | `85.44`/`148.91`/`272.33` vs `80.57`/`144.26`/`272.11` | `docs/BENCHMARKS.md` §6.1 | `results/compare/{rust,faiss}_n1000000_{C1,C2,C3}.json` | `memory_profile.graph_only_bytes_per_vector` | `85.44`, `148.91`, `272.33` vs `80.57`, `144.26`, `272.11` | `9f79165` | Graph bytes parity |
| **`100k` Isolated Peak RSS Savings (`~92 MiB`)** | `75.96`/`82.11`/`93.68` vs `167.89`/`174.00`/`186.09` | `docs/BENCHMARKS.md` §6.1 | `results/compare/{rust,faiss}_n100000_{C1,C2,C3}.json` | `memory_profile.peak_rss_mb` | `75.96`, `82.11`, `93.68` vs `167.89`, `174.00`, `186.09` | `9f79165` | Rust saves `~92 MiB` |
| **`1M` Isolated Peak RSS Gap (`524.01`–`525.51 MiB`)** | `594.31`/`654.53`/`776.42` vs `1,118.32`/`1,180.04`/`1,301.15` | `docs/BENCHMARKS.md` §6.1 | `results/compare/{rust,faiss}_n1000000_{C1,C2,C3}.json` | `memory_profile.peak_rss_mb` | `594.31`, `654.53`, `776.42` vs `1118.32`, `1180.04`, `1301.15` | `9f79165` | Zero-copy borrow saves base matrix |
| **`100k C1` Matched-Recall Crossover** | `0.8655x`, `0.9058x`, `1.0392x`, `1.1562x`, `1.2582x` | `docs/BENCHMARKS.md` §6.2 | `results/compare/matched_recall_summary.json` | `comparisons[0].targets[0..4].{qps_ratio_rust_over_faiss,p99_ratio_faiss_over_rust}` | `0.8655337547008191`, `0.9058087356869025`, `1.0391883329696225`, `1.15617121090121`, `1.2581976800488293` | `9f79165` | Rust overtakes FAISS at `0.98` |
| **`1M C1` Matched-Recall Crossover & Ceiling** | `0.8121x`, `0.9224x`, `1.2546x`, `1.3793x` | `docs/BENCHMARKS.md` §6.2 | `results/compare/matched_recall_summary.json`, `results/compare/{rust,faiss}_n1000000_C1.json` | `comparisons[6].targets[0..2].{qps_ratio_rust_over_faiss,p99_ratio_faiss_over_rust}` | `0.8121056830689322`, `0.9223982750463077`, `1.2546315362670901` / `1.379263659358551`; `ef=600`: `0.994700` vs `0.989550` | `9f79165` | FAISS `C1` caps at `0.98955` |
| **`100k C2` & `C3` Default Deficits** | `0.7159x`..`0.7987x` (`C2`), `0.7045x`..`0.8255x` (`C3`) | `docs/BENCHMARKS.md` §6.2 | `results/compare/matched_recall_summary.json` | `comparisons[1,2].targets[*].qps_ratio_rust_over_faiss` | `0.7159041401223563`..`0.7986629238506597`; `0.7044733923513672`..`0.8255408320143931` | `9f79165` | `100k` matched-recall ratios |
| **`1M C2` & `C3` Default Deficits** | `0.6241x`, `0.6781x`, `0.5023x`, `0.7223x` | `docs/BENCHMARKS.md` §6.2 | `results/compare/matched_recall_summary.json` | `comparisons[7,8].targets[*].qps_ratio_rust_over_faiss` | `0.6241019307751231`..`0.6780533801267214`; `0.5022662023380471`..`0.722302012830167` | `9f79165` | Default shrink backfill cost |
| **`100k C2-nkp` Build & Matched Parity** | `-23.56%` (`22.876`), `0.9772x` | `docs/BENCHMARKS.md` §6.1–6.2 | `results/compare/rust_n100000_C2-nkp.json`, `results/compare/matched_recall_summary.json` | `index_build.build_time_s`, `comparisons[3].targets[4].qps_ratio_rust_over_faiss` | `22.876345`, `0.977171009478484` | `9f79165` | Closes gap vs FAISS |
| **`1M C2-nkp` Build, Ceiling & Crossover** | `-31.46%` (`428.827`), `0.99914`, `1.0371x`, `1.5661x` | `docs/BENCHMARKS.md` §6.1–6.2 | `results/compare/rust_n1000000_C2-nkp.json`, `results/compare/matched_recall_summary.json` | `index_build.build_time_s`, `ef_search_sweep[11].recall_at_k` | `428.827494`, `0.999140`; `1.0371068517041508` / `1.566114342804829` | `9f79165` | Exceeds FAISS `C2` `0.99872` ceiling |
| **FAISS `ffi_delta_us` Medians (`100k`/`1M`/All)** | `6.3050 us/q`, `7.9195 us/q`, `7.0058 us/q` | `docs/BENCHMARKS.md` §6.2 | `results/compare/faiss_n{100000,1000000}_C{1,2,3}.json` | `median(ef_search_sweep[*].ffi_delta_us)` | `6.3050`, `7.9195`, `7.0058` | `9f79165` | Small fraction of `p99` margins |
| **FAISS `ndis/q` & `ns/ndis` Scaling (`100k -> 1M`)** | `1.17x–1.62x`, `1.26x–1.53x` | `docs/BENCHMARKS.md` §6.2 | `results/compare/faiss_n{100000,1000000}_C{1,2,3}.json` | `ef_search_sweep[*].{dist_evals_mean,mode1_mean_ms}` | `1.17x–1.62x`, `1.26x–1.53x` | `9f79165` | Exceeds `24 MiB` L3 cache |
| **`100k C2` Multi-Thread `T=6`/`T=16` Scaling** | `0.8991x`..`0.6827x`, `0.6547x`..`0.9736x`..`0.8136x`, `86.2k..23.3k` | `docs/BENCHMARKS.md` §6.2 | `results/compare/matched_recall_summary.json`, `results/compare/{rust,faiss}_n100000_C2_{t6,t16}.json` | `comparisons[4,5].targets[*].qps_ratio_rust_over_faiss` | `T=6`: `0.8991`..`0.6827`; `T=16`: `0.6547`..`0.9736`..`0.8136` | `9f79165` | Affinities `0x0555` & `0xffff` |
| **`1M C2` `T=6` Multi-Thread Scaling** | `0.8884x`, `0.8731x`, `0.9393x`, `0.8746x`, `0.9163x` | `docs/BENCHMARKS.md` §6.2 | `results/compare/matched_recall_summary.json`, `results/compare/rust_n1000000_C2_t6.json` | `comparisons[10].targets[0..4].qps_ratio_rust_over_faiss` | `0.888387`, `0.873056`, `0.939287`, `0.874600`, `0.916256` | `9f79165` | Solo `0x0555` run |
| **`1M C2` `T=16` Multi-Thread Scaling** | `0.8351x`, `0.8838x`, `0.8856x`, `0.9054x`, `0.8738x`, `2590.72`, `2580.75` | `docs/BENCHMARKS.md` §6.2 | `results/compare/matched_recall_summary.json`, `results/compare/{rust,faiss}_n1000000_C2_t16.json` | `comparisons[11].targets[0..4].qps_ratio_rust_over_faiss`, `ef_search_sweep[11].mode1_qps` | `0.835073`, `0.883846`, `0.885628`, `0.905403`, `0.873822`; `2590.72` vs `2580.75` | `9f79165` | Solo `0xffff` run |
| **`100k` Sweep Continuity (`C1`/`C2`/`C3`)** | Bit-exact fp continuity | `docs/BENCHMARKS.md` §3 | `results/compare/rust_n100000_{C1,C2,C3,C2_t6,C2_t16}.json`, `results/sweep/scale_100000_m{8,16,32}_efc{100,100,200}.json` | `index_build.graph_fingerprint_hex` | `"0xbf5cb3d639e2ad61"`, `"0x80af03bd7aebaade"`, `"0xa57cab3db2d6766f"` | `9f79165` | Exact sweep parity |
| **`1M` Sweep Continuity (`C1`/`C2`/`C3`)** | Bit-exact fp continuity | `docs/BENCHMARKS.md` §3 | `results/compare/rust_n1000000_{C1,C2,C3,C2_t6,C2_t16}.json`, `results/sweep/scale_1000000_m{8,16,32}_efc{100,100,200}.json` | `index_build.graph_fingerprint_hex` | `"0x2a4259464f4c1acd"`, `"0x44044886c62bca5e"`, `"0xb8ddb30d73d248c5"` | `9f79165` | Exact sweep parity |
| **`1M` `C2-nkp` Continuity** | `0x3f201e949db2694b` | `docs/BENCHMARKS.md` §2.3 | `results/compare/rust_n1000000_C2-nkp.json`, `results/sift1m/ablation_no_keep_pruned_1m.json` | `index_build.graph_fingerprint_hex` | `"0x3f201e949db2694b"` | `9f79165` | Exact ablation parity |
| **`1M C2` Isolated Peak RSS Gap (`525.5 MiB`)** | `654.5 MiB` vs `1,180.0 MiB` (`525.5 MiB`) | `README.md` | `results/compare/{rust,faiss}_n1000000_C2.json` | `faiss.memory_profile.peak_rss_mb - rust.memory_profile.peak_rss_mb` | `1180.04 - 654.53 = 525.51` | `9f79165` | Base-matrix zero-copy gap |
| **`1M C2` FAISS Query Speedup (`~1.5x`)** | `1.5x` | `README.md` | `results/compare/matched_recall_summary.json` | `1.0 / comparisons[7].targets[0..4].qps_ratio_rust_over_faiss` | `1.5294`, `1.5787`, `1.6023`, `1.5110`, `1.4748` | `9f79165` | Matched-recall speedup range |
| **`1M` Summary Table: `Rust C2`** | `0.363 ms` / `2,756`, `1.380 ms` / `724` | `README.md` | `results/compare/matched_recall_summary.json` | `comparisons[7].targets[1,4].rust.{interpolated_mean_ms,interpolated_qps}` | `0.362848`/`2755.8408`; `1.380493`/`724.3616` | `9f79165` | 1M single-thread interpolation |
| **`1M` Summary Table: `Rust C2-nkp`** | `0.293 ms` / `3,413`, `0.903 ms` / `1,108` | `README.md` | `results/compare/matched_recall_summary.json` | `comparisons[9].targets[1,4].rust.{interpolated_mean_ms,interpolated_qps}` | `0.292996`/`3413.0689`; `0.902610`/`1107.9370` | `9f79165` | `1.04x` QPS @ `0.995` |
| **`1M` Summary Table: `FAISS C2`** | `0.230 ms` / `4,351`, `0.936 ms` / `1,068` | `README.md` | `results/compare/matched_recall_summary.json` | `comparisons[7].targets[1,4].faiss.{interpolated_mean_ms,interpolated_qps}` | `0.229839`/`4350.5400`; `0.936059`/`1068.2959` | `9f79165` | `SIMD=NONE` baseline |
| **`1M` Summary Table: `Rust C1` vs `FAISS C1`** | `0.409` vs `0.377 ms` (`2,446` vs `2,652`), `0.737` vs `0.925 ms` (`1,357` vs `1,082`) | `README.md` | `results/compare/matched_recall_summary.json` | `comparisons[6].targets[1,2].{rust,faiss}.{interpolated_mean_ms,interpolated_qps}` | `0.408838`/`2445.9456` vs `0.377075`/`2651.7239`; `0.737002`/`1356.9042` vs `0.924622`/`1081.5161` | `9f79165` | `M=8` crossover @ `0.98` |

