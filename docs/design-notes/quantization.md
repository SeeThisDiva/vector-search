# Vector Quantization (SQ8 & PQ) — Architecture & Design

> **Engineering Invariants:** 100% Safe Rust (`#![forbid(unsafe_code)]`), standard library only (`std`) in `vector-search`, zero heap allocations in timed query paths (`QuantizedSearchScratch`), strict preservation of `f32` `HnswIndex` graph fingerprints and outputs, deterministic `(distance, id)` tie-breaking, and clean-commit JSON provenance. For measured empirical results, see [`docs/BENCHMARKS.md`](../BENCHMARKS.md).

---

## 1. Motivation & Module Separation

Compact `u32` flat adjacency storage (`HnswNodeMeta` + `layer0` arena + `upper_arena`) reduces 1M `M=16` HNSW graph memory to `148.91 B/vector` (`142.01 MiB`), leaving the raw `f32` vector matrix (`512.00 B/vector`, `488.28 MiB`) as `77.5%` of total index payload. Compressing base vectors into `u8` representations cuts memory footprint and reduces cache-line traffic during random graph traversal:

- **Scalar Quantization (`SQ8`, `src/quantized/sq8.rs`):** Per-dimension linear min/max quantization (`128 B/vector` for $D=128$, `4x` vector compression).
- **Product Quantization (`PQ`, `src/quantized/pq.rs`):** Subspace $k$-means++ + Lloyd quantization across $M_{\text{pq}} \in \{16, 32\}$ subspaces with $K=256$ centroids (`16 B/vector` or `32 B/vector` at $D=128$, `32x` / `16x` vector compression) and L1-resident Asymmetric Distance Computation (ADC) lookup tables.

To make regressions on the `f32` engine structurally impossible, `src/hnsw/` (`HnswIndex`) is untouched. All quantized indexes live in [`src/quantized/`](../../src/quantized/mod.rs):
- `graph.rs`: `CompactHnswGraph`, `QuantizedDistanceSource` trait, and `QuantizedSearchScratch<Q>`.
- `sq8.rs`: `Sq8Quantizer`, `Sq8Vectors`, `HnswSq8Index`, streaming `.fvecs` builder, and snapshot persistence.
- `pq.rs`: `PqTrainer` (`DeterministicRng` subsampling + $k$-means++ + `f64` Lloyd refinement), `PqVectors`, `HnswPqIndex`, and snapshot persistence.

---

## 2. Shared Compact Graph & Build Precision Modes

`CompactHnswGraph` decouples adjacency storage from vector lifetimes (`'a`) so `HnswSq8Index` and `HnswPqIndex` own their quantized vectors cleanly without retaining raw `f32` rows in memory-first configurations:

1. **`QuantizedBuildMode::Float32GraphThenQuantize`:** Constructs topology via `CompactHnswGraph::from_hnsw_index(&idx)`, producing the bit-identical `graph_fingerprint()` as `HnswIndex` (`0x80af03bd7aebaade` at 100k `M=16`, `0x44044886c62bca5e` at 1M `M=16`) before releasing the temporary `f32` graph and matrix.
2. **`QuantizedBuildMode::QuantizedDirect`:** Builds directly via `CompactHnswGraph::build_with_source(&source, config)` using symmetric quantized distances (`u8-u8` SQ8 or PQ SDC table). When paired with two-pass streaming `.fvecs` calibration/encoding (`4,096`-vector chunks), raw `f32` vectors are never resident in RAM, reducing both build-time and query-serving OS RSS below `300 MiB` at 1M vectors.

`QuantizedSearchScratch<Q>` preallocates `tracker`, `frontier`, `results`, `raw_candidates`, `rerank_candidates`, and `query_state` once so timed hot paths perform zero allocations.

---

## 3. Scalar Quantization (SQ8) Kernels & Storage Modes

### 3.1 Calibration & Safe Encoding

Calibration computes $\text{min}_j, \text{max}_j$ in `f64` over all $N$ vectors (`2.0 KiB` total parameter state for $D=128$: `mins`, `scales`, `inv_scales`, `scales_sq`). Encoding maps:
$$c_{i,j} = \operatorname{round\_clamp}_{[0, 255]}\!\left((v_{i,j} - \text{min}_j) \cdot s_j^{-1}\right)$$
When $\text{min}_j == \text{max}_j$, `inv_scale_j = 0.0` so $c_{i,j} = 0$ and dequantization is exact without NaN or division by zero. Streaming `.fvecs` calibration matches in-memory calibration bit-for-bit.

### 3.2 Query-Shifted Kernel (Default) vs. Norm-Expanded Kernel

We eliminate inner-loop division while keeping `#![forbid(unsafe_code)]` via `as_chunks::<8>()` 8-way unrolling:
- **Kernel A (`l2_squared_sq8_shifted`, Default):** Precomputes $\tilde{q}_j = q_j - \text{min}_j$ once per query (`512 B` L1-resident) and sums $(\tilde{q}_j - s_j c_{i,j})^2$. Every summand is a non-negative square, eliminating catastrophic cancellation and adding zero extra per-vector bytes.
- **Kernel B (Norm-Expanded Alternative):** Expands $(\tilde{q}_j - s_j c_{i,j})^2 = \sum \tilde{q}_j^2 - 2\sum (\tilde{q}_j s_j) c_{i,j} + B_i$. Despite clearing a `1.28x` L2-hot microbenchmark edge over Kernel A, it costs `+4 B/vec` for precomputed $B_i$ and fails catastrophic cancellation under large coordinate offsets (`63.99` adversarial error vs `4.61e-5` for Kernel A), so Kernel A is the default.
- **Symmetric Kernel:** Exploits $\text{min}_j$ cancellation in $d_{\text{sym}}(\mathbf{c}_a, \mathbf{c}_b) = \sum s_j^2 (c_{a,j} - c_{b,j})^2$.

### 3.3 Storage Modes & Top-$R$ Reranking

- **Memory-First (`Sq8Only`):** Owns `CompactHnswGraph` + `Sq8Vectors` (and binary `write_snapshot`/`read_snapshot` persistence); raw `f32` matrix is never stored or is dropped post-build.
- **Accuracy-First (`WithRerank`, Top-$R$):** Retains `RowMatrix<f32>` to rescore the `effective_r = r.max(k)` closest quantized candidates from a beam of width `effective_ef = ef_search.max(effective_r)`. Because `Recall@k` is set overlap, $R = k$ only reorders the already-selected top-$k$ IDs; recall recovery requires $R > k$ (e.g., $R \ge 20$ for SQ8, $R \in \{50, 100, 200, \text{FullBeam}\}$ for PQ).

---

## 4. Product Quantization (PQ) Architecture

- **Deterministic Training (`PqTrainer`):** Subsamples $N_{\text{train}} = \min(N, 65{,}536)$ rows via partial Fisher-Yates (`DeterministicRng::new(seed)`), initializes $K_{\text{eff}} = \min(256, N_{\text{train}})$ centroids per subspace via deterministic $k$-means++, and runs up to `25` `f64`-accumulated Lloyd iterations with deterministic empty-cluster splitting (relocating the farthest point from the highest-SSE cluster).
- **Safe Zero-Bounds-Check ADC Lookup:** For each query, `prepare_query` builds an L1-resident lookup table (`16 KiB` for $M_{\text{pq}}=16$, `32 KiB` for $M_{\text{pq}}=32$). Slicing `adc_table.as_chunks::<256>()` gives `&[[f32; 256]]`, allowing safe indexing by `usize::from(code[m])` (`0..=255`) with LLVM static bounds elimination under `#![forbid(unsafe_code)]`.
- **Optional SDC Build:** Precomputes `[M_pq][256][256]` inter-centroid squared distances (`4–8 MiB`) temporarily during `QuantizedDirect` construction and drops the table afterward.
