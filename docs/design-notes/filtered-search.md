# Filtered Approximate Nearest Neighbor Search — Architecture & Design

> **Engineering Invariants:** 100% Safe Rust (`#![forbid(unsafe_code)]`), standard library only (`std`) in the core library crate (`vector-search`), zero dynamic allocations in query hot paths (`FilteredSearchScratch`), canonical `(distance, id)` tie-breaking, and clean-commit JSON provenance. For measured empirical results, see [`docs/BENCHMARKS.md`](../BENCHMARKS.md).

---

## 1. Executive Summary & Scope

### 1.1 The Filtered Search Dilemma

Production vector search queries routinely pair vector similarity with structured metadata predicates $\mathcal{P}: \mathcal{V} \to \{0, 1\}$. When a boolean predicate has selectivity $\sigma \in (0, 1]$ (fraction of base vectors satisfying $\mathcal{P}$), standard HNSW graph search encounters a structural trade-off:

1. **Post-Filtering Collapse ($\sigma \ll 1$):** Running unfiltered HNSW search with an inflated pool $k' = \lceil k / \sigma \rceil$ forces $efSearch$ into tens of thousands at low selectivities (e.g., $\sigma = 0.1\%$), collapsing throughput and truncating results below $k$ whenever $k'$ is capped or matches are spatially isolated.
2. **Topological Disconnection (Naive In-Traversal Filtering):** Restricting traversal strictly to matching nodes fragments the induced subgraph $G[\mathcal{P}]$ into disjoint components, destroying greedy routing and recall.
3. **Brute-Force Reversal:** As selectivity $\sigma$ drops toward zero, the valid candidate count $N_\sigma = \sigma \cdot N$ shrinks. A linear scan over contiguous `DenseBitset` IDs has sequential memory access, so below an empirical crossover $\sigma^*$ pre-filtered brute force overtakes graph traversal at matched recall.

### 1.2 Core Design Scope

- **Deterministic Metadata Generation:** Independent Bernoulli (Mode A) and cluster-correlated GMM/Voronoi (Mode B) synthetic predicates calibrated to exact popcount $\lfloor \sigma \cdot N \rfloor$ across $\sigma \in \{50\%, 10\%, 1\%, 0.1\%\}$ (and a 12-point benchmark ladder down to $0.05\%$).
- **Three Competing Strategies (`src/hnsw/filtered.rs`, `src/exact_knn.rs`):**
  - *Strategy 1*: Post-filtering with iterative geometric over-fetch (`PostFilterOverfetch`, benchmarked in both capped $K'_{\max} = 4096$ and uncapped $K'_{\max} = N$ modes).
  - *Strategy 2*: In-traversal predicate filtering (`InTraversal`) on the **unmodified** HNSW graph — non-matching vertices remain navigable bridge nodes while only matching vertices enter the result heap. (Graph-restructuring variants such as ACORN are out of scope.)
  - *Strategy 3*: Pre-filter brute-force scan (`PreFilterBruteForce`) iterating set bits of a cache-aligned `DenseBitset`.
- **Non-Goals & Invariants:** Dynamic per-attribute graph rebuilding, disk-backed attribute databases, multi-vector composite documents, and adaptive auto-switching routers remain outside core library scope. Bitset predicates can opt into `allow_bruteforce_fallback` in production callers, while benchmark arms disable fallback so truncation/budget failures remain directly observable via `FilteredSearchFlags`.

---

## 2. Metadata Architecture & Deterministic Generation

### 2.1 Dense Bitset (`src/filter.rs`)

For boolean attributes and posting lists, `DenseBitset` packs 1 bit per vector ID into contiguous `Vec<u64>`:
- Memory at $N = 1,000,000$: $\lceil 10^6 / 64 \rceil \times 8 = 125,000\text{ B} \approx 122.07\text{ KiB}$ (512 consecutive vector IDs per 64-byte cache line).
- Membership test: `(words[id >> 6] & (1_u64 << (id & 63))) != 0`.
- Cardinality & sparse iteration: `u64::count_ones` popcount and `u64::trailing_zeros` word-skipping iterator (`BitsetOneIterator`).

### 2.2 Spatial Regimes: Independent vs. Cluster-Correlated

1. **Mode A (Independent Uniform):** Uses `DeterministicRng` (`SplitMix64 + Xoshiro256**` in [`src/rng.rs`](../../src/rng.rs)) to Fisher-Yates shuffle indices $[0, N-1]$ and activate the first $K_\sigma = \lfloor \sigma \cdot N \rfloor$ bits with zero statistical popcount variance.
2. **Mode B (Cluster-Correlated):** Models semantic locality using deterministic $k$-means++ (`S_clust = 0xCBF29CE484222325`) over $C = \max(64, \lfloor 2 / \sigma \rfloor)$ centroids:
   - Assign each vector $z_i = \arg\min_c \|\mathbf{v}_i - \mathbf{c}_c\|_2^2$.
   - Activate whole clusters (largest first) while total $\le K_\sigma$, then activate the exact shortfall $s = K_\sigma - \text{total}$ from the nearest non-active cluster sorted by `(dist_to_centroid, id)`.
   - Produces exact deterministic popcount $K_\sigma$ clustered in semantic islands.

---

## 3. Filtered Search Strategies

```
Query + Predicate P
         │
         ├─── Strategy 1: Post-Filtering (Over-Fetch)
         │    Unfiltered HNSW -> Top-k' -> Filter !P(id) -> Top-k (widen up to K'_max)
         │
         ├─── Strategy 2: In-Traversal Filtering (Bridge-Node Routing)
         │    Layer >= 1 greedy route -> Layer 0 hops ALL nodes -> Only P(id) enters W_match
         │
         └─── Strategy 3: Pre-Filter Brute-Force Fallback (Bitset Scan)
              DenseBitset iter_ones -> L2^2 kernel over surviving IDs -> Exact Top-k
```

### 3.1 Strategy 1: Post-Filtering with Over-Fetch (`PostFilterOverfetch`)

For independent predicates with selectivity $\sigma$ and failure tolerance $\delta = 0.001$ ($z_{1-\delta} \approx 3.09$), initial candidate request size uses the negative-binomial tail factor:
$$\gamma(\sigma, \delta) = 1 + z_{1-\delta} \sqrt{\frac{1 - \sigma}{k}}, \qquad k'_0 = \min\!\left(K'_{\max},\ \left\lceil \frac{k}{\sigma} \cdot \gamma \right\rceil\right)$$
If the pass yields fewer than $k$ matching elements, an iterative widening loop sets $k'_{i+1} = \min(K'_{\max}, \lfloor 2.5 \cdot k'_i \rfloor)$ until either $k$ matches are found or $k'_i = K'_{\max}$ (setting `FilteredSearchFlags::post_filter_cap_reached = true`). Default cap $K'_{\max} = 4096$; setting $K'_{\max} = N$ gives the uncapped ablation.

### 3.2 Strategy 2: In-Traversal Bridge-Node Routing (`InTraversal`)

Uses the unmodified `HnswIndex` graph with two separate heaps at Layer 0:
- `frontier` ($C_{\text{all}}$): min-heap over **all** visited nodes (matching + non-matching bridge nodes) to avoid disconnected components.
- `matched_results` ($W_{\text{match}}$): max-heap of **matching** nodes bounded by `ef_search`.
- **Bridge-Hop Budget ($H_{\max}$):** Tracks consecutive node pops since the last admitted match (`default = 3 * ef_search`). If consecutive misses exceed $H_{\max}$ while $|W_{\text{match}}| < k$, search stops and sets `hop_budget_exhausted = true`. Upper layers ($l \ge 1$) route greedily ignoring $\mathcal{P}$.
- **Opaque Evaluation Guard (`eval_limit`):** Opaque `LambdaPredicate` closures without an underlying bitset can specify `eval_limit` (default benchmark setting `16_384`), halting cleanly with `eval_limit_reached = true` to bound tail cost.

### 3.3 Strategy 3: Pre-Filter Brute-Force Scan (`PreFilterBruteForce`)

Bitset-backed predicates enumerate surviving IDs via `DenseBitset::iter_ones()` and evaluate the safe 8-way unrolled distance kernel in [`src/distance.rs`](../../src/distance.rs) into a fixed-size `BinaryHeap` of capacity $k$ with canonical `(distance, id)` ordering (`100%` exact recall, `0%` truncation by construction). Opaque closures without a bitset cannot use Strategy 3 without $N$ predicate calls and return an explicit error unless bitset-backed.

---

## 4. Analytical Cost Models & Crossover Methodology

The crossover selectivity $\sigma^*$ where pre-filter brute force equals in-traversal graph traversal at matched recall is modeled as:
$$C_{\text{brute}}(\sigma, N, d) = \frac{N}{64} t_{\text{word}} + \sigma N (t_{\text{dist}}(d) + t_{\text{heap}}(k))$$
$$C_{\text{graph}}(\sigma, ef) \approx ef \cdot M \cdot \sigma^{-\beta} \cdot t_{\text{graph\_cand}} + C_{\text{pred}} + C_{\text{zoom}}$$
Equating the dominant terms yields $(\sigma^*)^{1+\beta} \propto \frac{ef \cdot M}{N} \cdot \frac{t_{\text{graph\_cand}}}{t_{\text{cand}}}$, predicting that $\sigma^*$ shifts leftward ($\sigma^* \downarrow$) as dataset scale $N$ grows and shifts rightward ($\sigma^* \uparrow$) under spatially correlated predicates where effective dilation $\beta$ and required $ef$ rise. Empirical crossovers in [`docs/BENCHMARKS.md`](../BENCHMARKS.md) are extracted strictly via sign-change bracketing and log-log linear interpolation between adjacent measured selectivity points at matched recall targets ($R^* \in \{0.95, 0.99\}$).

---

## 5. Ground Truth & API Contracts

- **Authoritative Filtered Ground Truth (`FilteredExactKnn`):** Uses `f32::total_cmp` canonical `(distance, id)` tie-breaking (`src/exact_knn.rs`), parity-tested against pure NumPy in [`bench/python/tests/test_filtered_parity.py`](../../bench/python/tests/test_filtered_parity.py).
- **Zero-Allocation Query API:** `FilteredSearchScratch::new(num_nodes, max_ef, overfetch_cap)` preallocates `tracker`, `frontier`, `matched_results`, `raw_candidates`, and `overfetch_buffer`. Dispatch via `HnswIndex::search_knn_filtered(&query, k, &predicate, strategy, &params, &mut scratch)` leaves all unfiltered graph topologies and fingerprints bit-identical.
