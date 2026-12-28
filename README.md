# Vector Search: HNSW from Scratch in Safe Rust

[![CI](https://github.com/SeeThisDiva/vector-search/actions/workflows/ci.yml/badge.svg)](https://github.com/SeeThisDiva/vector-search/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A `#![forbid(unsafe_code)]`, zero-dependency (`std`-only) Rust HNSW approximate nearest neighbor library with filtered search and SQ8/PQ quantization, benchmarked and parity-tested against FAISS and INRIA Texmex SIFT ground truth.

![SIFT1M Recall@10 vs Single-Thread Latency Pareto Frontier and Matched C2 Build/RSS](results/hero_recall_vs_latency.png)

> **Baseline Disclosure:** The headline numbers below were measured single-threaded on Windows `x86_64` (`i7-12650H`, balanced power plan) against the stock PyPI `faiss-cpu 1.15.1` wheel, which ships with `SIMD=NONE` (SSE2 baseline, no AVX2). They remain the current reference until a Linux AVX2 + `hnswlib` run is completed via [`bench/scripts/run_linux_compare.sh`](bench/scripts/run_linux_compare.sh).

At 1M vectors (`SIFT1M`, 10,000 queries, official ground truth), FAISS `IndexHNSWFlat` at default `M=16, efConstruction=100` (`C2`) is roughly `1.5x` faster per query than Rust at matched recall and builds faster (`404.1 s` vs `625.7 s` single-threaded; `76.4 s` on 16 threads). Rust uses `525.5 MiB` less isolated peak RSS at 1M `C2` (`654.5 MiB` vs `1,180.0 MiB`, a near-constant `524–526 MiB` gap across `C1`/`C2`/`C3`) because it borrows the `488.3 MiB` base matrix instead of copying it, while graph-only memory is slightly larger (`148.9` vs `144.3 B/vec`). Real index compression comes from `SQ8-only` quantization (`272.5 B/vec` steady-state payload, `-58.8%` vs `f32`, `276.0 MiB` query RSS, `0.9720` Recall@10 at `ef=100` and `0.9876` at `ef=600`).

**Why `C2-nkp` is shown:** By default, Rust `HnswIndex` sets `keep_pruned_shrink = true`, backfilling pruned candidates when shrinking reverse edges. FAISS omits reverse-edge backfill in `shrink_neighbor_list`. `C2-nkp` sets `keep_pruned_shrink = Some(false)` to match FAISS's shrink rule cleanly — cutting 1M build time by `31.5%` (`428.8 s`) and overtaking FAISS `C2` at `0.995` recall (`1.04x` QPS).

| SIFT1M Config (1M, 1-Thread, Windows SSE2) | Mean / QPS @ `R@10 = 0.95` | Mean / QPS @ `R@10 = 0.995` (or `0.98` for `C1`) | 1-Thread Build | Peak RSS |
|---|---:|---:|---:|---:|
| Rust `C2` (`M=16, efC=100`, default) | `0.363 ms` / `2,756` | `0.995`: `1.380 ms` / `724` | `625.7 s` | `654.5 MiB` |
| Rust `C2-nkp` (`M=16, efC=100`, no backfill) | `0.293 ms` / `3,413` | `0.995`: `0.903 ms` / `1,108` | `428.8 s` | `654.3 MiB` |
| FAISS `C2` (`M=16, efC=100`, `SIMD=NONE`) | `0.230 ms` / `4,351` | `0.995`: `0.936 ms` / `1,068` | `404.1 s` *(16T: `76.4 s`)* | `1,180.0 MiB` |
| Rust `C1` vs FAISS `C1` (`M=8, efC=100`) | `0.409` vs `0.377 ms` (`2,446` vs `2,652`) | `0.98`: `0.737` vs `0.925 ms` (`1,357` vs `1,082`) | `313.3` vs `277.7 s` | `594.3` vs `1,118.3 MiB` |

*Log-linear matched-recall interpolation from [`results/compare/matched_recall_summary.json`](results/compare/matched_recall_summary.json), checked by [`results/CLAIMS.md`](results/CLAIMS.md). Regenerate chart: `PYTHONPATH=bench/python python bench/python/scripts/plot_hero.py` ([SVG](results/hero_recall_vs_latency.svg)). All detailed sweep, quantization, and multi-thread tables live in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).*

## Usage

```rust
use vector_search::distance::Metric;
use vector_search::hnsw::{HnswConfig, HnswIndex, VisitedTracker};
use vector_search::matrix::RowMatrix;

fn main() -> vector_search::error::Result<()> {
    let base = RowMatrix::new(
        3, 4,
        vec![0.0, 0.0, 0.0, 0.0,  1.0, 0.0, 0.0, 0.0,  5.0, 5.0, 5.0, 5.0],
    )?;
    let config = HnswConfig::new(16, 100);
    let index = HnswIndex::build(&base, Metric::L2Squared, config)?;

    let query = [0.9_f32, 0.0, 0.0, 0.0];
    let mut tracker = VisitedTracker::new(index.num_vectors());
    let hits = index.search_knn_with_tracker(&query, 2, 50, &mut tracker)?;
    assert_eq!(hits[0].1, 1);
    Ok(())
}
```

- **Filtered & Parallel Search:** `search_batch_parallel` for multi-thread batch queries and `search_knn_filtered_with_scratch` for `DenseBitset` / `LambdaPredicate` queries (`FilterStrategy::{PostFilterOverfetch, InTraversal, PreFilterBruteForce}`).
- **Quantized Search:** `vector_search::quantized::{HnswSq8Index, HnswPqIndex}` with `QuantizedBuildMode` (including streaming `.fvecs` builds) and optional exact `f32` top-R reranking.

### Scope & Non-Goals

- **Persistence:** `HnswIndex` (`f32`) is in-memory only with no disk serialization; `HnswSq8Index` and `HnswPqIndex` support binary `write_snapshot` / `read_snapshot` persistence.
- **Static Index Only:** No incremental inserts, updates, or deletes/tombstones after `build`.
- **Concurrency:** Deterministic single-threaded `build`; read-only search is `Sync` across shared `&HnswIndex` references via caller-owned `VisitedTracker` or `search_batch_parallel`.

## Why "search then filter" collapses

When only 1 in 1,000 vectors matches a predicate ($\sigma = 0.001$), post-filtering must over-fetch tens of thousands of HNSW candidates to yield 10 matches. Past a candidate cap (`4,096`), queries starve and `Recall@10` drops to `0.4220` (`98.7%` capped) on uniform predicates — and collapses to `0.2197` (`79.7%` capped) even at $\sigma = 0.01$ when predicates correlate with vector clusters (Mode B).

![1M SIFT1M Post-Filter Collapse](results/filter_collapse.png)

| 1M Workload (`ef=100`) | Post-Filter `cap=4096` R@10 / `p99` (`cap%`) | Post-Filter Uncapped R@10 / `p99` | In-Traversal `S2` R@10 / `p99` (`<k%`) | Bitset Scan `S3` R@10 / `p99` | Source |
|---|---|---|---|---|---|
| Uniform, $\sigma=0.001$ | `0.4220` / `54.718 ms` (`98.7%`) | *Skipped (`<0.05`)* | `0.7753` / `183.791 ms` (`34.0%`) | `1.0000` / `0.250 ms` (`0%`) | [`cell_n1000000_independent_s0.001000.json`](results/filtered/cell_n1000000_independent_s0.001000.json) |
| Correlated, $\sigma=0.01$ | `0.2197` / `27.558 ms` (`79.7%`) | *Skipped (`<0.05`)* | `0.2923` / `96.721 ms` (`71.3%`) | `1.0000` / `2.585 ms` (`0%`) | [`cell_n1000000_correlated_s0.010000.json`](results/filtered/cell_n1000000_correlated_s0.010000.json) |
| Correlated, $\sigma=0.075$ | `0.5539` / `47.658 ms` (`47.3%`) | `0.9880` / `2,619.118 ms` | `0.6643` / `127.462 ms` (`34.2%`) | `1.0000` / `13.106 ms` (`0%`) | [`cell_n1000000_correlated_s0.075000.json`](results/filtered/cell_n1000000_correlated_s0.075000.json) |
| Correlated, $\sigma=0.50$ | `0.9635` / `6.636 ms` (`0.0%`) | `0.9635` / `6.629 ms` | `0.9882` / `6.393 ms` (`0.0%`) | `1.0000` / `60.197 ms` (`0%`) | [`cell_n1000000_correlated_s0.500000.json`](results/filtered/cell_n1000000_correlated_s0.500000.json) |

Uncapping post-filter restores recall (`0.9880` at Mode B $\sigma = 0.075$) at the cost of `2,619.118 ms` `p99` (`3.17` QPS). Instead: use in-traversal bridge routing (`S2`) above the matched-recall crossover (`0.023799` uniform / `0.120868` correlated at 1M in [`summary_n1000000.json`](results/filtered/summary_n1000000.json)), switch to `DenseBitset` scan (`S3`) below it for `1.0000` recall and `0%` under-fill, and enable `with_opaque_eval_limit()` (`16,384` evals, bounding Mode B $\sigma = 0.01$ `p99` from `53.729 ms` to `4.797 ms` in [`sensitivity_n1000000.json`](results/filtered/sensitivity_n1000000.json)). Regenerate figure: `PYTHONPATH=bench/python python bench/python/scripts/plot_filter_collapse.py` ([SVG](results/filter_collapse.svg)).

## Limitations

- **Single dataset family:** Benchmarks cover INRIA Texmex `SIFT1M` (`128`-d `f32`, $L_2^2$) and `siftsmall`; other datasets and `InnerProduct` search recall are not benchmarked.
- **Windows laptop environment:** Recorded runs executed on one Windows `x86_64` laptop (`i7-12650H`) under the `balanced` power plan.
- **FAISS wheel has SIMD off:** Stock PyPI `faiss-cpu 1.15.1` on Windows ships in `SIMDLevel_NONE` (SSE2 only, `avx2_available == false`), compared against default-target `rustc`. Linux AVX2 + `-C target-cpu=native` + `hnswlib` runs are wired in [`bench/scripts/run_linux_compare.sh`](bench/scripts/run_linux_compare.sh) but not yet executed on Linux.
- **Single-threaded index construction:** `HnswIndex::build` is strictly single-threaded, whereas FAISS `add()` parallelizes with OpenMP (`8.96x` / `8.19x` faster wall-clock indexing at 100k / 1M).

## Documentation & Reproduce

- Full benchmark tables & findings: [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)
- Algorithm & design notes: [`docs/HNSW_ALGORITHM.md`](docs/HNSW_ALGORITHM.md), [`docs/design-notes/`](docs/design-notes/benchmark-methodology.md)
- Verified JSON ledger: [`results/CLAIMS.md`](results/CLAIMS.md) & [`results/README.md`](results/README.md)

```bash
# Rust checks & tests
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings && cargo clippy --workspace --all-targets --features instrument -- -D warnings
cargo test --workspace --release

# Python checks & cross-language parity (pass --synthetic on CLIs to run offline without SIFT files)
pip install -r bench/python/requirements.txt
ruff check bench/python
MYPYPATH=bench/python mypy --config-file bench/python/mypy.ini bench/python/vs_ref bench/python/scripts bench/python/tests bench/python/run_exact_baseline.py
PYTHONPATH=bench/python python -m pytest bench/python/tests/ -rs --cov=vs_ref
PYTHONPATH=bench/python python bench/python/scripts/check_claims.py

# Linux AVX2 + hnswlib + target-cpu=native comparison (copy SIFT1M into ~/, never /mnt/c/)
./bench/scripts/run_linux_compare.sh --scale 1000000 --data-dir ~/sift1m --output-dir results/compare_linux
```
