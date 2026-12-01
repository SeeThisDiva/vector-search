# Results & Benchmark Artifacts Index

Committed benchmark JSON outputs, audit ledger, and README summary charts live under `results/` (raw SIFT corpora and local caches remain gitignored under `data/`). Detailed benchmark tables live in [`docs/BENCHMARKS.md`](../docs/BENCHMARKS.md); architecture specs live in [`docs/design-notes/`](../docs/design-notes/benchmark-methodology.md).

## Audit Ledger

- **[`CLAIMS.md`](./CLAIMS.md)** — Authoritative ledger mapping published metrics in `README.md` and `docs/BENCHMARKS.md` to their exact source JSON file, JSON key path, serialized value, generating Git commit, and host environment. Validated via `PYTHONPATH=bench/python python bench/python/scripts/check_claims.py`.

## Directory Layout

| Directory / File | Scope | Key Contents |
|---|---|---|
| [`sift1m/`](./sift1m/) | Exact baseline, `siftsmall` 10k, `SIFT1M` 1M, build instrumentation, shrink ablation & golden fixtures | [`siftsmall_10k.json`](./sift1m/siftsmall_10k.json), [`sift1m_1m_report.json`](./sift1m/sift1m_1m_report.json), [`multi_scale_profile.json`](./sift1m/multi_scale_profile.json), [`sift1m_1m_instrumented.json`](./sift1m/sift1m_1m_instrumented.json), [`ablation_no_keep_pruned_1m.json`](./sift1m/ablation_no_keep_pruned_1m.json), [`golden_10k.json`](./sift1m/golden_10k.json), [`golden_100k.json`](./sift1m/golden_100k.json) |
| [`sweep/`](./sweep/) | `M x efConstruction` hyperparameter sweep (`100k` refs + `1M` Pareto frontier) | [`summary.json`](./sweep/summary.json), `scale_100000_*.json`, `scale_1000000_*.json` |
| [`filtered/`](./filtered/) | Filtered search (`S1` post-filter, `S2` in-traversal, `S3` `DenseBitset` pre-filter), crossovers & sensitivity | [`microbench_cost.json`](./filtered/microbench_cost.json), `cell_n1000000_*.json` (`24` cells), `sensitivity_n{100000,1000000}.json`, `summary_n{100000,1000000}.json` |
| [`quantized/`](./quantized/) | `SQ8` (`Way A` vs `Way B`) & `PQ16`/`PQ32` quantization, streaming RSS & top-R reranking | [`microbench_kernels.json`](./quantized/microbench_kernels.json), `arm_n{100000,1000000}_*.json`, `summary_n{100000,1000000}.json` |
| [`compare/`](./compare/) | Head-to-head Rust `HnswIndex` vs `faiss-cpu` `IndexHNSWFlat` (`100k` & `1M`, `T in {1,6,16}`) | [`matched_recall_summary.json`](./compare/matched_recall_summary.json), `rust_*.json` (`12`), `faiss_*.json` (`10`) |
| Summary Charts | README Pareto hero & 1M post-filter collapse figures | [`hero_recall_vs_latency.png`](./hero_recall_vs_latency.png) ([SVG](./hero_recall_vs_latency.svg)), [`filter_collapse.png`](./filter_collapse.png) ([SVG](./filter_collapse.svg)) |
