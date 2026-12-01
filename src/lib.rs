//! In-memory HNSW approximate nearest neighbor vector search in pure, safe Rust.
//!
//! Implemented in 100% safe Rust (`#![forbid(unsafe_code)]`) with zero external crate
//! dependencies (`std`-only).
//!
//! ## Core Modules
//! - Contiguous row-major vector and ID storage ([`matrix::RowMatrix`])
//! - SIMD-friendly 8-way unrolled vector distance kernels ([`distance::Metric`],
//!   [`distance::l2_squared`], [`distance::l2_squared_f64`], [`distance::euclidean`],
//!   [`distance::inner_product`])
//! - Deterministic `Xoshiro256**` PRNG ([`rng::DeterministicRng`])
//! - Texmex `.fvecs` / `.ivecs` streaming I/O, SIFT loader, and filtered metadata generation
//!   ([`dataset`])
//! - Exact brute-force KNN and filtered exact KNN with canonical `(distance, id)` tie-breaking
//!   ([`exact_knn::ExactKnn`], [`exact_knn::FilteredExactKnn`])
//! - Hierarchical Navigable Small World graph construction and search ([`hnsw::HnswIndex`],
//!   [`hnsw::HnswConfig`])
//! - Filtered HNSW search strategies (post-filter over-fetch, in-traversal bridge routing, and
//!   bitset pre-filter brute force) with dense bitsets and opaque predicates ([`filter`],
//!   [`hnsw::FilterStrategy`])
//! - Scalar Quantization (`SQ8`) and Product Quantization (`PQ`) over compact HNSW graphs
//!   ([`quantized::HnswSq8Index`], [`quantized::HnswPqIndex`])
//! - `Recall@k`, self-verification invariants, and latency summary statistics ([`recall`])

#![forbid(unsafe_code)]

pub mod dataset;
pub mod distance;
pub mod error;
pub mod exact_knn;
pub mod filter;
pub mod hnsw;
pub mod matrix;
pub mod quantized;
pub mod recall;
pub mod rng;

pub use distance::Metric;
pub use exact_knn::{ExactKnn, FilteredExactKnn, KnnSearchResult, TimedKnnSearchResult};
pub use filter::{
    BitsetOneIterator, DenseBitset, FilterPredicate, FilteredSearchFlags, FilteredSearchOutput,
    FilteredSearchParams, LambdaPredicate, DEFAULT_OPAQUE_EVAL_LIMIT,
};
pub use hnsw::{FilteredSearchCounters, HnswConfig, HnswIndex};
pub use matrix::RowMatrix;
pub use quantized::{HnswPqIndex, HnswSq8Index};
