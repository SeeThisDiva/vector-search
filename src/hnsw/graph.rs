//! Unified, lifetime-free flat-arena HNSW graph topology, build/search algorithms,
//! and binary snapshot persistence.
//!
//! Shared by both `f32` [`super::HnswIndex`] and quantized (`SQ8`/`PQ`) indexes via
//! static dispatch over [`DistanceSource`].

use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashSet};
use std::io::{Read, Write};
use std::time::Instant;

use crate::distance::{compute_metric_sort_key, format_metric_output_distance, Metric};
use crate::error::{Result, VectorSearchError};
use crate::exact_knn::KnnSearchResult;
use crate::matrix::RowMatrix;
use crate::recall::compute_latency_stats;
use crate::rng::DeterministicRng;

const GRAPH_SNAPSHOT_MAGIC: &[u8; 8] = b"CHNSWG01";
const INITIAL_READ_CAP: usize = 65_536;

/// FNV-1a 64 offset basis constant.
pub const FNV_OFFSET_BASIS_64: u64 = 0xcbf29ce484222325;
/// FNV-1a 64 prime constant.
pub const FNV_PRIME_64: u64 = 0x100000001b3;

/// Updates an FNV-1a 64-bit hash with a `u64` value in little-endian byte order.
#[inline]
pub fn fnv1a_64_update_u64(hash: &mut u64, val: u64) {
    for b in val.to_le_bytes() {
        *hash = (*hash ^ (b as u64)).wrapping_mul(FNV_PRIME_64);
    }
}

/// Hyperparameters governing HNSW graph construction and query routing.
///
/// `m_max`, `m_max0` and `m_l` are optional overrides. When left as `None` they are derived
/// from `m` (see [`HnswConfig::effective_m_max`] and friends), so changing `m` alone keeps the
/// whole configuration consistent. An explicit `Some(..)` is always respected as given.
#[derive(Debug, Clone)]
pub struct HnswConfig {
    /// Target number of bidirectional edges to establish per node during insertion (default: 16).
    pub m: usize,
    /// Override for the maximum outgoing edges per node at upper layers l > 0 (default: `m`).
    pub m_max: Option<usize>,
    /// Override for the maximum outgoing edges per node at ground layer l = 0 (default: `2 * m`).
    pub m_max0: Option<usize>,
    /// Size of dynamic candidate beam during index construction (default: 100).
    pub ef_construction: usize,
    /// Override for the layer scale factor (default: `1.0 / ln(m)`).
    pub m_l: Option<f64>,
    /// Whether to extend candidate set with 1-hop neighbors during heuristic selection (default: false).
    pub extend_candidates: bool,
    /// Whether to retain diverse pruned candidates to guarantee degree M (default: true).
    pub keep_pruned: bool,
    /// Optional override for `keep_pruned` during reverse-edge degree shrink only (default: `None`, uses `keep_pruned`).
    pub keep_pruned_shrink: Option<bool>,
    /// Fixed PRNG seed for deterministic layer assignment and tie-breaking (default: 42).
    pub seed: u64,
}

impl Default for HnswConfig {
    fn default() -> Self {
        Self {
            m: 16,
            m_max: None,
            m_max0: None,
            ef_construction: 100,
            m_l: None,
            extend_candidates: false,
            keep_pruned: true,
            keep_pruned_shrink: None,
            seed: 42,
        }
    }
}

impl HnswConfig {
    /// Constructs a configuration with target degree `m` and beam width `ef_construction`.
    ///
    /// Does not silently clamp invalid values; call [`HnswConfig::validate`] (invoked
    /// automatically by [`super::HnswIndex::build`]) to check configuration invariants.
    #[must_use]
    pub fn new(m: usize, ef_construction: usize) -> Self {
        Self {
            m,
            ef_construction,
            ..Self::default()
        }
    }

    /// Maximum outgoing edges per node at layers l > 0.
    #[must_use]
    pub fn effective_m_max(&self) -> usize {
        self.m_max.unwrap_or(self.m)
    }

    /// Maximum outgoing edges per node at layer 0.
    #[must_use]
    pub fn effective_m_max0(&self) -> usize {
        self.m_max0.unwrap_or_else(|| self.m.saturating_mul(2))
    }

    /// Layer scale factor used for level sampling.
    #[must_use]
    pub fn effective_m_l(&self) -> f64 {
        self.m_l.unwrap_or_else(|| 1.0 / (self.m as f64).ln())
    }

    /// Effective `keep_pruned` flag used during reverse-edge degree shrink.
    #[inline]
    #[must_use]
    pub fn effective_keep_pruned_shrink(&self) -> bool {
        self.keep_pruned_shrink.unwrap_or(self.keep_pruned)
    }

    /// Validates configuration invariants before building the index.
    pub fn validate(&self) -> Result<()> {
        if self.m < 2 {
            return Err(VectorSearchError::InvalidArgument(
                "m must be at least 2".to_string(),
            ));
        }
        let m_max = self.effective_m_max();
        if m_max < self.m {
            return Err(VectorSearchError::InvalidArgument(
                "m_max must be >= m".to_string(),
            ));
        }
        if m_max >= u32::MAX as usize {
            return Err(VectorSearchError::InvalidArgument(format!(
                "m_max ({m_max}) must be < u32::MAX ({})",
                u32::MAX
            )));
        }
        let m_max0 = self.effective_m_max0();
        if m_max0 < self.m {
            return Err(VectorSearchError::InvalidArgument(
                "m_max0 must be >= m".to_string(),
            ));
        }
        if m_max0 >= u32::MAX as usize {
            return Err(VectorSearchError::InvalidArgument(format!(
                "m_max0 ({m_max0}) must be < u32::MAX ({})",
                u32::MAX
            )));
        }
        if self.ef_construction < self.m {
            return Err(VectorSearchError::InvalidArgument(
                "ef_construction must be >= m".to_string(),
            ));
        }
        let m_l = self.effective_m_l();
        if !m_l.is_finite() || m_l <= 0.0 {
            return Err(VectorSearchError::InvalidArgument(
                "m_l must be positive and finite".to_string(),
            ));
        }
        Ok(())
    }
}

/// Search candidate pairing a distance score with a 0-indexed node ID.
///
/// Implements canonical `(distance, id)` total ordering matching [`crate::exact_knn::ExactKnn`]:
/// smaller distances sort as `Less`; on identical distances, smaller IDs sort as `Less`.
#[derive(Debug, Clone, Copy)]
pub struct Candidate {
    pub distance: f32,
    pub id: usize,
}

impl PartialEq for Candidate {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.distance.total_cmp(&other.distance) == Ordering::Equal && self.id == other.id
    }
}

impl Eq for Candidate {}

impl PartialOrd for Candidate {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Candidate {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.distance
            .total_cmp(&other.distance)
            .then_with(|| self.id.cmp(&other.id))
    }
}

/// Single search neighbor result pairing a 0-indexed vector ID with its output distance/score.
///
/// Implements canonical `(distance, id)` total ordering matching [`Candidate`].
#[derive(Debug, Clone, Copy)]
pub struct Neighbor {
    pub id: usize,
    pub distance: f32,
}

impl Neighbor {
    /// Creates a [`Neighbor`] from a 0-indexed vector ID and output distance/score.
    #[inline]
    #[must_use]
    pub const fn new(id: usize, distance: f32) -> Self {
        Self { id, distance }
    }

    /// Converts to `(distance, id)` tuple matching [`super::HnswIndex::search_knn`].
    #[inline]
    #[must_use]
    pub const fn as_tuple(self) -> (f32, usize) {
        (self.distance, self.id)
    }
}

impl PartialEq for Neighbor {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.distance.total_cmp(&other.distance) == Ordering::Equal && self.id == other.id
    }
}

impl Eq for Neighbor {}

impl PartialOrd for Neighbor {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Neighbor {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.distance
            .total_cmp(&other.distance)
            .then_with(|| self.id.cmp(&other.id))
    }
}

/// Converts per-query `Vec<Vec<Neighbor>>` outputs into a [`KnnSearchResult`] matrix bundle
/// compatible with [`crate::recall::compute_recall_at_k`].
pub fn results_to_knn_search_result(results: &[Vec<Neighbor>]) -> Result<KnnSearchResult> {
    let num_queries = results.len();
    if num_queries == 0 {
        return Ok(KnnSearchResult {
            indices: RowMatrix::empty(),
            distances: RowMatrix::empty(),
        });
    }
    let width = results.iter().map(Vec::len).max().unwrap_or(0);
    if width == 0 {
        return Ok(KnnSearchResult {
            indices: RowMatrix::empty(),
            distances: RowMatrix::empty(),
        });
    }
    let mut indices = Vec::with_capacity(num_queries * width);
    let mut distances = Vec::with_capacity(num_queries * width);
    for row in results {
        for n in row {
            let id_i32 = i32::try_from(n.id).map_err(|_| {
                VectorSearchError::InvalidArgument(format!("neighbor id {} exceeds i32::MAX", n.id))
            })?;
            indices.push(id_i32);
            distances.push(n.distance);
        }
        for _ in row.len()..width {
            indices.push(-1);
            distances.push(f32::INFINITY);
        }
    }
    Ok(KnnSearchResult {
        indices: RowMatrix::new(num_queries, width, indices)?,
        distances: RowMatrix::new(num_queries, width, distances)?,
    })
}

/// Safe generation-based tag array providing O(1) visited checks and O(1) resets.
///
/// Eliminates per-query allocations and avoids O(N) memset zeroing passes.
#[derive(Debug, Clone)]
pub struct VisitedTracker {
    tags: Vec<u32>,
    curr_tag: u32,
    #[cfg(feature = "instrument")]
    pub distance_evals: u64,
}

impl VisitedTracker {
    /// Creates a tracker sized for up to `capacity` nodes.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        Self {
            tags: vec![0; capacity],
            curr_tag: 1,
            #[cfg(feature = "instrument")]
            distance_evals: 0,
        }
    }

    /// Prepares the tracker for a new search session in O(1) time.
    #[inline]
    pub fn prepare(&mut self, node_count: usize) {
        if self.tags.len() < node_count {
            self.tags.resize(node_count, 0);
        }
        self.curr_tag = self.curr_tag.wrapping_add(1);
        if self.curr_tag == 0 {
            self.tags.fill(0);
            self.curr_tag = 1;
        }
    }

    /// Returns true if node `id` has already been visited in the current session.
    #[inline]
    #[must_use]
    pub fn is_visited(&self, id: usize) -> bool {
        id < self.tags.len() && self.tags[id] == self.curr_tag
    }

    /// Marks node `id` as visited in the current session in O(1) time.
    #[inline]
    pub fn mark_visited(&mut self, id: usize) {
        if id >= self.tags.len() {
            self.tags.resize(id + 1, 0);
        }
        self.tags[id] = self.curr_tag;
    }

    /// Heap memory footprint allocated by visited tracking tags in bytes.
    #[inline]
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.tags.capacity() * std::mem::size_of::<u32>()
    }
}

impl Default for VisitedTracker {
    fn default() -> Self {
        Self::new(0)
    }
}

/// Reusable scratch buffers for neighbor diversity selection and pruning.
///
/// Pre-allocated during index initialization to completely eliminate dynamic heap allocations
/// in the triangular diversity heuristic during vector insertion.
#[derive(Debug, Clone, Default)]
pub struct HeuristicScratch {
    /// Candidate buffer holding input candidates and optional 1-hop expansions.
    pub w_set: Vec<Candidate>,
    /// Min-heap sorting candidates in ascending canonical order `(distance, id)`.
    pub w_d: BinaryHeap<Reverse<Candidate>>,
    /// Selected diverse neighbor IDs for the target node.
    pub r: Vec<usize>,
    /// Rejected candidate buffer for step 5 keep-pruned backfilling.
    pub w_pruned: Vec<Candidate>,
    /// Scratch buffer for gathering candidates during degree pruning.
    pub e_cands: Vec<Candidate>,
    /// Scratch buffer storing outer neighbor IDs to prevent nested slice aliasing during degree pruning.
    pub outer_neighbors: Vec<usize>,
    /// Visited/seen set for candidate deduplication.
    pub seen: HashSet<usize>,
    #[cfg(feature = "instrument")]
    pub distance_evals: u64,
}

impl HeuristicScratch {
    /// Creates a new `HeuristicScratch` with preallocated capacities.
    #[must_use]
    pub fn new() -> Self {
        Self {
            w_set: Vec::with_capacity(256),
            w_d: BinaryHeap::with_capacity(256),
            r: Vec::with_capacity(64),
            w_pruned: Vec::with_capacity(256),
            e_cands: Vec::with_capacity(64),
            outer_neighbors: Vec::with_capacity(64),
            seen: HashSet::with_capacity(256),
            #[cfg(feature = "instrument")]
            distance_evals: 0,
        }
    }

    /// Estimated memory footprint allocated by scratch buffers in bytes.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.w_set.capacity() * std::mem::size_of::<Candidate>()
            + self.w_d.capacity() * std::mem::size_of::<Reverse<Candidate>>()
            + self.r.capacity() * std::mem::size_of::<usize>()
            + self.w_pruned.capacity() * std::mem::size_of::<Candidate>()
            + self.e_cands.capacity() * std::mem::size_of::<Candidate>()
            + self.outer_neighbors.capacity() * std::mem::size_of::<usize>()
            + self.seen.capacity() * (std::mem::size_of::<usize>() + 1)
    }
}

/// Detailed memory footprint breakdown for HNSW graph components.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct HnswGraphComponents {
    pub node_structs_bytes: usize,
    pub layer0_edges_bytes: usize,
    pub upper_layers_edges_bytes: usize,
    pub outer_neighbors_headers_bytes: usize,
    pub visited_tracker_tags_bytes: usize,
    pub heuristic_scratch_bytes: usize,
}

impl HnswGraphComponents {
    /// Total bytes allocated by all graph components (including visited tags and scratch).
    #[must_use]
    pub const fn total_graph_bytes(&self) -> usize {
        self.node_structs_bytes
            + self.layer0_edges_bytes
            + self.upper_layers_edges_bytes
            + self.outer_neighbors_headers_bytes
            + self.visited_tracker_tags_bytes
            + self.heuristic_scratch_bytes
    }

    /// Bytes allocated strictly by graph topology (node structs, `Vec` headers, and edge lists),
    /// excluding query-time visited tags and construction-time heuristic scratch buffers.
    #[must_use]
    pub const fn graph_only_bytes(&self) -> usize {
        self.node_structs_bytes
            + self.layer0_edges_bytes
            + self.upper_layers_edges_bytes
            + self.outer_neighbors_headers_bytes
    }
}

/// Compact per-node metadata pointing into the flat Layer 0 and Upper-Layer arenas.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HnswNodeMeta {
    pub max_layer: u8,
    pub upper_offset: u32,
}

/// Comprehensive profiling counters and phase-level time split for HNSW index construction.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct HnswBuildStats {
    pub distance_evals_total: u64,
    pub distance_evals_search: u64,
    pub distance_evals_heuristic: u64,
    pub distance_evals_shrink: u64,
    pub inserts_count: usize,
    pub dist_evals_per_insert_mean: f64,
    pub dist_evals_per_insert_min: u64,
    pub dist_evals_per_insert_max: u64,
    pub search_layer_calls: u64,
    pub heuristic_calls: u64,
    pub heuristic_insert_calls: u64,
    pub heuristic_shrink_calls: u64,
    pub shrink_calls: u64,
    pub time_search_layer_s: f64,
    pub time_heuristic_s: f64,
    pub time_shrink_s: f64,
    pub time_other_overhead_s: f64,
    pub total_build_time_s: f64,
    pub pct_search_layer: f64,
    pub pct_heuristic: f64,
    pub pct_shrink: f64,
    pub pct_other_overhead: f64,
}

/// Batch latency, throughput, and effective-parameter metrics for quantized search.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SearchMetrics {
    pub num_queries: usize,
    pub total_s: f64,
    pub qps: f64,
    pub min_ms: f64,
    pub mean_ms: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub max_ms: f64,
    pub requested_ef_search: usize,
    pub effective_ef_search: usize,
    pub rerank_top_r: Option<usize>,
}

/// Timed batch search output containing per-query neighbor lists, latencies, and aggregate metrics.
#[derive(Debug, Clone)]
pub struct TimedQuantizedSearch {
    pub results: Vec<Vec<Neighbor>>,
    pub per_query_latency_ms: Vec<f64>,
    pub metrics: SearchMetrics,
}

/// Static-dispatch distance source for HNSW graph construction and search.
pub trait DistanceSource {
    /// Reusable per-query precomputed state (e.g., shifted query or PQ ADC lookup table).
    type QueryState: Default;

    /// Number of base vectors indexed.
    fn len(&self) -> usize;

    /// Returns `true` if the distance source contains zero vectors.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Vector dimensionality (`D`).
    fn dim(&self) -> usize;

    /// Configured distance metric.
    fn metric(&self) -> Metric;

    /// Prepares per-query state once before graph traversal (writes into preallocated `state`).
    fn prepare_query(&self, query: &[f32], state: &mut Self::QueryState);

    /// Computes distance sort key between prepared query `state` and base node `node_id`.
    fn query_distance(&self, state: &Self::QueryState, node_id: usize) -> f32;

    /// Computes node-to-node distance sort key (used during graph construction).
    fn node_distance(&self, id_a: usize, id_b: usize) -> f32;

    /// Formats internal minimization sort key to public metric output (e.g., `sqrt` for Euclidean).
    fn format_output_distance(&self, sort_key: f32) -> f32;

    /// Total heap payload bytes of vector storage and calibration/codebook tables.
    fn vector_memory_bytes(&self) -> usize;
}

/// Borrowed `f32` row matrix adapter implementing [`DistanceSource`] for graph construction.
pub(crate) struct F32VectorSource<'a> {
    pub matrix: &'a RowMatrix<f32>,
    pub metric: Metric,
}

impl DistanceSource for F32VectorSource<'_> {
    type QueryState = ();

    #[inline]
    fn len(&self) -> usize {
        self.matrix.rows()
    }

    #[inline]
    fn dim(&self) -> usize {
        self.matrix.cols()
    }

    #[inline]
    fn metric(&self) -> Metric {
        self.metric
    }

    #[inline]
    fn prepare_query(&self, _query: &[f32], _state: &mut Self::QueryState) {}

    #[inline]
    fn query_distance(&self, _state: &Self::QueryState, _node_id: usize) -> f32 {
        0.0
    }

    #[inline]
    fn node_distance(&self, id_a: usize, id_b: usize) -> f32 {
        if id_a == id_b {
            return 0.0;
        }
        compute_metric_sort_key(self.metric, self.matrix.row(id_a), self.matrix.row(id_b))
    }

    #[inline]
    fn format_output_distance(&self, sort_key: f32) -> f32 {
        format_metric_output_distance(self.metric, sort_key)
    }

    #[inline]
    fn vector_memory_bytes(&self) -> usize {
        self.matrix.memory_bytes()
    }
}

/// Reusable per-thread scratch space for zero-allocation quantized HNSW search.
#[derive(Debug, Clone, Default)]
pub struct QuantizedSearchScratch<Q> {
    pub tracker: VisitedTracker,
    pub frontier: BinaryHeap<Reverse<Candidate>>,
    pub results: BinaryHeap<Candidate>,
    pub raw_candidates: Vec<Candidate>,
    pub rerank_candidates: Vec<(f32, usize)>,
    pub query_state: Q,
}

impl<Q: Default> QuantizedSearchScratch<Q> {
    /// Creates a pre-sized scratch buffer bundle sized to `O(max_ef + m_max0 * 4)` (capped at
    /// `num_nodes.max(1)`) so hot-path queries avoid `O(N)` per-thread heap preallocation.
    ///
    /// `results`, `raw_candidates`, and `rerank_candidates` are sized to `max_ef + 1`.
    #[must_use]
    pub fn new(num_nodes: usize, max_ef: usize, m_max0: usize) -> Self {
        let frontier_cap = max_ef
            .saturating_add(m_max0.saturating_mul(4))
            .min(num_nodes.max(1));
        Self::with_capacities(num_nodes, frontier_cap, max_ef)
    }

    /// Creates scratch buffers with explicit capacities for `tracker`, `frontier`, and `max_ef` pools.
    #[must_use]
    pub fn with_capacities(num_nodes: usize, frontier_cap: usize, max_ef: usize) -> Self {
        let ef_cap = max_ef.saturating_add(1);
        Self {
            tracker: VisitedTracker::new(num_nodes),
            frontier: BinaryHeap::with_capacity(frontier_cap),
            results: BinaryHeap::with_capacity(ef_cap),
            raw_candidates: Vec::with_capacity(ef_cap),
            rerank_candidates: Vec::with_capacity(ef_cap),
            query_state: Q::default(),
        }
    }
}

/// Reusable build-time workspace holding RNG and scratch buffers for sequential node insertion.
pub(crate) struct GraphBuildScratch {
    pub rng: DeterministicRng,
    pub tracker: VisitedTracker,
    pub heuristic: HeuristicScratch,
    pub frontier: BinaryHeap<Reverse<Candidate>>,
    pub results: BinaryHeap<Candidate>,
    pub candidates: Vec<Candidate>,
}

impl GraphBuildScratch {
    pub(crate) fn new(config: &HnswConfig, capacity_hint: usize) -> Self {
        let heap_cap = config
            .ef_construction
            .saturating_add(config.effective_m_max0());
        Self {
            rng: DeterministicRng::new(config.seed),
            tracker: VisitedTracker::new(capacity_hint),
            heuristic: HeuristicScratch::new(),
            frontier: BinaryHeap::with_capacity(heap_cap),
            results: BinaryHeap::with_capacity(heap_cap),
            candidates: Vec::with_capacity(config.ef_construction.saturating_add(1)),
        }
    }
}

/// Drains a max-heap of [`Candidate`] into `out` in ascending canonical order.
#[inline]
pub(crate) fn drain_heap_asc(heap: &mut BinaryHeap<Candidate>, out: &mut Vec<Candidate>) {
    out.clear();
    while let Some(cand) = heap.pop() {
        out.push(cand);
    }
    out.reverse();
}

/// Lifetime-free HNSW graph storing compact flat `u32` layer arenas.
#[derive(Debug, Clone)]
pub struct HnswGraph {
    metric: Metric,
    config: HnswConfig,
    node_meta: Vec<HnswNodeMeta>,
    layer0: Vec<u32>,
    upper_arena: Vec<u32>,
    l0_stride: usize,
    upper_stride: usize,
    enter_point: Option<usize>,
    top_layer: usize,
}

impl HnswGraph {
    /// Creates an empty graph pre-sized for `capacity_hint` nodes.
    #[must_use]
    pub fn new_empty(metric: Metric, config: HnswConfig, capacity_hint: usize) -> Self {
        let l0_stride = config.effective_m_max0().saturating_add(1);
        let upper_stride = config.effective_m_max().saturating_add(1);
        Self {
            metric,
            config,
            node_meta: Vec::with_capacity(capacity_hint),
            layer0: Vec::with_capacity(capacity_hint.saturating_mul(l0_stride)),
            upper_arena: Vec::new(),
            l0_stride,
            upper_stride,
            enter_point: None,
            top_layer: 0,
        }
    }

    /// Returns a cloned copy of `index`'s topology (prefer [`super::HnswIndex::into_graph`] to move without cloning).
    #[must_use]
    pub fn from_hnsw_index(index: &super::HnswIndex<'_>) -> Self {
        index.graph().clone()
    }

    /// Builds an HNSW graph directly from any [`DistanceSource`], executing Malkov & Yashunin
    /// Algorithms 1, 2, and 4 with canonical `(distance, id)` tie-breaking.
    pub fn build_with_source<S: DistanceSource>(source: &S, config: HnswConfig) -> Result<Self> {
        config.validate()?;
        let n = source.len();
        if n > i32::MAX as usize {
            return Err(VectorSearchError::InvalidArgument(format!(
                "Source vector count ({n}) exceeds i32::MAX ({})",
                i32::MAX
            )));
        }

        let mut graph = Self::new_empty(source.metric(), config, n);
        if n == 0 {
            return Ok(graph);
        }

        let mut build_scratch = GraphBuildScratch::new(&graph.config, n);
        for q_id in 0..n {
            graph.insert_node_with_source(
                source,
                q_id,
                &mut build_scratch,
                #[cfg(feature = "instrument")]
                None,
            )?;
        }
        graph.upper_arena.shrink_to_fit();
        Ok(graph)
    }

    /// Inserts dense node `q_id` into `self` using `source` and reusable `build_scratch`.
    pub(crate) fn insert_node_with_source<S: DistanceSource>(
        &mut self,
        source: &S,
        q_id: usize,
        bs: &mut GraphBuildScratch,
        #[cfg(feature = "instrument")] mut stats: Option<&mut HnswBuildStats>,
    ) -> Result<()> {
        if self.node_meta.is_empty() {
            self.config.validate()?;
        }
        if q_id > i32::MAX as usize {
            return Err(VectorSearchError::InvalidArgument(format!(
                "Vector id {q_id} exceeds i32::MAX ({})",
                i32::MAX
            )));
        }
        if q_id >= source.len() {
            return Err(VectorSearchError::InvalidArgument(format!(
                "Vector id {q_id} out of bounds for matrix with {} rows",
                source.len()
            )));
        }
        if q_id != self.node_meta.len() {
            return Err(VectorSearchError::InvalidArgument(format!(
                "Vector id {q_id} must be inserted in order; next expected id is {}",
                self.node_meta.len()
            )));
        }
        if source.dim() == 0 {
            return Err(VectorSearchError::InvalidArgument(
                "matrix must have at least 1 column".to_string(),
            ));
        }

        let l = sample_layer(&mut bs.rng, self.config.effective_m_l()).min(u8::MAX as usize);
        let upper_offset = if l == 0 {
            u32::MAX
        } else {
            let off = self.upper_arena.len();
            let off_u32 = u32::try_from(off)
                .ok()
                .filter(|&v| v < u32::MAX)
                .ok_or_else(|| {
                    VectorSearchError::InvalidArgument(format!(
                        "upper_arena offset {off} exceeds u32::MAX - 1"
                    ))
                })?;
            let new_len = off
                .checked_add(l.saturating_mul(self.upper_stride))
                .ok_or_else(|| {
                    VectorSearchError::InvalidArgument("upper_arena length overflow".into())
                })?;
            self.upper_arena.resize(new_len, 0_u32);
            off_u32
        };

        self.node_meta.push(HnswNodeMeta {
            max_layer: l as u8,
            upper_offset,
        });
        self.layer0.resize((q_id + 1) * self.l0_stride, 0_u32);

        #[cfg(feature = "instrument")]
        let dist_evals_before = stats.as_deref().map_or(0, |s| {
            s.distance_evals_search + s.distance_evals_heuristic + s.distance_evals_shrink
        });

        let Some(mut curr_ep) = self.enter_point else {
            self.enter_point = Some(q_id);
            self.top_layer = l;
            #[cfg(feature = "instrument")]
            if let Some(s) = stats.as_deref_mut() {
                s.inserts_count += 1;
                s.dist_evals_per_insert_min = 0;
                s.dist_evals_per_insert_max = 0;
            }
            return Ok(());
        };

        let l_top = self.top_layer;
        let m_max = self.config.effective_m_max();
        let m_max0 = self.config.effective_m_max0();
        let keep_pruned_shrink = self.config.effective_keep_pruned_shrink();
        let mut e_cands = std::mem::take(&mut bs.heuristic.e_cands);

        // Phase A: Top-down greedy zoom-in (ef = 1) from l_top down to l + 1
        if l < l_top {
            for lc in (l + 1..=l_top).rev() {
                #[cfg(feature = "instrument")]
                let search_evals_before = bs.tracker.distance_evals;
                #[cfg(feature = "instrument")]
                let t_search = stats.is_some().then(Instant::now);

                self.search_layer_core(
                    curr_ep,
                    1,
                    lc,
                    &mut bs.tracker,
                    &mut bs.frontier,
                    &mut bs.results,
                    |nid| source.node_distance(q_id, nid),
                );

                #[cfg(feature = "instrument")]
                if let (Some(s), Some(t0)) = (stats.as_deref_mut(), t_search) {
                    s.time_search_layer_s += t0.elapsed().as_secs_f64();
                    s.distance_evals_search += bs.tracker.distance_evals - search_evals_before;
                    s.search_layer_calls += 1;
                }

                if let Some(best) = bs.results.iter().min_by(|a, b| a.cmp(b)) {
                    curr_ep = best.id;
                }
            }
        }

        // Phase B: Connect q_id at layers min(l_top, l) down to 0
        let start_layer = l_top.min(l);
        for lc in (0..=start_layer).rev() {
            let m_layer = if lc == 0 { m_max0 } else { m_max };

            #[cfg(feature = "instrument")]
            let search_evals_before = bs.tracker.distance_evals;
            #[cfg(feature = "instrument")]
            let t_search = stats.is_some().then(Instant::now);

            self.search_layer_core(
                curr_ep,
                self.config.ef_construction,
                lc,
                &mut bs.tracker,
                &mut bs.frontier,
                &mut bs.results,
                |nid| source.node_distance(q_id, nid),
            );

            #[cfg(feature = "instrument")]
            if let (Some(s), Some(t0)) = (stats.as_deref_mut(), t_search) {
                s.time_search_layer_s += t0.elapsed().as_secs_f64();
                s.distance_evals_search += bs.tracker.distance_evals - search_evals_before;
                s.search_layer_calls += 1;
            }

            drain_heap_asc(&mut bs.results, &mut bs.candidates);

            #[cfg(feature = "instrument")]
            let heur_evals_before = bs.heuristic.distance_evals;
            #[cfg(feature = "instrument")]
            let t_heur = stats.is_some().then(Instant::now);

            self.select_neighbors_heuristic_with_scratch(
                source,
                q_id,
                &bs.candidates,
                self.config.m,
                lc,
                self.config.extend_candidates,
                self.config.keep_pruned,
                &mut bs.heuristic,
            );

            #[cfg(feature = "instrument")]
            if let (Some(s), Some(t0)) = (stats.as_deref_mut(), t_heur) {
                s.time_heuristic_s += t0.elapsed().as_secs_f64();
                s.distance_evals_heuristic += bs.heuristic.distance_evals - heur_evals_before;
                s.heuristic_calls += 1;
                s.heuristic_insert_calls += 1;
            }

            bs.heuristic.outer_neighbors.clear();
            bs.heuristic
                .outer_neighbors
                .extend_from_slice(&bs.heuristic.r);

            let q_id_u32 = q_id as u32;
            for i in 0..bs.heuristic.outer_neighbors.len() {
                let e = bs.heuristic.outer_neighbors[i];
                self.push_neighbor_unique(lc, q_id, e as u32);
                let prev_deg_e = self.degree_at(lc, e);
                if prev_deg_e < m_layer {
                    self.push_neighbor_unique(lc, e, q_id_u32);
                } else if !self.neighbors(lc, e).contains(&q_id_u32) {
                    #[cfg(feature = "instrument")]
                    let t_shrink = stats.is_some().then(Instant::now);
                    #[cfg(feature = "instrument")]
                    let cand_dist_evals = (prev_deg_e + 1) as u64;
                    #[cfg(feature = "instrument")]
                    let shrink_heur_before = bs.heuristic.distance_evals;

                    e_cands.clear();
                    for &adj_u32 in self.neighbors(lc, e) {
                        let adj_id = adj_u32 as usize;
                        e_cands.push(Candidate {
                            distance: source.node_distance(adj_id, e),
                            id: adj_id,
                        });
                    }
                    e_cands.push(Candidate {
                        distance: source.node_distance(q_id, e),
                        id: q_id,
                    });

                    self.select_neighbors_heuristic_with_scratch(
                        source,
                        e,
                        &e_cands,
                        m_layer,
                        lc,
                        self.config.extend_candidates,
                        keep_pruned_shrink,
                        &mut bs.heuristic,
                    );
                    self.set_neighbors_from_slice(lc, e, &bs.heuristic.r);

                    #[cfg(feature = "instrument")]
                    if let (Some(s), Some(t0)) = (stats.as_deref_mut(), t_shrink) {
                        s.time_shrink_s += t0.elapsed().as_secs_f64();
                        let heur_evals = bs.heuristic.distance_evals - shrink_heur_before;
                        s.distance_evals_shrink += cand_dist_evals + heur_evals;
                        s.shrink_calls += 1;
                        s.heuristic_calls += 1;
                        s.heuristic_shrink_calls += 1;
                    }
                }
            }

            if let Some(best) = bs.candidates.first() {
                curr_ep = best.id;
            }
        }

        bs.heuristic.e_cands = e_cands;

        // Phase C: Update global entry point if new node exceeded l_top
        if l > l_top {
            self.top_layer = l;
            self.enter_point = Some(q_id);
        }

        #[cfg(feature = "instrument")]
        if let Some(s) = stats {
            let dist_evals_after =
                s.distance_evals_search + s.distance_evals_heuristic + s.distance_evals_shrink;
            let delta = dist_evals_after - dist_evals_before;
            if s.inserts_count == 0 {
                s.dist_evals_per_insert_min = delta;
                s.dist_evals_per_insert_max = delta;
            } else {
                s.dist_evals_per_insert_min = s.dist_evals_per_insert_min.min(delta);
                s.dist_evals_per_insert_max = s.dist_evals_per_insert_max.max(delta);
            }
            s.inserts_count += 1;
            s.distance_evals_total = dist_evals_after;
        }

        Ok(())
    }

    /// Shrinks over-allocated upper-layer arena capacity after bulk construction completes.
    pub(crate) fn shrink_upper_arena(&mut self) {
        self.upper_arena.shrink_to_fit();
    }

    /// 64-bit FNV-1a fingerprint of the graph structure and navigational entry point.
    #[must_use]
    pub fn graph_fingerprint(&self) -> u64 {
        let mut hash = FNV_OFFSET_BASIS_64;
        fnv1a_64_update_u64(&mut hash, self.num_vectors() as u64);
        let ep_val = self.enter_point.map(|ep| ep as u64).unwrap_or(u64::MAX);
        fnv1a_64_update_u64(&mut hash, ep_val);
        for i in 0..self.num_vectors() {
            let max_l = self.node_layer(i);
            fnv1a_64_update_u64(&mut hash, max_l as u64);
            for lc in 0..=max_l {
                for &nid in self.neighbors(lc, i) {
                    fnv1a_64_update_u64(&mut hash, nid as u64);
                }
            }
        }
        hash
    }

    /// Number of indexed vectors in the graph.
    #[inline]
    #[must_use]
    pub fn num_vectors(&self) -> usize {
        self.node_meta.len()
    }

    /// Current maximum layer height in the graph.
    #[inline]
    #[must_use]
    pub fn max_layer(&self) -> usize {
        self.top_layer
    }

    /// Global entry point node ID, or `None` if index is empty.
    #[inline]
    #[must_use]
    pub fn entry_point(&self) -> Option<usize> {
        self.enter_point
    }

    /// Reference to graph configuration.
    #[inline]
    #[must_use]
    pub fn config(&self) -> &HnswConfig {
        &self.config
    }

    /// Configured distance metric.
    #[inline]
    #[must_use]
    pub fn metric(&self) -> Metric {
        self.metric
    }

    /// Number of nodes present at layer `layer`.
    #[must_use]
    pub fn layer_node_count(&self, layer: usize) -> usize {
        self.node_meta
            .iter()
            .filter(|m| (m.max_layer as usize) >= layer)
            .count()
    }

    /// Node IDs present at layer `layer`.
    #[must_use]
    pub fn nodes_at_layer(&self, layer: usize) -> Vec<usize> {
        self.node_meta
            .iter()
            .enumerate()
            .filter_map(|(id, m)| ((m.max_layer as usize) >= layer).then_some(id))
            .collect()
    }

    /// Returns `true` if `node` exists at `layer`.
    #[inline]
    #[must_use]
    pub fn node_exists_at_layer(&self, layer: usize, node: usize) -> bool {
        node < self.node_meta.len() && (self.node_meta[node].max_layer as usize) >= layer
    }

    /// Maximum layer height of `node`.
    #[inline]
    #[must_use]
    pub fn node_layer(&self, node: usize) -> usize {
        self.node_meta.get(node).map_or(0, |m| m.max_layer as usize)
    }

    /// Outgoing neighbor node IDs (`u32`) for `node` at `layer`.
    #[inline]
    #[must_use]
    pub fn neighbors(&self, layer: usize, node: usize) -> &[u32] {
        let Some(meta) = self.node_meta.get(node) else {
            return &[];
        };
        if layer > meta.max_layer as usize {
            return &[];
        }
        if layer == 0 {
            let base = node * self.l0_stride;
            let deg = self.layer0[base] as usize;
            &self.layer0[base + 1..base + 1 + deg]
        } else {
            let base = (meta.upper_offset as usize) + (layer - 1) * self.upper_stride;
            let deg = self.upper_arena[base] as usize;
            &self.upper_arena[base + 1..base + 1 + deg]
        }
    }

    /// Bytes allocated by compact node metadata (`node_meta`).
    #[inline]
    #[must_use]
    pub fn node_meta_bytes(&self) -> usize {
        self.node_meta.capacity() * std::mem::size_of::<HnswNodeMeta>()
    }

    /// Bytes allocated by Layer-0 flat adjacency arena (`layer0`).
    #[inline]
    #[must_use]
    pub fn layer0_edges_bytes(&self) -> usize {
        self.layer0.capacity() * std::mem::size_of::<u32>()
    }

    /// Bytes allocated by upper-layer flat adjacency arena (`upper_arena`).
    #[inline]
    #[must_use]
    pub fn upper_layers_edges_bytes(&self) -> usize {
        self.upper_arena.capacity() * std::mem::size_of::<u32>()
    }

    /// Total graph-only topology memory footprint in bytes.
    #[inline]
    #[must_use]
    pub fn graph_only_memory_bytes(&self) -> usize {
        self.node_meta_bytes() + self.layer0_edges_bytes() + self.upper_layers_edges_bytes()
    }

    /// Graph-only memory footprint in mebibytes (MiB).
    #[inline]
    #[must_use]
    pub fn graph_only_memory_mb(&self) -> f64 {
        self.graph_only_memory_bytes() as f64 / (1024.0 * 1024.0)
    }

    /// Average graph-only memory per indexed vector in bytes.
    #[inline]
    #[must_use]
    pub fn graph_only_bytes_per_vector(&self) -> f64 {
        if self.node_meta.is_empty() {
            0.0
        } else {
            self.graph_only_memory_bytes() as f64 / self.node_meta.len() as f64
        }
    }

    /// Detailed breakdown matching [`HnswGraphComponents`].
    #[must_use]
    pub fn graph_components(&self) -> HnswGraphComponents {
        HnswGraphComponents {
            node_structs_bytes: self.node_meta_bytes(),
            layer0_edges_bytes: self.layer0_edges_bytes(),
            upper_layers_edges_bytes: self.upper_layers_edges_bytes(),
            outer_neighbors_headers_bytes: 0,
            visited_tracker_tags_bytes: 0,
            heuristic_scratch_bytes: 0,
        }
    }

    /// Executes pure quantized top-`k` search reusing caller-owned `scratch`.
    pub fn search_knn_with_scratch<S: DistanceSource>(
        &self,
        source: &S,
        query: &[f32],
        k: usize,
        ef_search: usize,
        scratch: &mut QuantizedSearchScratch<S::QueryState>,
    ) -> Result<Vec<Neighbor>> {
        let mut out = Vec::with_capacity(k.min(self.num_vectors()));
        self.search_knn_into_with_scratch(source, query, k, ef_search, scratch, &mut out)?;
        Ok(out)
    }

    /// Zero-allocation pure quantized top-`k` search writing results into `out`.
    pub fn search_knn_into_with_scratch<S: DistanceSource>(
        &self,
        source: &S,
        query: &[f32],
        k: usize,
        ef_search: usize,
        scratch: &mut QuantizedSearchScratch<S::QueryState>,
        out: &mut Vec<Neighbor>,
    ) -> Result<()> {
        self.search_knn_rerank_opt_into_with_scratch(
            source, None, query, k, ef_search, None, scratch, out,
        )
    }

    /// Executes quantized search with optional exact top-`R` reranking against `raw_base`.
    #[allow(clippy::too_many_arguments)]
    pub fn search_knn_rerank_with_scratch<S: DistanceSource>(
        &self,
        source: &S,
        raw_base: &RowMatrix<f32>,
        query: &[f32],
        k: usize,
        ef_search: usize,
        rerank_top_r: Option<usize>,
        scratch: &mut QuantizedSearchScratch<S::QueryState>,
    ) -> Result<Vec<Neighbor>> {
        let mut out = Vec::with_capacity(k.min(self.num_vectors()));
        self.search_knn_rerank_opt_into_with_scratch(
            source,
            Some(raw_base),
            query,
            k,
            ef_search,
            rerank_top_r,
            scratch,
            &mut out,
        )?;
        Ok(out)
    }

    /// Shared quantized + optional rerank search implementation writing into preallocated `out`.
    #[allow(clippy::too_many_arguments)]
    pub fn search_knn_rerank_opt_into_with_scratch<S: DistanceSource>(
        &self,
        source: &S,
        raw_base: Option<&RowMatrix<f32>>,
        query: &[f32],
        k: usize,
        ef_search: usize,
        rerank_top_r: Option<usize>,
        scratch: &mut QuantizedSearchScratch<S::QueryState>,
        out: &mut Vec<Neighbor>,
    ) -> Result<()> {
        self.validate_query_params(source, raw_base, query, k, rerank_top_r)?;
        self.search_knn_validated_into_with_scratch(
            source,
            raw_base,
            query,
            k,
            ef_search,
            rerank_top_r,
            scratch,
            out,
        );
        Ok(())
    }

    /// Batch sequential search returning `Vec<Vec<Neighbor>>`.
    #[allow(clippy::too_many_arguments)]
    pub fn search_batch_with_scratch<S: DistanceSource>(
        &self,
        source: &S,
        raw_base: Option<&RowMatrix<f32>>,
        queries: &RowMatrix<f32>,
        k: usize,
        ef_search: usize,
        rerank_top_r: Option<usize>,
        scratch: &mut QuantizedSearchScratch<S::QueryState>,
    ) -> Result<Vec<Vec<Neighbor>>> {
        self.validate_batch_params(source, raw_base, queries, k, rerank_top_r)?;
        let num_queries = queries.rows();
        if num_queries == 0 {
            return Ok(Vec::new());
        }
        let effective_k = k.min(self.num_vectors());
        let mut results: Vec<Vec<Neighbor>> = (0..num_queries)
            .map(|_| Vec::with_capacity(effective_k))
            .collect();
        for (qi, q_row) in queries.iter_rows().enumerate() {
            self.search_knn_validated_into_with_scratch(
                source,
                raw_base,
                q_row,
                k,
                ef_search,
                rerank_top_r,
                scratch,
                &mut results[qi],
            );
        }
        Ok(results)
    }

    /// Timed sequential batch search recording exact per-query latencies and [`SearchMetrics`].
    #[allow(clippy::too_many_arguments)]
    pub fn search_batch_timed_with_scratch<S: DistanceSource>(
        &self,
        source: &S,
        raw_base: Option<&RowMatrix<f32>>,
        queries: &RowMatrix<f32>,
        k: usize,
        ef_search: usize,
        rerank_top_r: Option<usize>,
        scratch: &mut QuantizedSearchScratch<S::QueryState>,
    ) -> Result<TimedQuantizedSearch> {
        self.validate_batch_params(source, raw_base, queries, k, rerank_top_r)?;
        let effective_ef = Self::effective_ef_search(k, ef_search, rerank_top_r);
        let num_queries = queries.rows();
        if num_queries == 0 {
            return Ok(TimedQuantizedSearch {
                results: Vec::new(),
                per_query_latency_ms: Vec::new(),
                metrics: SearchMetrics {
                    requested_ef_search: ef_search,
                    effective_ef_search: effective_ef,
                    rerank_top_r,
                    ..SearchMetrics::default()
                },
            });
        }

        let effective_k = k.min(self.num_vectors());
        let mut results: Vec<Vec<Neighbor>> = (0..num_queries)
            .map(|_| Vec::with_capacity(effective_k))
            .collect();
        let mut per_query_latency_ms = Vec::with_capacity(num_queries);

        let batch_start = Instant::now();
        for (qi, q_row) in queries.iter_rows().enumerate() {
            let q_start = Instant::now();
            self.search_knn_validated_into_with_scratch(
                source,
                raw_base,
                q_row,
                k,
                ef_search,
                rerank_top_r,
                scratch,
                &mut results[qi],
            );
            per_query_latency_ms.push(q_start.elapsed().as_secs_f64() * 1000.0);
        }
        let total_elapsed_s = batch_start.elapsed().as_secs_f64();
        let latency = compute_latency_stats(&per_query_latency_ms, total_elapsed_s);

        Ok(TimedQuantizedSearch {
            results,
            per_query_latency_ms,
            metrics: SearchMetrics {
                num_queries: latency.num_queries,
                total_s: latency.total_s,
                qps: latency.qps,
                min_ms: latency.min_ms,
                mean_ms: latency.mean_ms,
                p50_ms: latency.p50_ms,
                p95_ms: latency.p95_ms,
                p99_ms: latency.p99_ms,
                max_ms: latency.max_ms,
                requested_ef_search: ef_search,
                effective_ef_search: effective_ef,
                rerank_top_r,
            },
        })
    }

    /// Computes effective layer-0 beam width enforcing `ef_search.max(rerank_top_r).max(k)`.
    #[inline]
    #[must_use]
    pub fn effective_ef_search(k: usize, ef_search: usize, rerank_top_r: Option<usize>) -> usize {
        let base_ef = ef_search.max(k);
        match rerank_top_r {
            Some(r) => base_ef.max(r),
            None => base_ef,
        }
    }

    /// Serializes this graph deterministically to a binary stream.
    pub fn write_to<W: Write>(&self, writer: &mut W) -> Result<()> {
        writer.write_all(GRAPH_SNAPSHOT_MAGIC)?;
        write_u8(writer, metric_to_u8(self.metric))?;
        write_u64(writer, self.config.m as u64)?;
        write_u64(writer, self.config.m_max.map_or(u64::MAX, |v| v as u64))?;
        write_u64(writer, self.config.m_max0.map_or(u64::MAX, |v| v as u64))?;
        write_u64(writer, self.config.ef_construction as u64)?;
        match self.config.m_l {
            Some(v) => {
                write_u8(writer, 1)?;
                write_f64(writer, v)?;
            }
            None => {
                write_u8(writer, 0)?;
                write_f64(writer, 0.0)?;
            }
        }
        write_u8(writer, u8::from(self.config.extend_candidates))?;
        write_u8(writer, u8::from(self.config.keep_pruned))?;
        write_u8(
            writer,
            match self.config.keep_pruned_shrink {
                None => 0,
                Some(false) => 1,
                Some(true) => 2,
            },
        )?;
        write_u64(writer, self.config.seed)?;

        write_u64(writer, self.node_meta.len() as u64)?;
        write_u64(writer, self.enter_point.map_or(u64::MAX, |ep| ep as u64))?;
        write_u64(writer, self.top_layer as u64)?;
        write_u64(writer, self.l0_stride as u64)?;
        write_u64(writer, self.upper_stride as u64)?;

        for meta in &self.node_meta {
            write_u8(writer, meta.max_layer)?;
            write_u32(writer, meta.upper_offset)?;
        }

        write_u32_slice(writer, &self.layer0)?;
        write_u32_slice(writer, &self.upper_arena)?;
        Ok(())
    }

    /// Reads and structurally validates an [`HnswGraph`] from a binary stream.
    pub fn read_from<R: Read>(reader: &mut R) -> Result<Self> {
        read_magic(reader, GRAPH_SNAPSHOT_MAGIC, "CompactHnswGraph")?;

        let metric = metric_from_u8(read_u8(reader)?)?;
        let m = read_usize_u64(reader, "CompactHnswGraph m")?;
        let m_max = read_opt_usize_u64(reader, "CompactHnswGraph m_max")?;
        let m_max0 = read_opt_usize_u64(reader, "CompactHnswGraph m_max0")?;
        let ef_construction = read_usize_u64(reader, "CompactHnswGraph ef_construction")?;
        let has_m_l = read_u8(reader)?;
        let m_l_val = read_f64(reader)?;
        let m_l = match has_m_l {
            0 => None,
            1 => Some(m_l_val),
            other => {
                return Err(VectorSearchError::CorruptData(format!(
                    "Invalid m_l tag in CompactHnswGraph snapshot: {other}"
                )));
            }
        };
        let extend_candidates = read_bool_u8(reader, "extend_candidates")?;
        let keep_pruned = read_bool_u8(reader, "keep_pruned")?;
        let keep_pruned_shrink = match read_u8(reader)? {
            0 => None,
            1 => Some(false),
            2 => Some(true),
            other => {
                return Err(VectorSearchError::CorruptData(format!(
                    "Invalid keep_pruned_shrink tag: {other}"
                )));
            }
        };
        let seed = read_u64(reader)?;

        let config = HnswConfig {
            m,
            m_max,
            m_max0,
            ef_construction,
            m_l,
            extend_candidates,
            keep_pruned,
            keep_pruned_shrink,
            seed,
        };
        config.validate()?;

        let num_vectors = read_usize_u64(reader, "CompactHnswGraph num_vectors")?;
        if num_vectors > u32::MAX as usize {
            return Err(VectorSearchError::CorruptData(format!(
                "CompactHnswGraph num_vectors {num_vectors} exceeds u32::MAX"
            )));
        }

        let enter_point = match read_opt_usize_u64(reader, "CompactHnswGraph entry_point")? {
            None => None,
            Some(ep) if ep < num_vectors => Some(ep),
            Some(ep) => {
                return Err(VectorSearchError::CorruptData(format!(
                    "CompactHnswGraph entry_point {ep} out of range for {num_vectors} nodes"
                )));
            }
        };
        if num_vectors == 0 && enter_point.is_some() {
            return Err(VectorSearchError::CorruptData(
                "Empty CompactHnswGraph cannot have an entry point".to_string(),
            ));
        }
        if num_vectors > 0 && enter_point.is_none() {
            return Err(VectorSearchError::CorruptData(
                "Non-empty CompactHnswGraph must have an entry point".to_string(),
            ));
        }

        let top_layer = read_usize_u64(reader, "CompactHnswGraph top_layer")?;
        let l0_stride = read_usize_u64(reader, "CompactHnswGraph l0_stride")?;
        let upper_stride = read_usize_u64(reader, "CompactHnswGraph upper_stride")?;

        let expected_m_max0 = config.effective_m_max0();
        let expected_m_max = config.effective_m_max();
        if l0_stride != expected_m_max0 + 1 || upper_stride != expected_m_max + 1 {
            return Err(VectorSearchError::CorruptData(
                "CompactHnswGraph strides do not match config".to_string(),
            ));
        }

        let mut node_meta = Vec::with_capacity(num_vectors.min(INITIAL_READ_CAP));
        for _ in 0..num_vectors {
            let max_layer = read_u8(reader)?;
            let upper_offset = read_u32(reader)?;
            node_meta.push(HnswNodeMeta {
                max_layer,
                upper_offset,
            });
        }

        let expected_l0_len = num_vectors.checked_mul(l0_stride).ok_or_else(|| {
            VectorSearchError::CorruptData("CompactHnswGraph layer0 length overflows".to_string())
        })?;
        let layer0 = read_u32_vec(reader, expected_l0_len)?;
        if layer0.len() != expected_l0_len {
            return Err(VectorSearchError::CorruptData(format!(
                "CompactHnswGraph layer0 length {} != expected {expected_l0_len}",
                layer0.len()
            )));
        }

        let max_upper_len = num_vectors
            .saturating_mul(u8::MAX as usize)
            .saturating_mul(upper_stride);
        let upper_arena = read_u32_vec(reader, max_upper_len)?;

        let mut actual_top = 0_usize;
        for (id, meta) in node_meta.iter().enumerate() {
            actual_top = actual_top.max(meta.max_layer as usize);
            let base0 = id * l0_stride;
            let deg0 = layer0[base0] as usize;
            if deg0 > expected_m_max0 {
                return Err(VectorSearchError::CorruptData(format!(
                    "Node {id} layer 0 degree {deg0} exceeds m_max0 {expected_m_max0}"
                )));
            }
            for &nid in &layer0[base0 + 1..base0 + 1 + deg0] {
                if (nid as usize) >= num_vectors {
                    return Err(VectorSearchError::CorruptData(format!(
                        "Node {id} layer 0 neighbor {nid} >= num_vectors {num_vectors}"
                    )));
                }
                if nid as usize == id {
                    return Err(VectorSearchError::CorruptData(format!(
                        "Node {id} layer 0 contains self-loop"
                    )));
                }
            }

            let max_l = meta.max_layer as usize;
            if max_l > 0 {
                let off = meta.upper_offset as usize;
                let end = off.checked_add(max_l * upper_stride).ok_or_else(|| {
                    VectorSearchError::CorruptData(
                        "CompactHnswGraph upper_arena offset overflow".to_string(),
                    )
                })?;
                if end > upper_arena.len() {
                    return Err(VectorSearchError::CorruptData(format!(
                        "Node {id} upper arena slice [{off}..{end}) exceeds len {}",
                        upper_arena.len()
                    )));
                }
                for lc in 1..=max_l {
                    let base = off + (lc - 1) * upper_stride;
                    let deg = upper_arena[base] as usize;
                    if deg > expected_m_max {
                        return Err(VectorSearchError::CorruptData(format!(
                            "Node {id} layer {lc} degree {deg} exceeds m_max {expected_m_max}"
                        )));
                    }
                    for &nid in &upper_arena[base + 1..base + 1 + deg] {
                        if (nid as usize) >= num_vectors {
                            return Err(VectorSearchError::CorruptData(format!(
                                "Node {id} layer {lc} neighbor {nid} >= num_vectors {num_vectors}"
                            )));
                        }
                        if nid as usize == id {
                            return Err(VectorSearchError::CorruptData(format!(
                                "Node {id} layer {lc} contains self-loop"
                            )));
                        }
                    }
                }
            }
        }

        if top_layer != actual_top {
            return Err(VectorSearchError::CorruptData(format!(
                "CompactHnswGraph top_layer ({top_layer}) != max node layer ({actual_top})"
            )));
        }

        Ok(Self {
            metric,
            config,
            node_meta,
            layer0,
            upper_arena,
            l0_stride,
            upper_stride,
            enter_point,
            top_layer,
        })
    }

    fn validate_common_inputs<S: DistanceSource>(
        &self,
        source: &S,
        raw_base: Option<&RowMatrix<f32>>,
        k: usize,
        rerank_top_r: Option<usize>,
    ) -> Result<()> {
        if k == 0 {
            return Err(VectorSearchError::InvalidArgument(
                "k must be positive (> 0)".to_string(),
            ));
        }
        if rerank_top_r == Some(0) {
            return Err(VectorSearchError::InvalidArgument(
                "rerank_top_r must be positive (> 0) when specified; pass None to disable reranking"
                    .to_string(),
            ));
        }
        if source.len() != self.node_meta.len() {
            return Err(VectorSearchError::InvalidArgument(format!(
                "Distance source len ({}) does not match graph node count ({})",
                source.len(),
                self.node_meta.len()
            )));
        }
        if source.metric() != self.metric {
            return Err(VectorSearchError::InvalidArgument(format!(
                "Distance source metric ({}) does not match graph metric ({})",
                source.metric(),
                self.metric
            )));
        }
        if rerank_top_r.is_some() {
            let raw = raw_base.ok_or_else(|| {
                VectorSearchError::InvalidArgument(
                    "Reranking requires raw f32 base vectors (WithExactRerank mode or external raw_base)"
                        .to_string(),
                )
            })?;
            if raw.rows() != self.node_meta.len() {
                return Err(VectorSearchError::InvalidArgument(format!(
                    "raw_base row count ({}) does not match graph node count ({})",
                    raw.rows(),
                    self.node_meta.len()
                )));
            }
            if source.dim() > 0 && raw.cols() != source.dim() {
                return Err(VectorSearchError::DimensionMismatch {
                    expected: source.dim(),
                    actual: raw.cols(),
                });
            }
        }
        Ok(())
    }

    fn validate_query_params<S: DistanceSource>(
        &self,
        source: &S,
        raw_base: Option<&RowMatrix<f32>>,
        query: &[f32],
        k: usize,
        rerank_top_r: Option<usize>,
    ) -> Result<()> {
        self.validate_common_inputs(source, raw_base, k, rerank_top_r)?;
        if query.iter().any(|v| !v.is_finite()) {
            return Err(VectorSearchError::InvalidArgument(
                "query vector contains non-finite value (NaN/Inf)".to_string(),
            ));
        }
        if source.dim() > 0 && query.len() != source.dim() {
            return Err(VectorSearchError::DimensionMismatch {
                expected: source.dim(),
                actual: query.len(),
            });
        }
        if let Some(raw) = raw_base {
            if raw.rows() > 0 && query.len() != raw.cols() {
                return Err(VectorSearchError::DimensionMismatch {
                    expected: raw.cols(),
                    actual: query.len(),
                });
            }
        }
        Ok(())
    }

    fn validate_batch_params<S: DistanceSource>(
        &self,
        source: &S,
        raw_base: Option<&RowMatrix<f32>>,
        queries: &RowMatrix<f32>,
        k: usize,
        rerank_top_r: Option<usize>,
    ) -> Result<()> {
        self.validate_common_inputs(source, raw_base, k, rerank_top_r)?;
        if queries.rows() > 0 {
            if source.dim() > 0 && queries.cols() != source.dim() {
                return Err(VectorSearchError::DimensionMismatch {
                    expected: source.dim(),
                    actual: queries.cols(),
                });
            }
            if let Some(raw) = raw_base {
                if raw.rows() > 0 && queries.cols() != raw.cols() {
                    return Err(VectorSearchError::DimensionMismatch {
                        expected: raw.cols(),
                        actual: queries.cols(),
                    });
                }
            }
            if queries.as_slice().iter().any(|v| !v.is_finite()) {
                return Err(VectorSearchError::InvalidArgument(
                    "query vector contains non-finite value (NaN/Inf)".to_string(),
                ));
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn search_knn_validated_into_with_scratch<S: DistanceSource>(
        &self,
        source: &S,
        raw_base: Option<&RowMatrix<f32>>,
        query: &[f32],
        k: usize,
        ef_search: usize,
        rerank_top_r: Option<usize>,
        scratch: &mut QuantizedSearchScratch<S::QueryState>,
        out: &mut Vec<Neighbor>,
    ) {
        out.clear();
        let Some(mut curr_ep) = self.enter_point else {
            return;
        };

        let effective_ef = Self::effective_ef_search(k, ef_search, rerank_top_r);
        source.prepare_query(query, &mut scratch.query_state);

        if self.top_layer >= 1 {
            for lc in (1..=self.top_layer).rev() {
                self.search_layer_core(
                    curr_ep,
                    1,
                    lc,
                    &mut scratch.tracker,
                    &mut scratch.frontier,
                    &mut scratch.results,
                    |nid| source.query_distance(&scratch.query_state, nid),
                );
                if let Some(best) = scratch.results.iter().min_by(|a, b| a.cmp(b)) {
                    curr_ep = best.id;
                }
            }
        }

        self.search_layer_core(
            curr_ep,
            effective_ef,
            0,
            &mut scratch.tracker,
            &mut scratch.frontier,
            &mut scratch.results,
            |nid| source.query_distance(&scratch.query_state, nid),
        );

        drain_heap_asc(&mut scratch.results, &mut scratch.raw_candidates);

        match (rerank_top_r, raw_base) {
            (Some(r), Some(raw)) => {
                let effective_r = r.max(k);
                let num_rerank = effective_r.min(scratch.raw_candidates.len());
                scratch.rerank_candidates.clear();
                for cand in &scratch.raw_candidates[..num_rerank] {
                    let sort_key = compute_metric_sort_key(self.metric, query, raw.row(cand.id));
                    scratch.rerank_candidates.push((sort_key, cand.id));
                }
                scratch
                    .rerank_candidates
                    .sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                let take_k = k.min(scratch.rerank_candidates.len());
                for &(sort_key, id) in &scratch.rerank_candidates[..take_k] {
                    out.push(Neighbor {
                        id,
                        distance: format_metric_output_distance(self.metric, sort_key),
                    });
                }
            }
            _ => {
                let take_k = k.min(scratch.raw_candidates.len());
                for cand in &scratch.raw_candidates[..take_k] {
                    out.push(Neighbor {
                        id: cand.id,
                        distance: source.format_output_distance(cand.distance),
                    });
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn search_layer_core<F>(
        &self,
        ep: usize,
        ef: usize,
        lc: usize,
        tracker: &mut VisitedTracker,
        frontier: &mut BinaryHeap<Reverse<Candidate>>,
        results: &mut BinaryHeap<Candidate>,
        mut dist_fn: F,
    ) where
        F: FnMut(usize) -> f32,
    {
        tracker.prepare(self.node_meta.len());
        tracker.mark_visited(ep);

        let cand_ep = Candidate {
            distance: dist_fn(ep),
            id: ep,
        };
        #[cfg(feature = "instrument")]
        let mut dist_evals = 1_u64;

        frontier.clear();
        results.clear();

        frontier.push(Reverse(cand_ep));
        results.push(cand_ep);

        while let Some(Reverse(curr)) = frontier.pop() {
            let furthest = *results.peek().expect("W never empty during search");
            if curr.distance > furthest.distance {
                break;
            }

            for &neighbor_u32 in self.neighbors(lc, curr.id) {
                let neighbor_id = neighbor_u32 as usize;
                if !tracker.is_visited(neighbor_id) {
                    tracker.mark_visited(neighbor_id);
                    let furthest_now = *results.peek().expect("W never empty");
                    let cand_neighbor = Candidate {
                        distance: dist_fn(neighbor_id),
                        id: neighbor_id,
                    };
                    #[cfg(feature = "instrument")]
                    {
                        dist_evals += 1;
                    }

                    if cand_neighbor < furthest_now || results.len() < ef {
                        frontier.push(Reverse(cand_neighbor));
                        results.push(cand_neighbor);

                        if results.len() > ef {
                            results.pop();
                        }
                    }
                }
            }
        }

        #[cfg(feature = "instrument")]
        {
            tracker.distance_evals += dist_evals;
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn select_neighbors_heuristic_with_scratch<S: DistanceSource>(
        &self,
        source: &S,
        base_id: usize,
        candidates: &[Candidate],
        m: usize,
        lc: usize,
        extend_candidates: bool,
        keep_pruned: bool,
        scratch: &mut HeuristicScratch,
    ) {
        #[cfg(feature = "instrument")]
        let mut dist_evals = 0_u64;

        scratch.w_set.clear();
        scratch.seen.clear();

        for &cand in candidates {
            if cand.id != base_id && scratch.seen.insert(cand.id) {
                scratch.w_set.push(cand);
            }
        }

        if extend_candidates {
            for &cand in candidates {
                for &adj_u32 in self.neighbors(lc, cand.id) {
                    let adj_id = adj_u32 as usize;
                    if adj_id != base_id && scratch.seen.insert(adj_id) {
                        let d_adj = source.node_distance(adj_id, base_id);
                        #[cfg(feature = "instrument")]
                        {
                            dist_evals += 1;
                        }
                        scratch.w_set.push(Candidate {
                            distance: d_adj,
                            id: adj_id,
                        });
                    }
                }
            }
        }

        scratch.w_d.clear();
        for &cand in &scratch.w_set {
            scratch.w_d.push(Reverse(cand));
        }

        scratch.r.clear();
        scratch.w_pruned.clear();

        while let Some(Reverse(e)) = scratch.w_d.pop() {
            if scratch.r.len() >= m {
                break;
            }

            let mut is_diverse = true;
            for &r_id in &scratch.r {
                let d_e_r = source.node_distance(e.id, r_id);
                #[cfg(feature = "instrument")]
                {
                    dist_evals += 1;
                }
                if d_e_r <= e.distance {
                    is_diverse = false;
                    break;
                }
            }

            if is_diverse {
                scratch.r.push(e.id);
            } else {
                scratch.w_pruned.push(e);
            }
        }

        if keep_pruned && scratch.r.len() < m {
            for &pruned_cand in &scratch.w_pruned {
                if scratch.r.len() >= m {
                    break;
                }
                scratch.r.push(pruned_cand.id);
            }
        }

        #[cfg(feature = "instrument")]
        {
            scratch.distance_evals += dist_evals;
        }
    }

    #[inline]
    fn layer_slot_base(&self, layer: usize, node: usize) -> (bool, usize) {
        if layer == 0 {
            (true, node * self.l0_stride)
        } else {
            let base =
                (self.node_meta[node].upper_offset as usize) + (layer - 1) * self.upper_stride;
            (false, base)
        }
    }

    #[inline]
    fn degree_at(&self, layer: usize, node: usize) -> usize {
        let (is_l0, base) = self.layer_slot_base(layer, node);
        if is_l0 {
            self.layer0[base] as usize
        } else {
            self.upper_arena[base] as usize
        }
    }

    #[inline]
    fn push_neighbor_unique(&mut self, layer: usize, node: usize, target: u32) {
        let (is_l0, base) = self.layer_slot_base(layer, node);
        let slice = if is_l0 {
            &mut self.layer0
        } else {
            &mut self.upper_arena
        };
        let deg = slice[base] as usize;
        if !slice[base + 1..base + 1 + deg].contains(&target) {
            slice[base + 1 + deg] = target;
            slice[base] = (deg + 1) as u32;
        }
    }

    #[inline]
    fn set_neighbors_from_slice(&mut self, layer: usize, node: usize, selected: &[usize]) {
        let (is_l0, base) = self.layer_slot_base(layer, node);
        let deg = selected.len();
        let slice = if is_l0 {
            &mut self.layer0
        } else {
            &mut self.upper_arena
        };
        slice[base] = deg as u32;
        for (i, &id) in selected.iter().enumerate() {
            slice[base + 1 + i] = id as u32;
        }
    }
}

#[inline]
pub(crate) fn sample_layer(rng: &mut DeterministicRng, m_l: f64) -> usize {
    let u = rng.next_f64_open01();
    let l = (-u.ln() * m_l).floor();
    if l <= 0.0 || l.is_nan() {
        0
    } else {
        l as usize
    }
}

// -----------------------------------------------------------------------------
// Shared little-endian binary serialization primitives
// -----------------------------------------------------------------------------

#[inline]
pub(crate) fn metric_to_u8(metric: Metric) -> u8 {
    match metric {
        Metric::L2Squared => 0,
        Metric::Euclidean => 1,
        Metric::InnerProduct => 2,
    }
}

#[inline]
pub(crate) fn metric_from_u8(tag: u8) -> Result<Metric> {
    match tag {
        0 => Ok(Metric::L2Squared),
        1 => Ok(Metric::Euclidean),
        2 => Ok(Metric::InnerProduct),
        _ => Err(VectorSearchError::CorruptData(format!(
            "Invalid serialized Metric tag: {tag}"
        ))),
    }
}

#[inline]
pub(crate) fn read_magic<R: Read>(
    reader: &mut R,
    expected_magic: &[u8; 8],
    label: &str,
) -> Result<()> {
    let mut magic = [0_u8; 8];
    reader.read_exact(&mut magic)?;
    if &magic != expected_magic {
        return Err(VectorSearchError::CorruptData(format!(
            "Invalid {label} snapshot magic header"
        )));
    }
    Ok(())
}

#[inline]
pub(crate) fn read_usize_u64<R: Read>(reader: &mut R, label: &str) -> Result<usize> {
    let raw = read_u64(reader)?;
    usize::try_from(raw)
        .map_err(|_| VectorSearchError::CorruptData(format!("{label} ({raw}) overflows usize")))
}

#[inline]
pub(crate) fn write_u8<W: Write>(w: &mut W, val: u8) -> Result<()> {
    w.write_all(&[val])?;
    Ok(())
}

#[inline]
pub(crate) fn write_u32<W: Write>(w: &mut W, val: u32) -> Result<()> {
    w.write_all(&val.to_le_bytes())?;
    Ok(())
}

#[inline]
pub(crate) fn write_u64<W: Write>(w: &mut W, val: u64) -> Result<()> {
    w.write_all(&val.to_le_bytes())?;
    Ok(())
}

#[inline]
pub(crate) fn write_f64<W: Write>(w: &mut W, val: f64) -> Result<()> {
    w.write_all(&val.to_bits().to_le_bytes())?;
    Ok(())
}

pub(crate) fn write_u32_slice<W: Write>(w: &mut W, slice: &[u32]) -> Result<()> {
    write_u64(w, slice.len() as u64)?;
    for &v in slice {
        write_u32(w, v)?;
    }
    Ok(())
}

pub(crate) fn write_f32_slice<W: Write>(w: &mut W, slice: &[f32]) -> Result<()> {
    write_u64(w, slice.len() as u64)?;
    for &v in slice {
        w.write_all(&v.to_bits().to_le_bytes())?;
    }
    Ok(())
}

#[inline]
pub(crate) fn read_u8<R: Read>(r: &mut R) -> Result<u8> {
    let mut buf = [0_u8; 1];
    r.read_exact(&mut buf)?;
    Ok(buf[0])
}

#[inline]
pub(crate) fn read_u32<R: Read>(r: &mut R) -> Result<u32> {
    let mut buf = [0_u8; 4];
    r.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

#[inline]
pub(crate) fn read_u64<R: Read>(r: &mut R) -> Result<u64> {
    let mut buf = [0_u8; 8];
    r.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}

#[inline]
pub(crate) fn read_f64<R: Read>(r: &mut R) -> Result<f64> {
    let mut buf = [0_u8; 8];
    r.read_exact(&mut buf)?;
    Ok(f64::from_bits(u64::from_le_bytes(buf)))
}

pub(crate) fn read_u32_vec<R: Read>(r: &mut R, max_len: usize) -> Result<Vec<u32>> {
    let len = read_usize_u64(r, "Serialized u32 vector length")?;
    if len > max_len {
        return Err(VectorSearchError::CorruptData(format!(
            "Serialized u32 vector length {len} exceeds maximum allowed {max_len}"
        )));
    }
    let mut out = Vec::with_capacity(len.min(INITIAL_READ_CAP));
    for _ in 0..len {
        out.push(read_u32(r)?);
    }
    Ok(out)
}

pub(crate) fn read_f32_vec<R: Read>(r: &mut R, expected_len: usize) -> Result<Vec<f32>> {
    let len = read_usize_u64(r, "Serialized f32 vector length")?;
    if len != expected_len {
        return Err(VectorSearchError::CorruptData(format!(
            "Serialized f32 vector length mismatch: expected {expected_len}, got {len}"
        )));
    }
    let mut out = Vec::with_capacity(len.min(INITIAL_READ_CAP));
    let mut buf = [0_u8; 4];
    for _ in 0..len {
        r.read_exact(&mut buf)?;
        out.push(f32::from_bits(u32::from_le_bytes(buf)));
    }
    Ok(out)
}

#[inline]
fn read_opt_usize_u64<R: Read>(reader: &mut R, label: &str) -> Result<Option<usize>> {
    let raw = read_u64(reader)?;
    if raw == u64::MAX {
        Ok(None)
    } else {
        usize::try_from(raw)
            .map(Some)
            .map_err(|_| VectorSearchError::CorruptData(format!("{label} overflows usize")))
    }
}

#[inline]
fn read_bool_u8<R: Read>(reader: &mut R, label: &str) -> Result<bool> {
    match read_u8(reader)? {
        0 => Ok(false),
        1 => Ok(true),
        other => Err(VectorSearchError::CorruptData(format!(
            "Invalid {label} byte: {other}"
        ))),
    }
}
