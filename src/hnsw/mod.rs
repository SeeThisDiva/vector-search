//! Hierarchical Navigable Small World (HNSW) Approximate Nearest Neighbor Search.
//!
//! Conforms to Malkov & Yashunin (2018) TPAMI and `docs/HNSW_ALGORITHM.md` (Algorithms 1–5).
//! Implemented in 100% safe Rust under `#![forbid(unsafe_code)]` using only `std`.

pub mod filtered;
pub mod graph;

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use std::time::Instant;

use crate::dataset::texmex_io::{write_file_atomic, IO_BUF_CAPACITY};
use crate::distance::{compute_metric_sort_key, format_metric_output_distance, Metric};
use crate::error::{Result, VectorSearchError};
use crate::exact_knn::{resolve_worker_count, KnnSearchResult, TimedKnnSearchResult};
use crate::matrix::RowMatrix;
use crate::recall::{compute_latency_stats, LatencyStats};

use filtered::record_layer_distance_counter;
pub use filtered::{FilterStrategy, FilteredSearchCounters, FilteredSearchScratch};
pub(crate) use graph::{drain_heap_asc, F32VectorSource, GraphBuildScratch};
pub use graph::{
    fnv1a_64_update_u64, results_to_knn_search_result, Candidate, DistanceSource, HeuristicScratch,
    HnswBuildStats, HnswConfig, HnswGraph, HnswGraphComponents, HnswNodeMeta, Neighbor,
    QuantizedSearchScratch, SearchMetrics, TimedQuantizedSearch, VisitedTracker,
    FNV_OFFSET_BASIS_64, FNV_PRIME_64,
};

/// Hierarchical Navigable Small World (HNSW) Approximate Nearest Neighbor index over a
/// borrowed `f32` [`RowMatrix`].
///
/// Wraps the lifetime-free flat-arena [`HnswGraph`]. Construction-only state (`rng`,
/// `heuristic_scratch`, `visited_tracker`) is dropped immediately when [`HnswIndex::build`]
/// finishes so all read-only search methods take `&self`.
pub struct HnswIndex<'a> {
    pub(super) graph: HnswGraph,
    pub(super) matrix: &'a RowMatrix<f32>,
    build_state: Option<Box<GraphBuildScratch>>,
    #[cfg(feature = "instrument")]
    pub build_stats: HnswBuildStats,
}

impl<'a> HnswIndex<'a> {
    /// Initializes an empty HNSW index over `matrix` for incremental [`HnswIndex::insert`] calls.
    pub fn new(matrix: &'a RowMatrix<f32>, metric: Metric, config: HnswConfig) -> Self {
        let graph = HnswGraph::new_empty(metric, config, matrix.rows());
        Self {
            graph,
            matrix,
            build_state: None,
            #[cfg(feature = "instrument")]
            build_stats: HnswBuildStats::default(),
        }
    }

    /// Reattaches a persisted or prebuilt [`HnswGraph`] to `matrix` after validating row count and finiteness.
    pub fn from_graph(graph: HnswGraph, matrix: &'a RowMatrix<f32>) -> Result<Self> {
        if graph.num_vectors() > 0 {
            crate::matrix::validate_f32_base_matrix(matrix, i32::MAX as usize, "i32::MAX")?;
        }
        if graph.num_vectors() != matrix.rows() {
            return Err(VectorSearchError::InvalidArgument(format!(
                "Graph node count ({}) does not match matrix rows ({})",
                graph.num_vectors(),
                matrix.rows()
            )));
        }
        Ok(Self {
            graph,
            matrix,
            build_state: None,
            #[cfg(feature = "instrument")]
            build_stats: HnswBuildStats::default(),
        })
    }

    /// Builds an HNSW index from scratch by inserting all rows in `matrix`.
    pub fn build(matrix: &'a RowMatrix<f32>, metric: Metric, config: HnswConfig) -> Result<Self> {
        config.validate()?;
        if matrix.rows() > 0 {
            crate::matrix::validate_f32_base_matrix(matrix, i32::MAX as usize, "i32::MAX")?;
        }

        let mut graph = HnswGraph::new_empty(metric, config, matrix.rows());
        #[cfg(feature = "instrument")]
        let mut build_stats = HnswBuildStats::default();
        #[cfg(feature = "instrument")]
        let t_build_start = Instant::now();

        if matrix.rows() > 0 {
            let source = F32VectorSource { matrix, metric };
            let mut build_scratch = GraphBuildScratch::new(graph.config(), matrix.rows());
            for id in 0..matrix.rows() {
                graph.insert_node_with_source(
                    &source,
                    id,
                    &mut build_scratch,
                    #[cfg(feature = "instrument")]
                    Some(&mut build_stats),
                )?;
            }
            graph.shrink_upper_arena();
        }

        #[cfg(feature = "instrument")]
        let mut index = Self {
            graph,
            matrix,
            build_state: None,
            build_stats,
        };
        #[cfg(not(feature = "instrument"))]
        let index = Self {
            graph,
            matrix,
            build_state: None,
        };

        #[cfg(feature = "instrument")]
        {
            let elapsed = t_build_start.elapsed().as_secs_f64();
            index.finalize_build_stats(elapsed);
        }

        Ok(index)
    }

    /// Borrows the underlying lifetime-free [`HnswGraph`].
    #[inline]
    #[must_use]
    pub fn graph(&self) -> &HnswGraph {
        &self.graph
    }

    /// Consumes this index and returns the owned [`HnswGraph`] without cloning.
    #[inline]
    #[must_use]
    pub fn into_graph(self) -> HnswGraph {
        self.graph
    }

    /// Writes the graph topology deterministically to `path`.
    pub fn write_graph_snapshot<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        write_file_atomic(path.as_ref(), |writer| self.graph.write_to(writer))
    }

    /// Reads a graph topology snapshot from `path` and attaches it to `matrix`.
    pub fn read_graph_snapshot<P: AsRef<Path>>(
        path: P,
        matrix: &'a RowMatrix<f32>,
    ) -> Result<Self> {
        let file = File::open(path.as_ref())?;
        let mut reader = BufReader::with_capacity(IO_BUF_CAPACITY, file);
        let graph = HnswGraph::read_from(&mut reader)?;
        Self::from_graph(graph, matrix)
    }

    /// Returns the build instrumentation statistics, if the `instrument` feature was enabled during build.
    #[cfg(feature = "instrument")]
    #[must_use]
    pub fn build_stats(&self) -> Option<&HnswBuildStats> {
        Some(&self.build_stats)
    }

    /// Returns the build instrumentation statistics, if the `instrument` feature was enabled during build.
    #[cfg(not(feature = "instrument"))]
    #[must_use]
    pub fn build_stats(&self) -> Option<&HnswBuildStats> {
        None
    }

    /// Finalizes build statistics with the measured total build time.
    #[cfg(feature = "instrument")]
    pub fn finalize_build_stats(&mut self, total_build_time_s: f64) {
        self.build_stats.total_build_time_s = total_build_time_s;
        self.build_stats.distance_evals_total = self.build_stats.distance_evals_search
            + self.build_stats.distance_evals_heuristic
            + self.build_stats.distance_evals_shrink;
        if self.build_stats.inserts_count > 0 {
            self.build_stats.dist_evals_per_insert_mean = self.build_stats.distance_evals_total
                as f64
                / self.build_stats.inserts_count as f64;
        }
        let phase_time_sum = self.build_stats.time_search_layer_s
            + self.build_stats.time_heuristic_s
            + self.build_stats.time_shrink_s;
        self.build_stats.time_other_overhead_s = (total_build_time_s - phase_time_sum).max(0.0);

        if total_build_time_s > 0.0 {
            self.build_stats.pct_search_layer =
                (self.build_stats.time_search_layer_s / total_build_time_s) * 100.0;
            self.build_stats.pct_heuristic =
                (self.build_stats.time_heuristic_s / total_build_time_s) * 100.0;
            self.build_stats.pct_shrink =
                (self.build_stats.time_shrink_s / total_build_time_s) * 100.0;
            self.build_stats.pct_other_overhead =
                (self.build_stats.time_other_overhead_s / total_build_time_s) * 100.0;
        }
    }

    /// 64-bit FNV-1a fingerprint of the graph structure and navigational entry point.
    #[inline]
    #[must_use]
    pub fn graph_fingerprint(&self) -> u64 {
        self.graph.graph_fingerprint()
    }

    /// Number of indexed vectors in the graph.
    #[inline]
    #[must_use]
    pub fn num_vectors(&self) -> usize {
        self.graph.num_vectors()
    }

    /// Current maximum layer height in the graph.
    #[inline]
    #[must_use]
    pub fn max_layer(&self) -> usize {
        self.graph.max_layer()
    }

    /// Global entry point node ID, or `None` if index is empty.
    #[inline]
    #[must_use]
    pub fn entry_point(&self) -> Option<usize> {
        self.graph.entry_point()
    }

    /// Graph-only memory footprint (node metadata and flat adjacency arenas) in bytes.
    #[inline]
    #[must_use]
    pub fn graph_only_memory_bytes(&self) -> usize {
        self.graph.graph_only_memory_bytes()
    }

    /// Graph-only memory footprint in mebibytes (MiB).
    #[inline]
    #[must_use]
    pub fn graph_only_memory_mb(&self) -> f64 {
        self.graph.graph_only_memory_mb()
    }

    /// Average graph-only memory per indexed vector in bytes.
    #[inline]
    #[must_use]
    pub fn graph_only_bytes_per_vector(&self) -> f64 {
        self.graph.graph_only_bytes_per_vector()
    }

    /// Graph memory footprint in bytes (including any retained incremental build tracker).
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.graph.graph_only_memory_bytes()
            + self
                .build_state
                .as_ref()
                .map_or(0, |bs| bs.tracker.memory_bytes())
    }

    /// Graph memory footprint in mebibytes (MiB).
    #[inline]
    #[must_use]
    pub fn memory_mb(&self) -> f64 {
        self.memory_bytes() as f64 / (1024.0 * 1024.0)
    }

    /// Average graph memory per indexed vector in bytes.
    #[inline]
    #[must_use]
    pub fn bytes_per_vector(&self) -> f64 {
        let n = self.num_vectors();
        if n == 0 {
            0.0
        } else {
            self.memory_bytes() as f64 / n as f64
        }
    }

    /// Detailed breakdown of memory allocated across individual graph components.
    #[must_use]
    pub fn graph_components(&self) -> HnswGraphComponents {
        let mut comp = self.graph.graph_components();
        if let Some(bs) = &self.build_state {
            comp.visited_tracker_tags_bytes = bs.tracker.memory_bytes();
            comp.heuristic_scratch_bytes = bs.heuristic.memory_bytes();
        }
        comp
    }

    /// Reference to graph configuration.
    #[inline]
    #[must_use]
    pub fn config(&self) -> &HnswConfig {
        self.graph.config()
    }

    /// Configured distance metric.
    #[inline]
    #[must_use]
    pub fn metric(&self) -> Metric {
        self.graph.metric()
    }

    /// Number of nodes present at layer `layer`.
    #[inline]
    #[must_use]
    pub fn layer_node_count(&self, layer: usize) -> usize {
        self.graph.layer_node_count(layer)
    }

    /// Node IDs present at layer `layer`.
    #[inline]
    #[must_use]
    pub fn nodes_at_layer(&self, layer: usize) -> Vec<usize> {
        self.graph.nodes_at_layer(layer)
    }

    /// Returns true if node `node` exists at layer `layer`.
    #[inline]
    #[must_use]
    pub fn node_exists_at_layer(&self, layer: usize, node: usize) -> bool {
        self.graph.node_exists_at_layer(layer, node)
    }

    /// Maximum layer height of node `node`.
    #[inline]
    #[must_use]
    pub fn node_layer(&self, node: usize) -> usize {
        self.graph.node_layer(node)
    }

    /// Outgoing neighbor node IDs (`u32`) for `node` at layer `layer`.
    #[inline]
    #[must_use]
    pub fn neighbors(&self, layer: usize, node: usize) -> &[u32] {
        self.graph.neighbors(layer, node)
    }

    fn ensure_build_state(&mut self) -> &mut GraphBuildScratch {
        let cfg = self.graph.config();
        let cap = self.matrix.rows();
        self.build_state
            .get_or_insert_with(|| Box::new(GraphBuildScratch::new(cfg, cap)))
    }

    /// Draws a random layer height using inverse transform sampling: `l = floor(-ln(U) * m_L)`.
    #[inline]
    pub fn sample_layer(&mut self) -> usize {
        let m_l = self.graph.config().effective_m_l();
        let bs = self.ensure_build_state();
        graph::sample_layer(&mut bs.rng, m_l)
    }

    #[inline]
    pub(super) fn compute_distance(&self, query: &[f32], base_id: usize) -> f32 {
        compute_metric_sort_key(self.metric(), query, self.matrix.row(base_id))
    }

    #[inline]
    pub(super) fn format_output_distance(&self, sort_key: f32) -> f32 {
        format_metric_output_distance(self.metric(), sort_key)
    }

    pub(super) fn validate_query_slice(
        &self,
        query_data: &[f32],
        query_dim: usize,
        k: usize,
    ) -> Result<()> {
        if k == 0 {
            return Err(VectorSearchError::InvalidArgument(
                "k must be positive (> 0)".to_string(),
            ));
        }
        if query_data.iter().any(|v| !v.is_finite()) {
            return Err(VectorSearchError::InvalidArgument(
                "query vector contains non-finite value (NaN/Inf)".to_string(),
            ));
        }
        if self.matrix.cols() > 0 && query_dim != self.matrix.cols() {
            return Err(VectorSearchError::DimensionMismatch {
                expected: self.matrix.cols(),
                actual: query_dim,
            });
        }
        Ok(())
    }

    pub(super) fn format_candidates(&self, cands: &[Candidate], limit: usize) -> Vec<(f32, usize)> {
        let take = limit.min(cands.len());
        let mut results = Vec::with_capacity(take);
        for cand in &cands[..take] {
            results.push((self.format_output_distance(cand.distance), cand.id));
        }
        results
    }

    /// Explores the graph at layer `lc` starting from `ep` tracking up to `ef` candidates (Algorithm 2).
    pub fn search_layer(
        &self,
        query: &[f32],
        ep: usize,
        ef: usize,
        lc: usize,
        tracker: &mut VisitedTracker,
    ) -> BinaryHeap<Candidate> {
        let cap = ef
            .min(self.num_vectors())
            .saturating_add(self.config().effective_m_max0());
        let mut c = BinaryHeap::<Reverse<Candidate>>::with_capacity(cap);
        let mut w = BinaryHeap::<Candidate>::with_capacity(cap);
        self.search_layer_with_scratch_inner::<false>(
            query, ep, ef, lc, tracker, &mut c, &mut w, None, None,
        );
        w
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn search_layer_with_scratch_inner<const COLLECT_COUNTERS: bool>(
        &self,
        query: &[f32],
        ep: usize,
        ef: usize,
        lc: usize,
        tracker: &mut VisitedTracker,
        c: &mut BinaryHeap<Reverse<Candidate>>,
        w: &mut BinaryHeap<Candidate>,
        predicate_bitset: Option<&crate::filter::DenseBitset>,
        mut counters: Option<&mut FilteredSearchCounters>,
    ) {
        self.graph
            .search_layer_core(ep, ef, lc, tracker, c, w, |nid| {
                let d = self.compute_distance(query, nid);
                if COLLECT_COUNTERS {
                    record_layer_distance_counter(&mut counters, nid, lc, predicate_bitset);
                }
                d
            });
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn search_top_layers_greedy<const COLLECT_COUNTERS: bool>(
        &self,
        query: &[f32],
        mut curr_ep: usize,
        tracker: &mut VisitedTracker,
        frontier: &mut BinaryHeap<Reverse<Candidate>>,
        results: &mut BinaryHeap<Candidate>,
        predicate_bitset: Option<&crate::filter::DenseBitset>,
        mut counters: Option<&mut FilteredSearchCounters>,
    ) -> usize {
        let top = self.max_layer();
        if top >= 1 {
            for lc in (1..=top).rev() {
                self.search_layer_with_scratch_inner::<COLLECT_COUNTERS>(
                    query,
                    curr_ep,
                    1,
                    lc,
                    tracker,
                    frontier,
                    results,
                    predicate_bitset,
                    counters.as_deref_mut(),
                );
                if let Some(best) = results.iter().min_by(|a, b| a.cmp(b)) {
                    curr_ep = best.id;
                }
            }
        }
        curr_ep
    }

    /// Selects diverse neighbors reusing preallocated buffers in `scratch` (Algorithm 4).
    #[allow(clippy::too_many_arguments)]
    pub fn select_neighbors_heuristic_with_scratch(
        &self,
        base_id: usize,
        candidates: &[Candidate],
        m: usize,
        lc: usize,
        extend_candidates: bool,
        keep_pruned: bool,
        scratch: &mut HeuristicScratch,
    ) {
        let source = F32VectorSource {
            matrix: self.matrix,
            metric: self.metric(),
        };
        self.graph.select_neighbors_heuristic_with_scratch(
            &source,
            base_id,
            candidates,
            m,
            lc,
            extend_candidates,
            keep_pruned,
            scratch,
        );
    }

    /// Selects up to `m` diverse neighbors from `candidates` using triangular pruning (Algorithm 4).
    pub fn select_neighbors_heuristic(
        &self,
        base_id: usize,
        candidates: &[Candidate],
        m: usize,
        lc: usize,
        extend_candidates: bool,
        keep_pruned: bool,
    ) -> Vec<usize> {
        let mut scratch = HeuristicScratch::new();
        self.select_neighbors_heuristic_with_scratch(
            base_id,
            candidates,
            m,
            lc,
            extend_candidates,
            keep_pruned,
            &mut scratch,
        );
        scratch.r
    }

    /// Inserts a new vector by its row `id` into the HNSW graph (Algorithm 1: INSERT).
    ///
    /// Ids must be inserted densely in order (`0, 1, 2, ...`).
    pub fn insert(&mut self, q_id: usize) -> Result<()> {
        let source = F32VectorSource {
            matrix: self.matrix,
            metric: self.graph.metric(),
        };
        let mut bs = self.build_state.take().unwrap_or_else(|| {
            Box::new(GraphBuildScratch::new(
                self.graph.config(),
                self.matrix.rows(),
            ))
        });
        let res = self.graph.insert_node_with_source(
            &source,
            q_id,
            &mut bs,
            #[cfg(feature = "instrument")]
            Some(&mut self.build_stats),
        );
        self.build_state = Some(bs);
        res
    }

    /// Queries the index for the top-`k` nearest neighbors to `query` (Algorithm 5: K-NN-SEARCH).
    pub fn search_knn(
        &self,
        query: &[f32],
        k: usize,
        ef_search: usize,
    ) -> Result<Vec<(f32, usize)>> {
        let mut tracker = VisitedTracker::new(self.num_vectors());
        self.search_knn_with_tracker(query, k, ef_search, &mut tracker)
    }

    /// Read-only search using an externally-provided `VisitedTracker`.
    pub fn search_knn_with_tracker(
        &self,
        query: &[f32],
        k: usize,
        ef_search: usize,
        tracker: &mut VisitedTracker,
    ) -> Result<Vec<(f32, usize)>> {
        self.search_knn_with_tracker_inner::<false>(query, k, ef_search, tracker, None, None)
    }

    pub(super) fn search_knn_raw_inner<const COLLECT_COUNTERS: bool>(
        &self,
        query: &[f32],
        k: usize,
        ef_search: usize,
        tracker: &mut VisitedTracker,
        predicate_bitset: Option<&crate::filter::DenseBitset>,
        mut counters: Option<&mut FilteredSearchCounters>,
    ) -> Result<Vec<Candidate>> {
        self.validate_query_slice(query, query.len(), k)?;

        let Some(curr_ep) = self.entry_point() else {
            return Ok(Vec::new());
        };

        let effective_ef = ef_search.max(k).min(self.num_vectors());
        let cap0 = effective_ef.saturating_add(self.config().effective_m_max0());
        let mut c0 = BinaryHeap::<Reverse<Candidate>>::with_capacity(cap0);
        let mut w = BinaryHeap::<Candidate>::with_capacity(cap0);

        let curr_ep = self.search_top_layers_greedy::<COLLECT_COUNTERS>(
            query,
            curr_ep,
            tracker,
            &mut c0,
            &mut w,
            predicate_bitset,
            counters.as_deref_mut(),
        );

        self.search_layer_with_scratch_inner::<COLLECT_COUNTERS>(
            query,
            curr_ep,
            effective_ef,
            0,
            tracker,
            &mut c0,
            &mut w,
            predicate_bitset,
            counters,
        );

        let mut sorted = w.into_sorted_vec();
        sorted.truncate(k);
        Ok(sorted)
    }

    pub(super) fn search_knn_with_tracker_inner<const COLLECT_COUNTERS: bool>(
        &self,
        query: &[f32],
        k: usize,
        ef_search: usize,
        tracker: &mut VisitedTracker,
        predicate_bitset: Option<&crate::filter::DenseBitset>,
        counters: Option<&mut FilteredSearchCounters>,
    ) -> Result<Vec<(f32, usize)>> {
        let sorted = self.search_knn_raw_inner::<COLLECT_COUNTERS>(
            query,
            k,
            ef_search,
            tracker,
            predicate_bitset,
            counters,
        )?;
        Ok(self.format_candidates(&sorted, k))
    }

    /// Warms up graph caches by executing an untimed search.
    pub fn warmup(&self, query: &[f32], k: usize, ef_search: usize) -> Result<()> {
        let _ = self.search_knn(query, k, ef_search)?;
        Ok(())
    }

    /// Batch sequential query execution recording latency statistics.
    pub fn search_batch_timed(
        &self,
        queries: &RowMatrix<f32>,
        k: usize,
        ef_search: usize,
    ) -> Result<TimedKnnSearchResult> {
        let mut tracker = VisitedTracker::new(self.num_vectors());
        self.search_batch_timed_with_tracker(queries, k, ef_search, &mut tracker)
    }

    /// Read-only batch sequential query execution recording latency statistics using an
    /// externally-supplied [`VisitedTracker`].
    pub fn search_batch_timed_with_tracker(
        &self,
        queries: &RowMatrix<f32>,
        k: usize,
        ef_search: usize,
        tracker: &mut VisitedTracker,
    ) -> Result<TimedKnnSearchResult> {
        let num_queries = queries.rows();
        if num_queries == 0 {
            return Ok(TimedKnnSearchResult {
                result: KnnSearchResult {
                    indices: RowMatrix::empty(),
                    distances: RowMatrix::empty(),
                },
                per_query_latency_ms: Vec::new(),
                latency: LatencyStats::default(),
            });
        }

        let effective_k = k.min(self.num_vectors());
        let mut all_indices = Vec::with_capacity(num_queries * effective_k);
        let mut all_distances = Vec::with_capacity(num_queries * effective_k);
        let mut latencies_ms = Vec::with_capacity(num_queries);

        let batch_start = Instant::now();
        for q_row in queries.iter_rows() {
            let q_start = Instant::now();
            let hits = self.search_knn_with_tracker(q_row, k, ef_search, tracker)?;
            let q_ms = q_start.elapsed().as_secs_f64() * 1000.0;
            latencies_ms.push(q_ms);

            let hit_count = hits.len();
            for (dist, id) in hits {
                all_indices.push(id as i32);
                all_distances.push(dist);
            }
            for _ in hit_count..effective_k {
                all_indices.push(-1_i32);
                all_distances.push(f32::INFINITY);
            }
        }
        let total_elapsed_s = batch_start.elapsed().as_secs_f64();
        let stats = compute_latency_stats(&latencies_ms, total_elapsed_s);

        Ok(TimedKnnSearchResult {
            result: KnnSearchResult {
                indices: RowMatrix::new(num_queries, effective_k, all_indices)?,
                distances: RowMatrix::new(num_queries, effective_k, all_distances)?,
            },
            per_query_latency_ms: latencies_ms,
            latency: stats,
        })
    }

    /// Batch sequential query execution.
    pub fn search_batch(
        &self,
        queries: &RowMatrix<f32>,
        k: usize,
        ef_search: usize,
    ) -> Result<KnnSearchResult> {
        let timed = self.search_batch_timed(queries, k, ef_search)?;
        Ok(timed.result)
    }

    /// Scoped multi-threaded batch search with per-worker visited trackers.
    pub fn search_batch_parallel(
        &self,
        queries: &RowMatrix<f32>,
        k: usize,
        ef_search: usize,
        num_threads: usize,
    ) -> Result<KnnSearchResult> {
        let num_queries = queries.rows();
        if num_queries == 0 {
            return Ok(KnnSearchResult {
                indices: RowMatrix::empty(),
                distances: RowMatrix::empty(),
            });
        }

        self.validate_query_slice(queries.as_slice(), queries.cols(), k)?;

        if self.num_vectors() == 0 || self.entry_point().is_none() {
            return Ok(KnnSearchResult {
                indices: RowMatrix::new(num_queries, 0, vec![])?,
                distances: RowMatrix::new(num_queries, 0, vec![])?,
            });
        }

        let effective_k = k.min(self.num_vectors());
        let workers = resolve_worker_count(num_threads, num_queries);

        if workers == 1 {
            let mut tracker = VisitedTracker::new(self.num_vectors());
            let mut all_indices = Vec::with_capacity(num_queries * effective_k);
            let mut all_distances = Vec::with_capacity(num_queries * effective_k);
            for q_row in queries.iter_rows() {
                let hits = self.search_knn_with_tracker(q_row, k, ef_search, &mut tracker)?;
                let hit_count = hits.len();
                for (dist, id) in hits {
                    all_indices.push(id as i32);
                    all_distances.push(dist);
                }
                for _ in hit_count..effective_k {
                    all_indices.push(-1_i32);
                    all_distances.push(f32::INFINITY);
                }
            }
            return Ok(KnnSearchResult {
                indices: RowMatrix::new(num_queries, effective_k, all_indices)?,
                distances: RowMatrix::new(num_queries, effective_k, all_distances)?,
            });
        }

        let mut all_indices = vec![-1_i32; num_queries * effective_k];
        let mut all_distances = vec![f32::INFINITY; num_queries * effective_k];
        let chunk_size = num_queries.div_ceil(workers);

        std::thread::scope(|s| {
            let mut idx_rest = all_indices.as_mut_slice();
            let mut dist_rest = all_distances.as_mut_slice();
            let mut q_offset = 0;

            while q_offset < num_queries {
                let take_q = chunk_size.min(num_queries - q_offset);
                let take_elems = take_q * effective_k;
                let (idx_slice, next_idx) = idx_rest.split_at_mut(take_elems);
                let (dist_slice, next_dist) = dist_rest.split_at_mut(take_elems);
                idx_rest = next_idx;
                dist_rest = next_dist;

                let start_q = q_offset;
                q_offset += take_q;

                s.spawn(move || {
                    let mut tracker = VisitedTracker::new(self.num_vectors());
                    for local_i in 0..take_q {
                        let q_row = queries.row(start_q + local_i);
                        let hits = self
                            .search_knn_with_tracker(q_row, k, ef_search, &mut tracker)
                            .expect("query valid");
                        let out_base = local_i * effective_k;
                        for (j, (dist, id)) in hits.into_iter().enumerate() {
                            idx_slice[out_base + j] = id as i32;
                            dist_slice[out_base + j] = dist;
                        }
                    }
                });
            }
        });

        Ok(KnnSearchResult {
            indices: RowMatrix::new(num_queries, effective_k, all_indices)?,
            distances: RowMatrix::new(num_queries, effective_k, all_distances)?,
        })
    }
}
