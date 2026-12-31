//! Quantized vector search engines (`SQ8` and `PQ`) over the unified lifetime-free [`CompactHnswGraph`].

pub mod graph;
pub mod pq;
pub mod sq8;

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::Arc;

use crate::dataset::texmex_io::{write_file_atomic, IO_BUF_CAPACITY};
use crate::dataset::{inspect_fvecs_header, stream_fvecs_chunks, stream_fvecs_chunks_max_rows};
use crate::distance::Metric;
use crate::error::{Result, VectorSearchError};
pub(crate) use crate::hnsw::graph::{
    metric_from_u8, metric_to_u8, read_f32_vec, read_f64, read_magic, read_u64, read_u8,
    read_usize_u64, write_f32_slice, write_f64, write_u64, write_u8,
};
use crate::matrix::{validate_f32_base_matrix, RowMatrix};

pub use graph::{
    results_to_knn_search_result, CompactHnswGraph, Neighbor, QuantizedBuildMode,
    QuantizedBuildTimings, QuantizedDistanceSource, QuantizedMemoryProfile, QuantizedSearchScratch,
    QuantizedStorageMode, SearchMetrics, TimedQuantizedSearch,
};
pub use pq::{
    pq_adc_distance, pq_sdc_distance, HnswPqIndex, PqBuildTimings, PqCodebook, PqConfig,
    PqQueryState, PqTrainer, PqVectors, PqWithSdc, PQ_DEFAULT_MAX_LLOYD_ITERS,
    PQ_DEFAULT_MAX_TRAIN_VECTORS, PQ_DEFAULT_SEED, PQ_K_CENTROIDS,
};
pub use sq8::{
    inner_product_sq8, inner_product_sq8_symmetric, l2_squared_sq8_expanded,
    l2_squared_sq8_shifted, l2_squared_sq8_symmetric, l2_squared_sq8_symmetric_from_scales,
    HnswSq8Index, Sq8KernelKind, Sq8Quantizer, Sq8QueryState, Sq8Vectors,
};

pub(crate) const STREAMING_CHUNK_ROWS: usize = 4_096;

/// Validates that `base` is non-empty, fits within `u32` node IDs, and contains only finite floats,
/// returning `(rows, cols)`.
pub(crate) fn validate_base_matrix(base: &RowMatrix<f32>) -> Result<(usize, usize)> {
    validate_f32_base_matrix(base, u32::MAX as usize, "u32::MAX")
}

/// Validates a raw base matrix before attaching it to an already-built quantized index.
pub(crate) fn validate_attached_raw_base(
    raw_base: &RowMatrix<f32>,
    expected_rows: usize,
    expected_dim: usize,
) -> Result<()> {
    validate_base_matrix(raw_base)?;
    if raw_base.rows() != expected_rows {
        return Err(VectorSearchError::InvalidArgument(format!(
            "raw_base row count ({}) does not match index vector count ({expected_rows})",
            raw_base.rows()
        )));
    }
    if raw_base.cols() != expected_dim {
        return Err(VectorSearchError::DimensionMismatch {
            expected: expected_dim,
            actual: raw_base.cols(),
        });
    }
    Ok(())
}

/// Inspects an `.fvecs` header for streaming calibration/training and computes `(num_vecs, dim, chunk_rows)`.
pub(crate) fn inspect_streaming_fvecs(
    path: &Path,
    max_rows: Option<usize>,
) -> Result<(usize, usize, usize)> {
    if max_rows == Some(0) {
        return Err(VectorSearchError::InvalidArgument(
            "max_rows must be positive (> 0) when specified".to_string(),
        ));
    }
    let header = inspect_fvecs_header(path)?;
    let num_vecs = max_rows.map_or(header.num_rows, |limit| header.num_rows.min(limit));
    if num_vecs > u32::MAX as usize {
        return Err(VectorSearchError::InvalidArgument(format!(
            "base_vectors row count {num_vecs} exceeds u32::MAX"
        )));
    }
    let chunk_rows = STREAMING_CHUNK_ROWS
        .min((16 * 1024 * 1024 / (header.dim * 4)).max(1))
        .min(num_vecs)
        .max(1);
    Ok((num_vecs, header.dim, chunk_rows))
}

/// Streams up to `max_rows` records from `path` in chunks of `chunk_rows` rows.
pub(crate) fn stream_fvecs_bounded<F>(
    path: &Path,
    max_rows: Option<usize>,
    chunk_rows: usize,
    on_chunk: F,
) -> Result<()>
where
    F: FnMut(usize, usize, &[f32]),
{
    match max_rows {
        None => {
            stream_fvecs_chunks(path, chunk_rows, on_chunk)?;
        }
        Some(_) => {
            stream_fvecs_chunks_max_rows(path, max_rows, chunk_rows, on_chunk)?;
        }
    }
    Ok(())
}

#[inline]
pub(crate) fn build_mode_to_u8(mode: QuantizedBuildMode) -> u8 {
    match mode {
        QuantizedBuildMode::Float32GraphThenQuantize => 0,
        QuantizedBuildMode::QuantizedDirect => 1,
    }
}

#[inline]
pub(crate) fn build_mode_from_u8(tag: u8) -> Result<QuantizedBuildMode> {
    match tag {
        0 => Ok(QuantizedBuildMode::Float32GraphThenQuantize),
        1 => Ok(QuantizedBuildMode::QuantizedDirect),
        other => Err(VectorSearchError::CorruptData(format!(
            "Invalid QuantizedBuildMode tag in snapshot: {other}"
        ))),
    }
}

pub(crate) fn write_snapshot_to_path<P, F>(path: P, write_fn: F) -> Result<()>
where
    P: AsRef<Path>,
    F: FnOnce(&mut BufWriter<File>) -> Result<()>,
{
    write_file_atomic(path.as_ref(), write_fn)
}

pub(crate) fn read_snapshot_from_path<P, T, F>(path: P, read_fn: F) -> Result<T>
where
    P: AsRef<Path>,
    F: FnOnce(&mut BufReader<File>) -> Result<T>,
{
    let file = File::open(path.as_ref())?;
    let mut reader = BufReader::with_capacity(IO_BUF_CAPACITY, file);
    read_fn(&mut reader)
}

pub(crate) fn write_index_snapshot<W: Write, F>(
    writer: &mut W,
    magic: &[u8; 8],
    build_mode: QuantizedBuildMode,
    timings: QuantizedBuildTimings,
    graph: &CompactHnswGraph,
    write_vectors: F,
) -> Result<()>
where
    F: FnOnce(&mut W) -> Result<()>,
{
    writer.write_all(magic)?;
    write_u8(writer, build_mode_to_u8(build_mode))?;
    write_f64(writer, timings.calibration_or_train_s)?;
    write_f64(writer, timings.encode_s)?;
    write_f64(writer, timings.graph_build_s)?;
    write_f64(writer, timings.total_s)?;
    graph.write_to(writer)?;
    write_vectors(writer)
}

pub(crate) fn read_index_snapshot<R: Read, V: QuantizedDistanceSource, F>(
    reader: &mut R,
    expected_magic: &[u8; 8],
    label: &str,
    read_vectors: F,
) -> Result<(
    CompactHnswGraph,
    V,
    QuantizedBuildMode,
    QuantizedBuildTimings,
)>
where
    F: FnOnce(&mut R) -> Result<V>,
{
    read_magic(reader, expected_magic, label)?;
    let build_mode = build_mode_from_u8(read_u8(reader)?)?;
    let calibration_or_train_s = read_f64(reader)?;
    let encode_s = read_f64(reader)?;
    let graph_build_s = read_f64(reader)?;
    let total_s = read_f64(reader)?;
    if !calibration_or_train_s.is_finite()
        || !encode_s.is_finite()
        || !graph_build_s.is_finite()
        || !total_s.is_finite()
    {
        return Err(VectorSearchError::CorruptData(format!(
            "Non-finite build timings in {label} snapshot"
        )));
    }
    let graph = CompactHnswGraph::read_from(reader)?;
    let vectors = read_vectors(reader)?;
    if graph.num_vectors() != vectors.len() {
        return Err(VectorSearchError::CorruptData(format!(
            "Snapshot node count mismatch: graph={}, vectors={}",
            graph.num_vectors(),
            vectors.len()
        )));
    }
    if graph.metric() != vectors.metric() {
        return Err(VectorSearchError::CorruptData(format!(
            "Snapshot metric mismatch: graph={}, vectors={}",
            graph.metric(),
            vectors.metric()
        )));
    }
    Ok((
        graph,
        vectors,
        build_mode,
        QuantizedBuildTimings {
            calibration_or_train_s,
            encode_s,
            graph_build_s,
            total_s,
        },
    ))
}

/// Snapshot metadata and codec implemented by quantized vector stores (`Sq8Vectors`, `PqVectors`).
pub trait QuantizedSnapshotCodec: QuantizedDistanceSource + Sized {
    /// 8-byte binary snapshot magic header.
    const SNAPSHOT_MAGIC: &'static [u8; 8];
    /// Human-readable index type label for error diagnostics.
    const INDEX_LABEL: &'static str;

    /// Serializes the quantized vector store payload to `writer`.
    fn write_vectors_to<W: Write>(&self, writer: &mut W) -> Result<()>;

    /// Deserializes and validates the quantized vector store payload from `reader`.
    fn read_vectors_from<R: Read>(reader: &mut R) -> Result<Self>;
}

/// Generic lifetime-free quantized HNSW index shared by [`HnswSq8Index`] and [`HnswPqIndex`].
#[derive(Debug, Clone)]
pub struct QuantizedHnswIndex<V> {
    graph: CompactHnswGraph,
    vectors: V,
    raw_base: Option<Arc<RowMatrix<f32>>>,
    build_mode: QuantizedBuildMode,
    storage_mode: QuantizedStorageMode,
    build_timings: QuantizedBuildTimings,
}

impl<V: QuantizedDistanceSource> QuantizedHnswIndex<V> {
    pub(crate) fn from_parts(
        graph: CompactHnswGraph,
        vectors: V,
        raw_base: Option<Arc<RowMatrix<f32>>>,
        build_mode: QuantizedBuildMode,
        storage_mode: QuantizedStorageMode,
        build_timings: QuantizedBuildTimings,
    ) -> Self {
        Self {
            graph,
            vectors,
            raw_base,
            build_mode,
            storage_mode,
            build_timings,
        }
    }

    /// Drops retained raw `f32` vectors (if any) and transitions storage mode to [`QuantizedStorageMode::QuantizedOnly`].
    #[must_use]
    pub fn into_quantized_only(mut self) -> Self {
        self.raw_base = None;
        self.storage_mode = QuantizedStorageMode::QuantizedOnly;
        self
    }

    /// Attaches shared raw `f32` vectors after validating shape and finiteness, enabling exact rerank.
    pub fn with_raw_base(mut self, raw_base: Arc<RowMatrix<f32>>) -> Result<Self> {
        validate_attached_raw_base(&raw_base, self.num_vectors(), self.dim())?;
        self.raw_base = Some(raw_base);
        self.storage_mode = QuantizedStorageMode::WithExactRerank;
        Ok(self)
    }

    /// Reference to the underlying [`CompactHnswGraph`].
    #[inline]
    #[must_use]
    pub fn graph(&self) -> &CompactHnswGraph {
        &self.graph
    }

    /// Reference to the quantized vector store.
    #[inline]
    #[must_use]
    pub fn vectors(&self) -> &V {
        &self.vectors
    }

    /// Reference to optional retained raw `f32` base vectors (`None` in `QuantizedOnly` mode).
    #[inline]
    #[must_use]
    pub fn raw_base(&self) -> Option<&RowMatrix<f32>> {
        self.raw_base.as_deref()
    }

    /// Graph build precision mode used to construct this index.
    #[inline]
    #[must_use]
    pub fn build_mode(&self) -> QuantizedBuildMode {
        self.build_mode
    }

    /// Current raw-vector storage mode (`QuantizedOnly` or `WithExactRerank`).
    #[inline]
    #[must_use]
    pub fn storage_mode(&self) -> QuantizedStorageMode {
        self.storage_mode
    }

    /// Number of indexed vectors (`N`).
    #[inline]
    #[must_use]
    pub fn num_vectors(&self) -> usize {
        self.graph.num_vectors()
    }

    /// Vector dimensionality (`D`).
    #[inline]
    #[must_use]
    pub fn dim(&self) -> usize {
        self.vectors.dim()
    }

    /// Configured distance metric.
    #[inline]
    #[must_use]
    pub fn metric(&self) -> Metric {
        self.graph.metric()
    }

    /// Maximum layer height in the graph.
    #[inline]
    #[must_use]
    pub fn max_layer(&self) -> usize {
        self.graph.max_layer()
    }

    /// Global entry point node ID, or `None` if empty.
    #[inline]
    #[must_use]
    pub fn entry_point(&self) -> Option<usize> {
        self.graph.entry_point()
    }

    /// Canonical 64-bit FNV-1a graph topology fingerprint matching `HnswIndex::graph_fingerprint()`.
    #[inline]
    #[must_use]
    pub fn graph_fingerprint(&self) -> u64 {
        self.graph.graph_fingerprint()
    }

    /// Executes an untimed warmup query to populate scratch buffer capacities and CPU caches.
    pub fn warmup(
        &self,
        query: &[f32],
        k: usize,
        ef_search: usize,
        scratch: &mut QuantizedSearchScratch<V::QueryState>,
    ) -> Result<()> {
        let _ = self.search_knn_with_scratch(query, k, ef_search, scratch)?;
        Ok(())
    }

    /// Pure quantized top-`k` search reusing `scratch`.
    pub fn search_knn_with_scratch(
        &self,
        query: &[f32],
        k: usize,
        ef_search: usize,
        scratch: &mut QuantizedSearchScratch<V::QueryState>,
    ) -> Result<Vec<Neighbor>> {
        self.graph
            .search_knn_with_scratch(&self.vectors, query, k, ef_search, scratch)
    }

    /// Quantized search with optional exact top-`R` reranking using stored raw vectors (`WithExactRerank`).
    pub fn search_knn_rerank_with_scratch(
        &self,
        query: &[f32],
        k: usize,
        ef_search: usize,
        rerank_top_r: Option<usize>,
        scratch: &mut QuantizedSearchScratch<V::QueryState>,
    ) -> Result<Vec<Neighbor>> {
        let mut out = Vec::with_capacity(k.min(self.num_vectors()));
        self.graph.search_knn_rerank_opt_into_with_scratch(
            &self.vectors,
            self.raw_base.as_deref(),
            query,
            k,
            ef_search,
            rerank_top_r,
            scratch,
            &mut out,
        )?;
        Ok(out)
    }

    /// Quantized search with optional exact top-`R` reranking against a caller-supplied `raw_base`.
    pub fn search_knn_rerank_with_base_scratch(
        &self,
        raw_base: &RowMatrix<f32>,
        query: &[f32],
        k: usize,
        ef_search: usize,
        rerank_top_r: Option<usize>,
        scratch: &mut QuantizedSearchScratch<V::QueryState>,
    ) -> Result<Vec<Neighbor>> {
        self.graph.search_knn_rerank_with_scratch(
            &self.vectors,
            raw_base,
            query,
            k,
            ef_search,
            rerank_top_r,
            scratch,
        )
    }

    /// Batch sequential search returning `Vec<Vec<Neighbor>>`.
    pub fn search_batch_with_scratch(
        &self,
        queries: &RowMatrix<f32>,
        k: usize,
        ef_search: usize,
        rerank_top_r: Option<usize>,
        scratch: &mut QuantizedSearchScratch<V::QueryState>,
    ) -> Result<Vec<Vec<Neighbor>>> {
        self.graph.search_batch_with_scratch(
            &self.vectors,
            self.raw_base.as_deref(),
            queries,
            k,
            ef_search,
            rerank_top_r,
            scratch,
        )
    }

    /// Timed sequential batch search returning `Vec<Vec<Neighbor>>`, per-query latencies, and [`SearchMetrics`].
    pub fn search_batch_timed_with_scratch(
        &self,
        queries: &RowMatrix<f32>,
        k: usize,
        ef_search: usize,
        rerank_top_r: Option<usize>,
        scratch: &mut QuantizedSearchScratch<V::QueryState>,
    ) -> Result<TimedQuantizedSearch> {
        self.graph.search_batch_timed_with_scratch(
            &self.vectors,
            self.raw_base.as_deref(),
            queries,
            k,
            ef_search,
            rerank_top_r,
            scratch,
        )
    }

    /// Timed sequential batch search with caller-supplied `raw_base`.
    pub fn search_batch_with_base_timed_with_scratch(
        &self,
        raw_base: &RowMatrix<f32>,
        queries: &RowMatrix<f32>,
        k: usize,
        ef_search: usize,
        rerank_top_r: Option<usize>,
        scratch: &mut QuantizedSearchScratch<V::QueryState>,
    ) -> Result<TimedQuantizedSearch> {
        self.graph.search_batch_timed_with_scratch(
            &self.vectors,
            Some(raw_base),
            queries,
            k,
            ef_search,
            rerank_top_r,
            scratch,
        )
    }
}

impl<V: QuantizedSnapshotCodec> QuantizedHnswIndex<V> {
    /// Writes a deterministic quantized-only snapshot to a binary stream.
    pub fn write_to<W: Write>(&self, writer: &mut W) -> Result<()> {
        write_index_snapshot(
            writer,
            V::SNAPSHOT_MAGIC,
            self.build_mode,
            self.build_timings,
            &self.graph,
            |w| self.vectors.write_vectors_to(w),
        )
    }

    /// Reads and validates a quantized-only snapshot from a binary stream.
    pub fn read_from<R: Read>(reader: &mut R) -> Result<Self> {
        let (graph, vectors, build_mode, build_timings) = read_index_snapshot(
            reader,
            V::SNAPSHOT_MAGIC,
            V::INDEX_LABEL,
            V::read_vectors_from,
        )?;
        Ok(Self::from_parts(
            graph,
            vectors,
            None,
            build_mode,
            QuantizedStorageMode::QuantizedOnly,
            build_timings,
        ))
    }

    /// Writes a deterministic quantized-only binary snapshot to `path`.
    pub fn write_snapshot<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        write_snapshot_to_path(path, |writer| self.write_to(writer))
    }

    /// Loads a quantized-only binary snapshot from `path` (holding zero raw `f32` vectors).
    pub fn read_snapshot<P: AsRef<Path>>(path: P) -> Result<Self> {
        read_snapshot_from_path(path, Self::read_from)
    }
}
