//! Quantized HNSW mode enums, memory/timing profiles, and unified graph re-exports.
//!
//! [`CompactHnswGraph`] is a type alias for [`crate::hnsw::HnswGraph`], sharing the exact same
//! flat-arena topology, build/search algorithms, and snapshot codec as `f32` [`crate::hnsw::HnswIndex`].

pub use crate::hnsw::graph::{
    results_to_knn_search_result, DistanceSource as QuantizedDistanceSource,
    HnswGraph as CompactHnswGraph, Neighbor, QuantizedSearchScratch, SearchMetrics,
    TimedQuantizedSearch,
};

/// Precision mode used to construct the HNSW graph topology.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QuantizedBuildMode {
    /// Build HNSW on exact `f32` vectors, move topology into [`CompactHnswGraph`], then quantize.
    #[default]
    Float32GraphThenQuantize,
    /// Quantize first and construct HNSW directly on quantized distances.
    QuantizedDirect,
}

impl QuantizedBuildMode {
    /// Canonical lowercase identifier for reports and filenames.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Float32GraphThenQuantize => "f32_graph_then_quantize",
            Self::QuantizedDirect => "quantized_direct",
        }
    }
}

/// Storage policy for retaining vs. dropping raw `f32` base vectors after indexing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QuantizedStorageMode {
    /// Memory-first mode: retain only quantized codes, calibration/codebooks, and compact graph.
    #[default]
    QuantizedOnly,
    /// Accuracy-first mode: retain raw `f32` base vectors alongside the quantized index for exact top-R reranking.
    WithExactRerank,
}

impl QuantizedStorageMode {
    /// Canonical lowercase identifier for reports and filenames.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::QuantizedOnly => "quantized_only",
            Self::WithExactRerank => "with_exact_rerank",
        }
    }
}

/// Phase-level wall-clock timings recorded during quantized index construction.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct QuantizedBuildTimings {
    pub calibration_or_train_s: f64,
    pub encode_s: f64,
    pub graph_build_s: f64,
    pub total_s: f64,
}

/// Steady-state payload memory breakdown for a quantized HNSW index.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct QuantizedMemoryProfile {
    pub num_vectors: usize,
    pub codes_bytes: usize,
    pub calibration_or_codebook_bytes: usize,
    pub aux_vector_bytes: usize,
    pub vector_payload_bytes: usize,
    pub node_meta_bytes: usize,
    pub layer0_edges_bytes: usize,
    pub upper_layers_edges_bytes: usize,
    pub graph_only_bytes: usize,
    pub raw_vectors_retained_bytes: usize,
    pub steady_state_total_bytes: usize,
    pub vector_bytes_per_vector: f64,
    pub graph_only_bytes_per_vector: f64,
    pub steady_state_bytes_per_vector: f64,
}

impl QuantizedMemoryProfile {
    /// Constructs a memory profile from exact byte counts of index components.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn from_parts(
        num_vectors: usize,
        codes_bytes: usize,
        calibration_or_codebook_bytes: usize,
        aux_vector_bytes: usize,
        node_meta_bytes: usize,
        layer0_edges_bytes: usize,
        upper_layers_edges_bytes: usize,
        raw_vectors_retained_bytes: usize,
    ) -> Self {
        let vector_payload_bytes = codes_bytes + calibration_or_codebook_bytes + aux_vector_bytes;
        let graph_only_bytes = node_meta_bytes + layer0_edges_bytes + upper_layers_edges_bytes;
        let steady_state_total_bytes =
            vector_payload_bytes + graph_only_bytes + raw_vectors_retained_bytes;

        let denom = num_vectors as f64;
        let (vector_bytes_per_vector, graph_only_bytes_per_vector, steady_state_bytes_per_vector) =
            if num_vectors == 0 {
                (0.0, 0.0, 0.0)
            } else {
                (
                    vector_payload_bytes as f64 / denom,
                    graph_only_bytes as f64 / denom,
                    steady_state_total_bytes as f64 / denom,
                )
            };

        Self {
            num_vectors,
            codes_bytes,
            calibration_or_codebook_bytes,
            aux_vector_bytes,
            vector_payload_bytes,
            node_meta_bytes,
            layer0_edges_bytes,
            upper_layers_edges_bytes,
            graph_only_bytes,
            raw_vectors_retained_bytes,
            steady_state_total_bytes,
            vector_bytes_per_vector,
            graph_only_bytes_per_vector,
            steady_state_bytes_per_vector,
        }
    }

    /// Steady-state total payload footprint in mebibytes (MiB).
    #[inline]
    #[must_use]
    pub fn steady_state_mb(&self) -> f64 {
        self.steady_state_total_bytes as f64 / (1024.0 * 1024.0)
    }

    /// Quantized vector payload (codes + calibration/codebook + aux) in mebibytes (MiB).
    #[inline]
    #[must_use]
    pub fn vector_payload_mb(&self) -> f64 {
        self.vector_payload_bytes as f64 / (1024.0 * 1024.0)
    }

    /// Graph-only payload in mebibytes (MiB).
    #[inline]
    #[must_use]
    pub fn graph_only_mb(&self) -> f64 {
        self.graph_only_bytes as f64 / (1024.0 * 1024.0)
    }
}
