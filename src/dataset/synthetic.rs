//! Deterministic synthetic clustered Gaussian SIFT-like vector generator.

use crate::error::{Result, VectorSearchError};
use crate::matrix::RowMatrix;
use crate::rng::DeterministicRng;

/// Generates deterministic clustered Gaussian SIFT-like `f32` base and query vectors.
///
/// Models realistic multi-cluster descriptor manifolds:
/// 1. `num_clusters` centroids normalized onto the unit hypersphere and scaled by $\sqrt{D} \cdot 10$.
/// 2. `num_base` vectors sampled around assigned cluster centroids ($\sigma = 0.15 \cdot \text{scale}$).
/// 3. `num_query` vectors: 85% sampled near cluster centroids, 15% sampled across wider global spread.
pub fn generate_synthetic_sift(
    num_base: usize,
    num_query: usize,
    dim: usize,
    num_clusters: usize,
    seed: u64,
) -> Result<(RowMatrix<f32>, RowMatrix<f32>)> {
    if num_base == 0 {
        return Err(VectorSearchError::InvalidArgument(
            "num_base must be positive (> 0)".to_string(),
        ));
    }
    if num_query == 0 {
        return Err(VectorSearchError::InvalidArgument(
            "num_query must be positive (> 0)".to_string(),
        ));
    }
    if dim == 0 {
        return Err(VectorSearchError::InvalidArgument(
            "dim must be positive (> 0)".to_string(),
        ));
    }

    let clusters = num_clusters.max(1);
    let mut rng = DeterministicRng::new(seed);
    let scale_factor = (dim as f64).sqrt() * 10.0;
    let cluster_std = scale_factor * 0.15;

    // 1. Cluster centroids on scaled hypersphere
    let centroid_elems = clusters.checked_mul(dim).ok_or_else(|| {
        VectorSearchError::InvalidArgument("num_clusters * dim overflows usize".to_string())
    })?;
    let mut centroids = vec![0.0_f32; centroid_elems];
    for c in 0..clusters {
        let start = c * dim;
        let slice = &mut centroids[start..start + dim];
        let mut norm_sq = 0.0_f64;
        for val in slice.iter_mut() {
            let sample = rng.next_standard_normal_f64();
            *val = sample as f32;
            norm_sq += sample * sample;
        }
        let norm = if norm_sq > 0.0 { norm_sq.sqrt() } else { 1.0 };
        let factor = (scale_factor / norm) as f32;
        for val in slice.iter_mut() {
            *val *= factor;
        }
    }

    // 2. Base vectors clustered around centroids
    let base_len = num_base.checked_mul(dim).ok_or_else(|| {
        VectorSearchError::InvalidArgument("num_base * dim overflows usize".to_string())
    })?;
    let mut base_data = Vec::with_capacity(base_len);
    for _ in 0..num_base {
        let cid = rng.next_usize(clusters);
        let centroid = &centroids[cid * dim..(cid + 1) * dim];
        for &c_val in centroid {
            let noise = rng.next_normal_f32(0.0, cluster_std);
            base_data.push(c_val + noise);
        }
    }

    // 3. Query vectors (85% near-cluster, 15% wide-spread)
    let query_len = num_query.checked_mul(dim).ok_or_else(|| {
        VectorSearchError::InvalidArgument("num_query * dim overflows usize".to_string())
    })?;
    let mut query_data = Vec::with_capacity(query_len);
    let num_near = ((num_query as f64) * 0.85) as usize;
    let num_wide = num_query - num_near;

    for _ in 0..num_near {
        let cid = rng.next_usize(clusters);
        let centroid = &centroids[cid * dim..(cid + 1) * dim];
        for &c_val in centroid {
            let noise = rng.next_normal_f32(0.0, cluster_std * 0.8);
            query_data.push(c_val + noise);
        }
    }

    for _ in 0..num_wide {
        for _ in 0..dim {
            query_data.push(rng.next_normal_f32(0.0, scale_factor));
        }
    }

    let base = RowMatrix::new(num_base, dim, base_data)?;
    let query = RowMatrix::new(num_query, dim, query_data)?;
    Ok((base, query))
}
