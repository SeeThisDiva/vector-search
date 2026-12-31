//! Shared helpers for integration tests.

#![allow(dead_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use vector_search::dataset::{read_fvecs, read_ivecs};
use vector_search::distance::Metric;
use vector_search::hnsw::{HnswConfig, HnswIndex};
use vector_search::matrix::RowMatrix;
use vector_search::rng::DeterministicRng;

static TEMP_SEQ: AtomicUsize = AtomicUsize::new(0);

/// RAII temporary directory that is automatically deleted on drop.
pub struct TempTestDir {
    path: PathBuf,
}

impl TempTestDir {
    pub fn new(prefix: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "vs_test_{prefix}_{}_{nanos}_{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp test dir");
        Self { path }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempTestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Minimal `siftsmall` corpus bundle loaded directly from `data/siftsmall/` using core readers.
pub struct SiftsmallData {
    pub base: RowMatrix<f32>,
    pub query: RowMatrix<f32>,
    pub official_ground_truth: Option<RowMatrix<i32>>,
}

/// Loads the authentic `siftsmall` corpus from `data/siftsmall/`, or returns `None` (so the caller
/// can skip) when the gitignored `.fvecs` files are not present, e.g. on a fresh clone or in CI.
pub fn load_siftsmall_or_skip(test_name: &str) -> Option<SiftsmallData> {
    let dir = Path::new("data").join("siftsmall");
    let base_path = dir.join("siftsmall_base.fvecs");
    let query_path = dir.join("siftsmall_query.fvecs");
    let gt_path = dir.join("siftsmall_groundtruth.ivecs");
    if !base_path.is_file() || !query_path.is_file() || !gt_path.is_file() {
        eprintln!("SKIP {test_name}: data/siftsmall/*.fvecs not found (see README to download)");
        return None;
    }
    let base = read_fvecs(&base_path).ok()?;
    let query = read_fvecs(&query_path).ok()?;
    let gt = read_ivecs(&gt_path).ok()?;
    if base.shape() != (10_000, 128) || query.shape() != (100, 128) || gt.shape() != (100, 100) {
        eprintln!("SKIP {test_name}: data/siftsmall/* has unexpected dimensions");
        return None;
    }
    Some(SiftsmallData {
        base,
        query,
        official_ground_truth: Some(gt),
    })
}

/// Builds a deterministic 2D synthetic matrix of `n` vectors.
pub fn make_synthetic_2d_matrix(n: usize) -> RowMatrix<f32> {
    let mut rows = Vec::with_capacity(n);
    for i in 0..n {
        let x = (i as f32) * 1.5;
        let y = ((i * 7) % 31) as f32;
        rows.push(vec![x, y]);
    }
    RowMatrix::from_rows(&rows).unwrap()
}

/// Builds a deterministic HNSW index over a 2D synthetic matrix.
pub fn make_synthetic_2d_index(matrix: &RowMatrix<f32>) -> HnswIndex<'_> {
    let config = HnswConfig {
        m: 16,
        ef_construction: 64,
        seed: 42,
        ..Default::default()
    };
    HnswIndex::build(matrix, Metric::L2Squared, config).unwrap()
}

/// Generates a deterministic random `f32` matrix in `[lo, hi)`.
pub fn make_random_matrix(rows: usize, cols: usize, lo: f64, hi: f64, seed: u64) -> RowMatrix<f32> {
    let mut rng = DeterministicRng::new(seed);
    let mut data = Vec::with_capacity(rows * cols);
    for _ in 0..rows * cols {
        let u = rng.next_f64_open01();
        data.push((lo + u * (hi - lo)) as f32);
    }
    RowMatrix::new(rows, cols, data).unwrap()
}
