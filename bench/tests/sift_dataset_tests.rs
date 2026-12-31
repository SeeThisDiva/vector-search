//! Offline SIFT fallback and cached authentic corpus loading tests.

mod common;

use common::TempTestDir;
use vector_search::dataset::{write_fvecs, write_ivecs};
use vector_search::matrix::RowMatrix;
use vector_search_bench::dataset::{load_or_download_sift, DatasetSource, SiftPreset};

#[test]
fn test_sift_offline_fallback_and_cached_loading() {
    let tmp = TempTestDir::new("sift_fallback");

    // 1. Offline mode on empty cache -> deterministic SyntheticFallback (10,000 x 128, 100 x 128)
    let fallback = load_or_download_sift(SiftPreset::SiftSmall, tmp.path(), false, 42).unwrap();
    assert_eq!(fallback.base.shape(), (10_000, 128));
    assert_eq!(fallback.query.shape(), (100, 128));
    assert!(fallback.official_ground_truth.is_none());
    assert!(matches!(
        fallback.source,
        DatasetSource::SyntheticFallback {
            preset: SiftPreset::SiftSmall,
            seed: 42,
            ..
        }
    ));

    // 2. Populate valid siftsmall cache layout and verify offline cache hit
    let siftsmall_dir = tmp.path().join("siftsmall");
    write_fvecs(siftsmall_dir.join("siftsmall_base.fvecs"), &fallback.base).unwrap();
    write_fvecs(siftsmall_dir.join("siftsmall_query.fvecs"), &fallback.query).unwrap();
    let dummy_gt = RowMatrix::new(100, 100, vec![0_i32; 10_000]).unwrap();
    write_ivecs(siftsmall_dir.join("siftsmall_groundtruth.ivecs"), &dummy_gt).unwrap();

    let cached = load_or_download_sift(SiftPreset::SiftSmall, tmp.path(), false, 42).unwrap();
    assert!(cached.source.is_authentic_sift());
    assert!(cached.official_ground_truth.is_some());
}
