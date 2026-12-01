//! Batch 1 audit regression tests covering Critical & High fixes.

#![forbid(unsafe_code)]

use vector_search::dataset::{generate_mode_b_bitset_detailed, generate_synthetic_sift};
use vector_search::distance::Metric;
use vector_search::error::VectorSearchError;
use vector_search::exact_knn::FilteredExactKnn;
use vector_search::filter::{DenseBitset, FilterPredicate, FilteredSearchParams};
use vector_search::hnsw::{FilterStrategy, HnswConfig, HnswIndex, VisitedTracker};
use vector_search::matrix::RowMatrix;
use vector_search::quantized::{pq_adc_distance, pq_sdc_distance, PqConfig, PqTrainer, PqWithSdc};

// ---------------------------------------------------------------------------
// FILT-01 + FILT-04: Strategy 1 post-filter sorts by internal sort key
// ---------------------------------------------------------------------------

#[test]
fn regress_filt01_strategy1_inner_product_ordering_and_overfetch() {
    let n = 20;
    let rows: Vec<Vec<f32>> = (0..n).map(|i| vec![(i + 1) as f32, 0.0]).collect();
    let base = RowMatrix::from_rows(&rows).unwrap();
    let cfg = HnswConfig {
        m: 8,
        ef_construction: 40,
        seed: 42,
        ..Default::default()
    };
    let idx = HnswIndex::build(&base, Metric::InnerProduct, cfg).unwrap();
    let exact = FilteredExactKnn::new(Metric::InnerProduct, base.clone()).unwrap();

    let query = [1.0_f32, 0.0];
    let params = FilteredSearchParams {
        ef_search: 20,
        overfetch_cap: 100,
        overfetch_factor: Some(2.0),
        allow_bruteforce_fallback: false,
        ..Default::default()
    };

    // 100% selectivity
    let all = DenseBitset::ones(n);
    let gt_all = exact.search_filtered(&query, 5, &all).unwrap();
    let s1_all = idx
        .search_knn_filtered(
            &query,
            5,
            &all,
            FilterStrategy::PostFilterOverfetch,
            &params,
        )
        .unwrap();
    assert_eq!(s1_all.results, gt_all);

    // 50% selectivity (even indices)
    let mut evens = DenseBitset::zeros(n);
    for i in (0..n).step_by(2) {
        evens.set_bit(i, true);
    }
    let gt_even = exact.search_filtered(&query, 5, &evens).unwrap();
    let s1_even = idx
        .search_knn_filtered(
            &query,
            5,
            &evens,
            FilterStrategy::PostFilterOverfetch,
            &params,
        )
        .unwrap();
    assert_eq!(s1_even.results, gt_even);
}

#[test]
fn regress_filt04_strategy1_euclidean_tie_break_matches_gt() {
    let v0 = vec![1.0_f32, 1.5 * 2.0_f32.powi(-12)];
    let v1 = vec![1.0_f32, 0.0_f32];
    let base = RowMatrix::from_rows(&[v0, v1]).unwrap();
    let cfg = HnswConfig {
        m: 2,
        ef_construction: 10,
        seed: 42,
        ..Default::default()
    };
    let idx = HnswIndex::build(&base, Metric::Euclidean, cfg).unwrap();
    let exact = FilteredExactKnn::new(Metric::Euclidean, base.clone()).unwrap();
    let pred = DenseBitset::ones(2);
    let params = FilteredSearchParams {
        ef_search: 10,
        overfetch_cap: 10,
        allow_bruteforce_fallback: false,
        ..Default::default()
    };

    let query = [0.0_f32, 0.0];
    let gt = exact.search_filtered(&query, 2, &pred).unwrap();
    let s1 = idx
        .search_knn_filtered(
            &query,
            2,
            &pred,
            FilterStrategy::PostFilterOverfetch,
            &params,
        )
        .unwrap();
    assert_eq!(s1.results, gt);
}

// ---------------------------------------------------------------------------
// KNN-01 + KNN-04: Oversized bitset count_matching & lying predicates
// ---------------------------------------------------------------------------

struct LyingPredicate;

impl FilterPredicate for LyingPredicate {
    fn matches(&self, id: u32) -> bool {
        id == 1
    }

    fn count_matching(&self, _total: usize) -> Option<usize> {
        Some(3)
    }
}

#[test]
fn regress_knn01_oversized_bitset_and_lying_predicate() {
    let base = RowMatrix::from_rows(&[
        vec![0.0_f32, 0.0],
        vec![2.0, 0.0],
        vec![5.0, 0.0],
        vec![10.0, 0.0],
    ])
    .unwrap();
    let engine = FilteredExactKnn::new(Metric::L2Squared, base).unwrap();
    let queries = RowMatrix::from_rows(&[vec![0.0_f32, 0.0], vec![10.0, 0.0]]).unwrap();

    // Oversized bitset with bits set at >= num_base (4): count_matching(4) must only count bits < 4.
    let mut big_bs = DenseBitset::zeros(10);
    big_bs.set_bit(1, true);
    big_bs.set_bit(7, true);
    big_bs.set_bit(9, true);
    assert_eq!(big_bs.count_matching(4), Some(1));
    assert_eq!(big_bs.count_matching(10), Some(3));

    let seq = engine.search_batch(&queries, 5, &big_bs).unwrap();
    let par = engine
        .search_batch_parallel(&queries, 5, &big_bs, 2)
        .unwrap();
    assert_eq!(seq.indices.shape(), (2, 1));
    assert_eq!(seq.indices.as_slice(), &[1, 1]);
    assert_eq!(par.indices.as_slice(), seq.indices.as_slice());
    assert_eq!(par.distances.as_slice(), seq.distances.as_slice());

    // Lying predicate whose count_matching() > actual matches() must return Err on both seq & par.
    let lying_seq = engine.search_batch(&queries, 5, &LyingPredicate);
    let lying_par = engine.search_batch_parallel(&queries, 5, &LyingPredicate, 2);
    assert!(matches!(
        lying_seq,
        Err(VectorSearchError::InvalidArgument(_))
    ));
    assert!(matches!(
        lying_par,
        Err(VectorSearchError::InvalidArgument(_))
    ));
}

// ---------------------------------------------------------------------------
// HNSW-01: Under-filled batch rows padded with (-1, f32::INFINITY)
// ---------------------------------------------------------------------------

#[test]
fn regress_hnsw01_underfilled_batch_rows_padded_consistently() {
    let n = 100;
    let dim = 8;
    let base = RowMatrix::new(n, dim, vec![1.0_f32; n * dim]).unwrap();
    let cfg = HnswConfig {
        m: 8,
        m_max0: Some(16),
        ef_construction: 32,
        seed: 42,
        ..Default::default()
    };
    let mut index = HnswIndex::build(&base, Metric::L2Squared, cfg).unwrap();
    let queries = RowMatrix::new(3, dim, vec![1.0_f32; 3 * dim]).unwrap();

    let k = 50;
    let ef = 100;
    let single = index.search_knn(queries.row(0), k, ef).unwrap();
    assert!(single.len() < k);

    let seq = index.search_batch(&queries, k, ef).unwrap();
    let par1 = index.search_batch_parallel(&queries, k, ef, 1).unwrap();
    let par4 = index.search_batch_parallel(&queries, k, ef, 4).unwrap();

    assert_eq!(seq.indices.shape(), (3, k));
    assert_eq!(par1.indices.as_slice(), seq.indices.as_slice());
    assert_eq!(par4.indices.as_slice(), seq.indices.as_slice());
    assert_eq!(par4.distances.as_slice(), seq.distances.as_slice());

    for q in 0..3 {
        let i_row = seq.indices.row(q);
        let d_row = seq.distances.row(q);
        for c in single.len()..k {
            assert_eq!(i_row[c], -1);
            assert!(d_row[c].is_infinite() && d_row[c].is_sign_positive());
        }
    }
}

// ---------------------------------------------------------------------------
// HNSW-02, HNSW-03, QUANT-05: 0-col matrix, insert validation, u32::MAX limits
// ---------------------------------------------------------------------------

#[test]
fn regress_hnsw02_hnsw03_quant05_config_and_zero_col_validation() {
    // 0-column matrix must fail in insert / build
    let empty_cols = RowMatrix::new(3, 0, vec![]).unwrap();
    let res_zero_col = HnswIndex::build(&empty_cols, Metric::L2Squared, HnswConfig::default());
    assert!(matches!(
        res_zero_col,
        Err(VectorSearchError::InvalidArgument(_))
    ));

    // HnswIndex::new + insert with invalid config (m_max0 < m) must fail with Err, not panic
    let base = RowMatrix::from_rows(&[vec![0.0_f32, 0.0], vec![1.0, 0.0]]).unwrap();
    let bad_cfg = HnswConfig {
        m: 16,
        m_max0: Some(2),
        ef_construction: 50,
        ..Default::default()
    };
    let mut idx = HnswIndex::new(&base, Metric::L2Squared, bad_cfg);
    assert!(matches!(
        idx.insert(0),
        Err(VectorSearchError::InvalidArgument(_))
    ));

    // m_max0 = Some(usize::MAX) must fail HnswConfig::validate()
    let huge_cfg = HnswConfig {
        m: 16,
        m_max0: Some(usize::MAX),
        ef_construction: 50,
        ..Default::default()
    };
    assert!(matches!(
        huge_cfg.validate(),
        Err(VectorSearchError::InvalidArgument(_))
    ));
    let huge_m_cfg = HnswConfig {
        m: usize::MAX,
        ef_construction: usize::MAX,
        ..Default::default()
    };
    assert_eq!(huge_m_cfg.effective_m_max0(), usize::MAX);
    assert!(matches!(
        huge_m_cfg.validate(),
        Err(VectorSearchError::InvalidArgument(_))
    ));
}

// ---------------------------------------------------------------------------
// HNSW-04 + FILT-02: Unclamped ef_search / k capacity overflow
// ---------------------------------------------------------------------------

#[test]
fn regress_hnsw04_filt02_huge_ef_search_does_not_overflow_capacity() {
    let base = RowMatrix::from_rows(&[
        vec![0.0_f32, 0.0],
        vec![1.0, 0.0],
        vec![2.0, 0.0],
        vec![3.0, 0.0],
    ])
    .unwrap();
    let mut index = HnswIndex::build(&base, Metric::L2Squared, HnswConfig::new(2, 4)).unwrap();

    let hits = index.search_knn(&[0.0, 0.0], 2, usize::MAX - 100).unwrap();
    assert_eq!(hits.len(), 2);

    let mut tracker = VisitedTracker::new(4);
    let layer_res = index.search_layer(&[0.0, 0.0], 0, usize::MAX - 100, 0, &mut tracker);
    assert!(!layer_res.is_empty());

    let pred = DenseBitset::ones(4);
    let params = FilteredSearchParams {
        ef_search: (usize::MAX / 3) + 1,
        ..Default::default()
    };
    let s2 = index
        .search_knn_filtered(&[0.0, 0.0], 2, &pred, FilterStrategy::InTraversal, &params)
        .unwrap();
    assert_eq!(s2.results.len(), 2);

    let s3 = index
        .search_knn_filtered(
            &[0.0, 0.0],
            usize::MAX,
            &pred,
            FilterStrategy::PreFilterBruteForce,
            &params,
        )
        .unwrap();
    assert_eq!(s3.results.len(), 4);
}

// ---------------------------------------------------------------------------
// DATA-01 + DATA-02: Shortfall calibration extreme f32 & checked clusters * dim
// ---------------------------------------------------------------------------

#[test]
fn regress_data01_data02_metadata_extreme_f32_and_sift_overflow() {
    let extreme = RowMatrix::new(4, 1, vec![-1e20_f32, -1e20_f32, -1e20_f32, 1e20_f32]).unwrap();
    let bs_extreme = generate_mode_b_bitset_detailed(&extreme, 0.5, 42, 24).bitset;
    assert_eq!(bs_extreme.count_ones(), 2);

    let with_nan = RowMatrix::new(4, 1, vec![0.0_f32, 0.0, 0.0, f32::NAN]).unwrap();
    let bs_nan = generate_mode_b_bitset_detailed(&with_nan, 0.5, 42, 42).bitset;
    assert_eq!(bs_nan.count_ones(), 2);

    let overflow_res = generate_synthetic_sift(1, 1, 2, (usize::MAX / 2) + 1, 42);
    assert!(matches!(
        overflow_res,
        Err(VectorSearchError::InvalidArgument(_))
    ));
}

// ---------------------------------------------------------------------------
// QUANT-02: pq_adc_distance / pq_sdc_distance preserve InnerProduct negatives
// ---------------------------------------------------------------------------

#[test]
fn regress_quant02_pq_adc_and_sdc_preserve_negative_inner_product() {
    let base = RowMatrix::from_rows(&[
        vec![2.0_f32, 3.0, 4.0, 5.0],
        vec![1.0, 1.0, 1.0, 1.0],
        vec![3.0, 2.0, 1.0, 4.0],
        vec![0.5, 1.5, 2.5, 3.5],
    ])
    .unwrap();
    let pq_cfg = PqConfig {
        m_pq: 2,
        k_centroids: 256,
        max_train_vectors: 4,
        max_lloyd_iters: 10,
        seed: 42,
    };
    let cb = PqTrainer::train(&base, &pq_cfg).unwrap();
    let codes = cb.encode_matrix(&base).unwrap();
    let mut adc_table = Vec::new();
    let query = [2.0_f32, 3.0, 4.0, 5.0];
    cb.compute_adc_table(Metric::InnerProduct, &query, &mut adc_table)
        .unwrap();

    let adc_val = pq_adc_distance(&adc_table, &codes[0..2]);
    assert!(adc_val < 0.0, "Expected negative -dot, got {adc_val}");

    let vecs = vector_search::quantized::PqVectors::from_codebook_and_matrix(
        cb,
        &base,
        Metric::InnerProduct,
    )
    .unwrap();
    let sdc_wrap = PqWithSdc::new(vecs);
    let sdc_val = pq_sdc_distance(
        sdc_wrap.sdc_table(),
        sdc_wrap.vectors().code(0),
        sdc_wrap.vectors().code(0),
    );
    assert!(sdc_val < 0.0, "Expected negative -dot SDC, got {sdc_val}");
}
