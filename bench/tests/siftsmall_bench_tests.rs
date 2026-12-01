//! HNSW 10k benchmark pipeline integration tests.

use vector_search::distance::Metric;
use vector_search_bench::core_bench::{
    run_phase2_benchmark, HnswEfEvaluation, Phase1DatasetMode, Phase2Config,
};

#[test]
fn test_hnsw_10k_synthetic_monotonic_recall_and_speedup() {
    let config = Phase2Config {
        dataset_mode: Phase1DatasetMode::Synthetic {
            num_base: 10_000,
            num_query: 100,
            dim: 128,
            num_clusters: 16,
        },
        k: 10,
        seed: 42,
        metric: Metric::L2Squared,
        m: 16,
        m_max0: Some(32),
        ef_construction: 100,
        ef_search_list: vec![10, 50, 100, 200],
        allow_download: false,
        save_files: false,
        max_queries: None,
        run_repro_check: true,
        ..Default::default()
    };

    let report = run_phase2_benchmark(&config).expect("Phase 2 benchmark must succeed");

    assert!(
        report.monotonic_scaling_verified,
        "Recall@10 failed monotonic scaling across efSearch"
    );

    let eval_map: std::collections::HashMap<usize, &HnswEfEvaluation> = report
        .ef_evaluations
        .iter()
        .map(|e| (e.ef_search, e))
        .collect();

    assert!(
        eval_map[&10].recall_at_k >= 0.70,
        "Recall at ef=10 below floor 0.70"
    );
    assert!(
        eval_map[&50].recall_at_k >= 0.88,
        "Recall at ef=50 below floor 0.88"
    );
    assert!(
        eval_map[&100].recall_at_k >= 0.94,
        "Recall at ef=100 below floor 0.94"
    );
    assert!(
        eval_map[&200].recall_at_k >= 0.97,
        "Recall at ef=200 below floor 0.97"
    );

    assert!(
        eval_map[&50].speedup_vs_exact >= 2.0,
        "Speedup at ef=50 was {:.2}x, expected >= 2.0x",
        eval_map[&50].speedup_vs_exact
    );

    assert!(
        report.reproducibility_verified,
        "Bit-exact reproducibility failed on identical seeds"
    );
}
