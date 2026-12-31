//! End-to-end exact-KNN baseline benchmark pipeline & hardware detection tests.

mod common;

use common::TempTestDir;
use vector_search::distance::Metric;
use vector_search_bench::core_bench::{run_phase1_benchmark, Phase1Config, Phase1DatasetMode};
use vector_search_bench::dataset::load_custom_dataset;
use vector_search_bench::hardware::detect_hardware;

#[test]
fn test_benchmark_pipeline_and_hardware_detection() {
    let hw = detect_hardware();
    assert!(!hw.cpu_model.is_empty());
    assert!(hw.logical_cores >= 1);
    assert!(!hw.summary_line().is_empty());

    let tmp = TempTestDir::new("bench_e2e");
    let config = Phase1Config {
        dataset_mode: Phase1DatasetMode::Synthetic {
            num_base: 400,
            num_query: 20,
            dim: 32,
            num_clusters: 4,
        },
        data_cache_dir: tmp.path().to_path_buf(),
        output_dir: tmp.path().to_path_buf(),
        k: 10,
        seed: 42,
        metric: Metric::L2Squared,
        allow_download: false,
        save_files: true,
        max_queries: None,
    };

    let report = run_phase1_benchmark(&config).unwrap();
    assert_eq!(report.num_base, 400);
    assert_eq!(report.num_query, 20);
    assert_eq!(report.dim, 32);
    assert_eq!(report.self_recall_at_k, 1.0);
    assert!(report.self_verified);
    assert!(report.latency.qps > 0.0);

    let json = report.to_json_string();
    assert!(json.contains("\"self_verified\": true"));
    assert!(json.contains("\"Recall@10\": 1.000000"));

    // Verify saved artifacts reload cleanly via load_custom_dataset
    let custom = load_custom_dataset(
        report.artifacts.base_fvecs.as_deref().unwrap(),
        report.artifacts.query_fvecs.as_deref().unwrap(),
        report.artifacts.groundtruth_ivecs.as_deref(),
    )
    .unwrap();
    assert_eq!(custom.base.shape(), (400, 32));
    assert_eq!(custom.query.shape(), (20, 32));
    assert_eq!(custom.official_ground_truth.unwrap().shape(), (20, 10));
}
