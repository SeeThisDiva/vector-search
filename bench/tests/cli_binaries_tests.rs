//! CLI subprocess smoke tests for workspace benchmark & utility binaries.

#![forbid(unsafe_code)]

mod common;

use std::fs;
use std::process::Command;

use common::TempTestDir;
use vector_search::dataset::{read_bitset, read_fvecs, read_ivecs};

#[test]
fn test_generate_metadata_cli_subprocess_execution() {
    let tmp = TempTestDir::new("metadata_cli");
    let bin_out = tmp.path().join("cli_test_out.bin");
    let json_out = tmp.path().join("cli_test_out.json");

    // Run CLI executable
    let status = Command::new(env!("CARGO_BIN_EXE_generate-metadata"))
        .args([
            "--mode",
            "correlated",
            "--num-base",
            "500",
            "--selectivity",
            "0.1",
            "--seed",
            "123",
            "--output",
            bin_out.to_str().unwrap(),
            "--json-out",
            json_out.to_str().unwrap(),
        ])
        .status()
        .expect("Failed to execute generate_metadata CLI binary");

    assert!(status.success(), "CLI binary failed with status: {status}");
    assert!(bin_out.exists(), "CLI did not create output bitset binary");
    assert!(json_out.exists(), "CLI did not create output JSON");

    // Verify loaded bitset from CLI
    let loaded_bitset = read_bitset(&bin_out).unwrap();
    assert_eq!(loaded_bitset.len(), 500);
    assert_eq!(loaded_bitset.count_ones(), 50);

    // Verify loaded JSON from CLI
    let json_text = fs::read_to_string(&json_out).unwrap();
    assert!(json_text.contains("\"mode\": \"correlated\""));
    assert!(json_text.contains("\"num_vectors\": 500"));
    assert!(json_text.contains("\"target_popcount\": 50"));
    assert!(json_text.contains("\"actual_popcount\": 50"));
    assert!(json_text.contains("\"git_commit\":"));
    assert!(json_text.contains("\"active_cluster_ids\":"));
}

#[test]
fn test_filtered_exact_knn_cli_subprocess_execution() {
    let tmp = TempTestDir::new("fek_cli_test_out");
    let run_dir = tmp.path();
    let json_file = run_dir.join("report.json");

    let status = Command::new(env!("CARGO_BIN_EXE_filtered-exact-knn"))
        .args([
            "--num-base",
            "500",
            "--num-query",
            "10",
            "--dim",
            "32",
            "--k",
            "5",
            "--selectivity",
            "0.1",
            "--output-dir",
            run_dir.to_str().unwrap(),
            "--json-out",
            json_file.to_str().unwrap(),
        ])
        .status()
        .expect("Failed to execute filtered_exact_knn subprocess");

    assert!(status.success());
    assert!(run_dir.join("groundtruth.ivecs").exists());
    assert!(run_dir.join("groundtruth.fvecs").exists());
    assert!(run_dir.join("filter.bin").exists());
    assert!(run_dir.join("filter.ivecs").exists());
    assert!(json_file.exists());

    let json_text = fs::read_to_string(&json_file).expect("Failed to read report.json");
    assert!(json_text.contains("\"self_verified\": true"));
    assert!(json_text.contains("\"self_recall_at_k\": 1.000000"));
    assert!(json_text.contains("\"effective_k\": 5"));

    // Verify .ivecs and .fvecs can be read back cleanly
    let gt_idx = read_ivecs(run_dir.join("groundtruth.ivecs")).unwrap();
    let gt_dist = read_fvecs(run_dir.join("groundtruth.fvecs")).unwrap();
    assert_eq!(gt_idx.rows(), 10);
    assert_eq!(gt_idx.cols(), 5);
    assert_eq!(gt_dist.rows(), 10);
    assert_eq!(gt_dist.cols(), 5);
}

#[test]
fn test_strategy3_microbenchmark_cli_execution_and_json_validation() {
    let tmp = TempTestDir::new("strategy3_microbench");
    let json_file = tmp.path().join("test_microbench.json");

    let bin_path = env!("CARGO_BIN_EXE_bench-filtered");
    let status = Command::new(bin_path)
        .args([
            "--microbench",
            "--output",
            json_file.to_str().unwrap(),
            "--dim",
            "128",
            "--k",
            "10",
            "--reps",
            "3",
            "--words",
            "10000",
            "--dists",
            "1000",
            "--heap-ops",
            "1000",
        ])
        .status()
        .expect("Failed to execute phase5 binary");

    assert!(
        status.success(),
        "phase5 --microbench must exit successfully"
    );
    assert!(json_file.exists(), "Benchmark report file must be written");

    let content = fs::read_to_string(&json_file).expect("Failed to read microbench JSON");
    assert!(content.contains(r#""benchmark": "cost_microbenchmark""#));
    assert!(content.contains(r#""t_word_ns""#));
    assert!(content.contains(r#""t_dist_ns""#));
    assert!(content.contains(r#""t_heap_ns""#));
    assert!(content.contains(r#""t_cand_ns""#));
    assert!(content.contains(r#""theoretical_model""#));
    assert!(content.contains(r#""predicted_c_brute_ns""#));
}
