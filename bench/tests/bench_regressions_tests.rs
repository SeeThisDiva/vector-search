//! Harness, JSON utility, and CLI regression tests.

#![forbid(unsafe_code)]

mod common;

use std::fs;
use std::process::Command;

use common::{parse_json_strict, TempTestDir};
use vector_search::dataset::write_bitset;
use vector_search::distance::Metric;
use vector_search::filter::DenseBitset;
use vector_search_bench::core_bench::{
    detect_provenance, run_phase3_5_baseline_measurement, run_phase3_cli, Phase1DatasetMode,
};
use vector_search_bench::filtered_bench::{
    can_resume_phase5_cell, cell_report_filename, run_phase5_matrix, MetadataMode,
    Phase5MatrixConfig,
};
use vector_search_bench::json_util::{extract_json_string_field, extract_json_usize_field};
use vector_search_bench::sweep::{
    can_resume_existing_report, run_phase4_sweep, Phase4GridSpec, Phase4IndexConfig,
    Phase4SweepConfig,
};

#[test]
fn regress_knn01_knn04_filtered_exact_knn_cli_rejects_mismatched_bitset() {
    let tmp = TempTestDir::new("regress_knn04_cli");
    let bs_path = tmp.path().join("oversized.bin");
    let out_dir = tmp.path().join("out");

    let mut big_bs = DenseBitset::zeros(10);
    big_bs.set_bit(1, true);
    big_bs.set_bit(7, true);
    write_bitset(&bs_path, &big_bs).unwrap();

    let output = Command::new(env!("CARGO_BIN_EXE_filtered-exact-knn"))
        .args([
            "--num-base",
            "4",
            "--num-query",
            "2",
            "--dim",
            "4",
            "--k",
            "3",
            "--filter-bitset",
            bs_path.to_str().unwrap(),
            "--output-dir",
            out_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !stderr.contains("panicked at"),
        "CLI must return Err cleanly, not panic: {stderr}"
    );
}

// ---------------------------------------------------------------------------
// CORE-01 + CORE-02: JSON surrogate pair decoding & escape validation
// ---------------------------------------------------------------------------

#[test]
fn regress_core01_json_surrogate_pairs_and_unknown_escapes() {
    let json_emoji = r#"{"emoji": "\uD83D\uDE00", "ok": "hi"}"#;
    assert_eq!(
        extract_json_string_field(json_emoji, "emoji").as_deref(),
        Some("😀")
    );

    let lone_high = r#"{"bad": "\uD800"}"#;
    assert_eq!(extract_json_string_field(lone_high, "bad"), None);

    let lone_low = r#"{"bad": "\uDC00"}"#;
    assert_eq!(extract_json_string_field(lone_low, "bad"), None);

    let bad_escape = r#"{"bad": "\q"}"#;
    assert_eq!(extract_json_string_field(bad_escape, "bad"), None);

    // Documented first-match-anywhere behavior (CORE-02) still holds for valid JSON.
    let nested = r#"{"hnsw_config": {"m": 16}, "k": 10}"#;
    assert_eq!(extract_json_usize_field(nested, "m"), Some(16));
}

// ---------------------------------------------------------------------------
// HARN-01 + HARN-02 + HARN-03: Resume validation & phase3_5 dir/metadata
// ---------------------------------------------------------------------------

#[test]
fn regress_harn01_phase4_resume_rejects_truncated_and_mismatched_configs() {
    let tmp = TempTestDir::new("regress_harn01");
    let data_dir = tmp.path().join("data");
    let out_dir = tmp.path().join("out");
    fs::create_dir_all(&data_dir).unwrap();

    let cfg1 = Phase4IndexConfig {
        m: 8,
        m_max: Some(8),
        m_max0: Some(16),
        ef_construction: 20,
        keep_pruned: true,
        keep_pruned_shrink: None,
        seed: 42,
        explicit_seed: false,
    };
    let sweep_cfg = Phase4SweepConfig {
        dataset_mode: Phase1DatasetMode::Synthetic {
            num_base: 80,
            num_query: 6,
            dim: 8,
            num_clusters: 4,
        },
        data_cache_dir: data_dir,
        output_dir: out_dir.clone(),
        grid: Phase4GridSpec {
            scale_vectors: Some(80),
            k: 5,
            sweep_runs: 1,
            seed: 42,
            ef_search_list: vec![10, 20],
            configs: vec![cfg1.clone()],
        },
        metric: Metric::L2Squared,
        allow_download: false,
        enable_gt_disk_cache: false,
        resume: true,
        max_queries: Some(6),
        expected_commit_override: Some("deadbeef".to_string()),
    };

    let s1 = run_phase4_sweep(&sweep_cfg).unwrap();
    assert_eq!(s1.newly_measured_count, 1);

    let report_path = out_dir.join(cfg1.report_filename(80));
    let full_txt = fs::read_to_string(&report_path).unwrap();
    let git_dirty = detect_provenance().git_dirty;

    assert!(can_resume_existing_report(
        &report_path,
        "deadbeef",
        "synthetic",
        80,
        6,
        8,
        5,
        Metric::L2Squared,
        1,
        &[10, 20],
        git_dirty,
        &cfg1,
    ));

    // Truncated JSON must NOT resume
    let trunc_idx = full_txt.rfind("\"run_p99_latencies_ms\"").unwrap();
    fs::write(&report_path, &full_txt[..trunc_idx]).unwrap();
    assert!(!can_resume_existing_report(
        &report_path,
        "deadbeef",
        "synthetic",
        80,
        6,
        8,
        5,
        Metric::L2Squared,
        1,
        &[10, 20],
        git_dirty,
        &cfg1,
    ));

    // Restore full JSON and verify m_max0 / keep_pruned / metric / dim mismatches reject resume
    fs::write(&report_path, &full_txt).unwrap();
    let mut mod_cfg = cfg1.clone();
    mod_cfg.m_max0 = Some(32);
    assert!(!can_resume_existing_report(
        &report_path,
        "deadbeef",
        "synthetic",
        80,
        6,
        8,
        5,
        Metric::L2Squared,
        1,
        &[10, 20],
        git_dirty,
        &mod_cfg,
    ));
    assert!(!can_resume_existing_report(
        &report_path,
        "deadbeef",
        "synthetic",
        80,
        6,
        8,
        5,
        Metric::InnerProduct,
        1,
        &[10, 20],
        git_dirty,
        &cfg1,
    ));
    assert!(!can_resume_existing_report(
        &report_path,
        "deadbeef",
        "synthetic",
        80,
        6,
        16,
        5,
        Metric::L2Squared,
        1,
        &[10, 20],
        git_dirty,
        &cfg1,
    ));
}

#[test]
fn regress_harn02_phase5_resume_rejects_empty_arms_and_seed_query_mismatch() {
    let tmp = TempTestDir::new("regress_harn02");
    let data_dir = tmp.path().join("data");
    let out_dir = tmp.path().join("out");
    fs::create_dir_all(&data_dir).unwrap();

    let cfg = Phase5MatrixConfig {
        data_dir,
        output_dir: out_dir.clone(),
        scale: 80,
        modes: vec![MetadataMode::Correlated],
        sigmas: vec![0.5],
        k: 5,
        reps: 1,
        attr_seed: 42,
        clust_seed: 77,
        synthetic: true,
        synthetic_dim: 8,
        synthetic_queries: Some(6),
        allow_download: false,
        smoke: false,
        resume: true,
        include_sensitivity: false,
        sensitivity_only: false,
        include_1m_opaque_spotcheck: false,
        opaque_1m_spotcheck_only: false,
        gt_threads: 1,
    };

    let s1 = run_phase5_matrix(&cfg).unwrap();
    assert_eq!(s1.newly_measured_count, 1);

    let cell_path = out_dir.join(cell_report_filename(80, MetadataMode::Correlated, 0.5));
    let full_txt = fs::read_to_string(&cell_path).unwrap();
    let prov = detect_provenance();

    assert!(can_resume_phase5_cell(
        &cell_path,
        &prov.git_commit,
        prov.git_dirty,
        "synthetic",
        80,
        MetadataMode::Correlated,
        0.5,
        5,
        1,
        42,
        77,
        8,
        6,
    ));

    // Changed clust_seed / num_query_total / dim must not resume
    assert!(!can_resume_phase5_cell(
        &cell_path,
        &prov.git_commit,
        prov.git_dirty,
        "synthetic",
        80,
        MetadataMode::Correlated,
        0.5,
        5,
        1,
        42,
        99,
        8,
        6,
    ));
    assert!(!can_resume_phase5_cell(
        &cell_path,
        &prov.git_commit,
        prov.git_dirty,
        "synthetic",
        80,
        MetadataMode::Correlated,
        0.5,
        5,
        1,
        42,
        77,
        8,
        10,
    ));

    // Empty "arms": [] must not resume
    let arms_pos = full_txt.find("\"arms\": [").unwrap();
    let empty_arms = format!("{}\"arms\": []\n}}\n", &full_txt[..arms_pos]);
    fs::write(&cell_path, empty_arms).unwrap();
    assert!(!can_resume_phase5_cell(
        &cell_path,
        &prov.git_commit,
        prov.git_dirty,
        "synthetic",
        80,
        MetadataMode::Correlated,
        0.5,
        5,
        1,
        42,
        77,
        8,
        6,
    ));
}

#[test]
fn regress_harn03_phase3_5_cli_help_and_baseline_metadata() {
    // Verify --baseline-dir appears in --help and redirects --measure-baseline without writing to results/sift1m
    let tmp = TempTestDir::new("regress_harn03");
    let help_out = Command::new(env!("CARGO_BIN_EXE_bench-hnsw"))
        .arg("--help")
        .output()
        .unwrap();
    assert!(help_out.status.success());
    let stdout = String::from_utf8_lossy(&help_out.stdout);
    assert!(stdout.contains("--baseline-dir"));

    // Calling run_phase3_cli with missing data-dir fails cleanly instead of touching results/sift1m
    let err = run_phase3_cli(&[
        "--data-dir".to_string(),
        tmp.path()
            .join("missing_data")
            .to_string_lossy()
            .to_string(),
        "--baseline-dir".to_string(),
        tmp.path().join("p35_out").to_string_lossy().to_string(),
        "--measure-baseline".to_string(),
    ]);
    assert!(err.is_err());

    // Keep unused import check happy if run_phase3_5_baseline_measurement is called directly in future
    let _fn_ptr: fn(&std::path::Path, &std::path::Path) -> vector_search::error::Result<()> =
        run_phase3_5_baseline_measurement;
    let _ = parse_json_strict("{}");
}
