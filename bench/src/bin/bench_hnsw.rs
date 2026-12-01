//! HNSW Scaling & Baseline CLI Runner (`siftsmall` 10k / `sift1m` 1M).

#![forbid(unsafe_code)]

use std::env;
use std::process::ExitCode;

use vector_search::error::{Result, VectorSearchError};
use vector_search_bench::core_bench::{run_phase2_cli, run_phase3_cli};

fn main() -> ExitCode {
    match try_main() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("[ERROR] {err}");
            ExitCode::FAILURE
        }
    }
}

fn try_main() -> Result<()> {
    let raw_args: Vec<String> = env::args().skip(1).collect();
    let mut preset = String::from("sift1m");
    let mut forwarded = Vec::with_capacity(raw_args.len());
    let mut i = 0;
    while i < raw_args.len() {
        if raw_args[i] == "--preset" {
            if i + 1 >= raw_args.len() {
                return Err(VectorSearchError::InvalidArgument(
                    "Missing value for --preset (expected 'siftsmall' or 'sift1m')".to_string(),
                ));
            }
            preset = raw_args[i + 1].trim().to_ascii_lowercase();
            i += 2;
        } else {
            forwarded.push(raw_args[i].clone());
            i += 1;
        }
    }
    match preset.as_str() {
        "siftsmall" => run_phase2_cli(&forwarded),
        "sift1m" => run_phase3_cli(&forwarded),
        other => Err(VectorSearchError::InvalidArgument(format!(
            "Invalid --preset '{other}': expected 'sift1m' or 'siftsmall'"
        ))),
    }
}
