//! Benchmark harnesses, hardware/provenance detection, parameter sweeps,
//! filtered/quantized evaluation matrices, and comparison CLI utilities for [`vector_search`].

#![forbid(unsafe_code)]

pub mod cli_util;
pub mod core_bench;
pub mod dataset;
pub mod filtered_bench;
pub mod hardware;
pub mod json_util;
pub mod quant_bench;
pub mod sweep;
