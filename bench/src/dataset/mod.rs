//! SIFT preset and custom `.fvecs` / `.ivecs` benchmark dataset loaders.
//!
//! Includes optional `curl` / `tar` mirror fetching so the core `vector-search` library
//! stays free of subprocess networking logic.

#![forbid(unsafe_code)]

pub mod sift;

pub use sift::{
    load_custom_dataset, load_custom_dataset_with_options, load_or_download_sift,
    load_or_download_sift_with_options, DatasetSource, LoadedDataset, SiftPreset,
};
