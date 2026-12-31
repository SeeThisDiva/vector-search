//! Shared helpers for integration tests.

#![allow(dead_code)]

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::de::{self, Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};
use vector_search::distance::Metric;
use vector_search::hnsw::{HnswConfig, HnswIndex};
use vector_search::matrix::RowMatrix;
use vector_search::rng::DeterministicRng;
use vector_search_bench::dataset::{
    load_or_download_sift, DatasetSource, LoadedDataset, SiftPreset,
};

/// Returns the workspace repository root directory.
pub fn repo_root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("workspace root")
}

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

/// Loads the authentic `siftsmall` corpus from `data/`, or returns `None` (so the caller can
/// skip) when the gitignored `.fvecs` files are not present, e.g. on a fresh clone or in CI.
///
/// The loader silently falls back to synthetic vectors when the cache is missing; tests that
/// assert SIFT-specific shapes or recall must not run against that fallback.
pub fn load_siftsmall_or_skip(test_name: &str) -> Option<LoadedDataset> {
    let loaded =
        load_or_download_sift(SiftPreset::SiftSmall, &repo_root().join("data"), false, 42).ok()?;
    if matches!(loaded.source, DatasetSource::AuthenticSiftSmall { .. }) {
        Some(loaded)
    } else {
        eprintln!("SKIP {test_name}: data/siftsmall/*.fvecs not found (see README to download)");
        None
    }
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

/// Strict JSON AST node for CLI and report verification in integration tests.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    Str(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    pub fn as_object(&self) -> &BTreeMap<String, JsonValue> {
        match self {
            Self::Object(map) => map,
            other => panic!("Expected JSON object, got {other:?}"),
        }
    }

    pub fn as_array(&self) -> &[JsonValue] {
        match self {
            Self::Array(arr) => arr,
            other => panic!("Expected JSON array, got {other:?}"),
        }
    }

    pub fn as_str(&self) -> &str {
        match self {
            Self::Str(s) => s,
            other => panic!("Expected JSON string, got {other:?}"),
        }
    }

    pub fn as_bool(&self) -> bool {
        match self {
            Self::Bool(b) => *b,
            other => panic!("Expected JSON bool, got {other:?}"),
        }
    }

    pub fn as_f64(&self) -> f64 {
        match self {
            Self::Number(n) => *n,
            other => panic!("Expected JSON number, got {other:?}"),
        }
    }

    pub fn as_u64(&self) -> u64 {
        let n = self.as_f64();
        assert!(
            n >= 0.0 && (n - n.round()).abs() < 1e-9,
            "Expected non-negative integer JSON number, got {n}"
        );
        n.round() as u64
    }

    pub fn as_usize(&self) -> usize {
        self.as_u64() as usize
    }

    pub fn get(&self, key: &str) -> &JsonValue {
        self.as_object()
            .get(key)
            .unwrap_or_else(|| panic!("Missing JSON key '{key}'"))
    }
}

struct StrictJson(JsonValue);

impl<'de> Deserialize<'de> for StrictJson {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct StrictJsonVisitor;

        impl<'de> Visitor<'de> for StrictJsonVisitor {
            type Value = JsonValue;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("any valid JSON value without duplicate object keys")
            }

            fn visit_unit<E>(self) -> Result<JsonValue, E> {
                Ok(JsonValue::Null)
            }

            fn visit_bool<E>(self, v: bool) -> Result<JsonValue, E> {
                Ok(JsonValue::Bool(v))
            }

            fn visit_i64<E>(self, v: i64) -> Result<JsonValue, E> {
                Ok(JsonValue::Number(v as f64))
            }

            fn visit_u64<E>(self, v: u64) -> Result<JsonValue, E> {
                Ok(JsonValue::Number(v as f64))
            }

            fn visit_f64<E: de::Error>(self, v: f64) -> Result<JsonValue, E> {
                if !v.is_finite() {
                    return Err(E::custom(format!("Non-finite JSON number '{v}'")));
                }
                Ok(JsonValue::Number(v))
            }

            fn visit_str<E>(self, v: &str) -> Result<JsonValue, E> {
                Ok(JsonValue::Str(v.to_owned()))
            }

            fn visit_string<E>(self, v: String) -> Result<JsonValue, E> {
                Ok(JsonValue::Str(v))
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<JsonValue, A::Error> {
                let mut arr = Vec::new();
                while let Some(StrictJson(elem)) = seq.next_element()? {
                    arr.push(elem);
                }
                Ok(JsonValue::Array(arr))
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<JsonValue, A::Error> {
                let mut out = BTreeMap::new();
                while let Some((k, StrictJson(v))) = map.next_entry::<String, StrictJson>()? {
                    if out.insert(k.clone(), v).is_some() {
                        return Err(de::Error::custom(format!("Duplicate JSON key '{k}'")));
                    }
                }
                Ok(JsonValue::Object(out))
            }
        }

        deserializer.deserialize_any(StrictJsonVisitor).map(Self)
    }
}

/// Parses a JSON string strictly via `serde_json` (rejecting duplicate object keys and trailing bytes).
pub fn parse_json_strict(raw: &str) -> JsonValue {
    serde_json::from_str::<StrictJson>(raw)
        .unwrap_or_else(|e| panic!("Invalid JSON: {e}"))
        .0
}

/// Reads and strictly parses a JSON file from disk.
pub fn read_json_file(path: &Path) -> JsonValue {
    let text = fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("Failed reading JSON '{}': {e}", path.display()));
    parse_json_strict(&text)
}
