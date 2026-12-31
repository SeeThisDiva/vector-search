//! JSON serialization, file writing, and `serde_json`-backed extraction utilities.
//!
//! Internal support module shared across benchmark runners and CLI binaries.

#![forbid(unsafe_code)]

use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::str::FromStr;

use serde_json::Value;
use vector_search::error::Result;

/// Escapes a string for JSON string literal emission.
#[must_use]
pub fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

/// Formats an optional file path as a JSON string literal or `null`.
#[must_use]
pub fn opt_path_json(path: Option<&Path>) -> String {
    match path {
        Some(p) => format!("\"{}\"", escape_json(&p.display().to_string())),
        None => "null".to_string(),
    }
}

/// Appends a JSON array of `f64` values formatted with `decimals` fractional digits.
pub fn push_f64_array_prec(out: &mut String, values: &[f64], decimals: usize) {
    out.push('[');
    for (idx, &v) in values.iter().enumerate() {
        if idx > 0 {
            out.push_str(", ");
        }
        if v.is_finite() {
            let _ = write!(out, "{v:.decimals$}");
        } else {
            out.push_str("null");
        }
    }
    out.push(']');
}

/// Appends a JSON array of `f64` values formatted with 6 fractional digits.
pub fn push_f64_array(out: &mut String, values: &[f64]) {
    push_f64_array_prec(out, values, 6);
}

/// Formats an optional `f64` as a JSON number with `decimals` fractional digits or `null`.
#[must_use]
pub fn opt_f64_json_prec(v: Option<f64>, decimals: usize) -> String {
    match v {
        Some(val) if val.is_finite() => format!("{val:.decimals$}"),
        _ => "null".to_string(),
    }
}

/// Formats an optional `f64` as a JSON number with 6 fractional digits or `null`.
#[must_use]
pub fn opt_f64_json(v: Option<f64>) -> String {
    opt_f64_json_prec(v, 6)
}

/// Ensures the parent directory of `path` exists when non-empty.
pub fn ensure_parent_dir(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    Ok(())
}

/// Creates parent directories if needed and writes `contents` to `path`.
pub fn write_file_with_parents(path: &Path, contents: impl AsRef<[u8]>) -> Result<()> {
    ensure_parent_dir(path)?;
    fs::write(path, contents)?;
    Ok(())
}

/// Looks up a nested JSON value strictly along `path` without falling back to other scopes.
#[must_use]
pub fn extract_json_path<'a>(mut value: &'a Value, path: &[&str]) -> Option<&'a Value> {
    for &segment in path {
        value = value.as_object()?.get(segment)?;
    }
    Some(value)
}

/// Finds `key` in `value`, preferring direct object keys at the current level before recursing
/// into nested objects and arrays (preserving compatibility for callers that query nested fields
/// such as `"m"` or `"graph_fingerprint"` by leaf name).
fn find_key_value<'a>(value: &'a Value, key: &str) -> Option<&'a Value> {
    match value {
        Value::Object(map) => {
            if let Some(direct) = map.get(key) {
                return Some(direct);
            }
            for child in map.values() {
                if let Some(found) = find_key_value(child, key) {
                    return Some(found);
                }
            }
            None
        }
        Value::Array(items) => {
            for item in items {
                if let Some(found) = find_key_value(item, key) {
                    return Some(found);
                }
            }
            None
        }
        _ => None,
    }
}

fn parse_and_find(content: &str, key: &str) -> Option<Value> {
    let root: Value = serde_json::from_str(content).ok()?;
    find_key_value(&root, key).cloned()
}

/// Extracts a string field `"key": "..."` from valid JSON `content`, returning `None`
/// if invalid, missing, `null`, or non-string.
#[must_use]
pub fn extract_json_string_field(content: &str, key: &str) -> Option<String> {
    parse_and_find(content, key)?.as_str().map(str::to_owned)
}

/// Extracts a finite `f64` field (including negative and scientific notation) from `content`.
#[must_use]
pub fn extract_json_f64_field(content: &str, key: &str) -> Option<f64> {
    parse_and_find(content, key)?
        .as_f64()
        .filter(|v| v.is_finite())
}

/// Extracts a `u64` field from `content`, returning `None` if missing, `null`, or non-integer.
#[must_use]
pub fn extract_json_u64_field(content: &str, key: &str) -> Option<u64> {
    parse_and_find(content, key)?.as_u64()
}

/// Extracts a `usize` field from `content`, returning `None` if missing, `null`, or non-integer.
#[must_use]
pub fn extract_json_usize_field(content: &str, key: &str) -> Option<usize> {
    let n = extract_json_u64_field(content, key)?;
    usize::try_from(n).ok()
}

/// Extracts a boolean field (`true` / `false`) from `content`.
#[must_use]
pub fn extract_json_bool_field(content: &str, key: &str) -> Option<bool> {
    parse_and_find(content, key)?.as_bool()
}

/// Advances from the opening `"` byte at `start` to the byte index immediately after the closing `"`.
fn skip_json_string(bytes: &[u8], start: usize) -> Option<usize> {
    let mut i = start + 1;
    let mut escape = false;
    while i < bytes.len() {
        let b = bytes[i];
        if escape {
            escape = false;
        } else if b == b'\\' {
            escape = true;
        } else if b == b'"' {
            return Some(i + 1);
        }
        i += 1;
    }
    None
}

/// Extracts the inner slice `[...]` for an array field `"key": [...]` from RFC 8259-validated
/// JSON `content`.
#[must_use]
pub fn extract_json_array_slice<'a>(content: &'a str, key: &str) -> Option<&'a str> {
    let root: Value = serde_json::from_str(content).ok()?;
    if !find_key_value(&root, key).is_some_and(Value::is_array) {
        return None;
    }

    let bytes = content.as_bytes();
    let mut i = 0_usize;
    while i < bytes.len() {
        if bytes[i] != b'"' {
            i += 1;
            continue;
        }
        let end = skip_json_string(bytes, i)?;
        let decoded = serde_json::from_str::<String>(&content[i..end]).ok()?;
        let mut cursor = end;
        while cursor < bytes.len() && bytes[cursor].is_ascii_whitespace() {
            cursor += 1;
        }
        if cursor < bytes.len() && bytes[cursor] == b':' && decoded == key {
            let rest = content[cursor + 1..].trim_start();
            if rest.starts_with('[') {
                let rbytes = rest.as_bytes();
                let mut depth = 0_usize;
                let mut j = 0_usize;
                while j < rbytes.len() {
                    match rbytes[j] {
                        b'"' => j = skip_json_string(rbytes, j)?,
                        b'[' => {
                            depth += 1;
                            j += 1;
                        }
                        b']' => {
                            depth = depth.saturating_sub(1);
                            if depth == 0 {
                                return Some(&rest[1..j]);
                            }
                            j += 1;
                        }
                        _ => j += 1,
                    }
                }
                return None;
            }
        }
        i = end;
    }
    None
}

/// Splits a JSON array body slice into its top-level `{ ... }` object slices, respecting
/// nested objects and escaped string literals.
#[must_use]
pub fn split_top_level_json_objects(slice: &str) -> Vec<&str> {
    let bytes = slice.as_bytes();
    let mut objs = Vec::new();
    let mut depth = 0_usize;
    let mut obj_start: Option<usize> = None;
    let mut i = 0_usize;

    while i < bytes.len() {
        match bytes[i] {
            b'"' => match skip_json_string(bytes, i) {
                Some(end) => i = end,
                None => break,
            },
            b'{' => {
                if depth == 0 {
                    obj_start = Some(i);
                }
                depth += 1;
                i += 1;
            }
            b'}' if depth > 0 => {
                depth -= 1;
                if depth == 0 {
                    if let Some(start) = obj_start.take() {
                        objs.push(&slice[start..=i]);
                    }
                }
                i += 1;
            }
            _ => i += 1,
        }
    }
    objs
}

/// Parses a comma-separated list of numbers from either a bracketed slice (`"[1, 2, 3]"` or
/// `"\"key\": [1, 2, 3]"`) or an unwrapped comma-separated array body (`"1, 2, 3"`).
#[must_use]
pub fn parse_number_list<T: FromStr>(slice: &str) -> Vec<T> {
    let body = if let Some(start) = slice.find('[') {
        let after = &slice[start + 1..];
        let Some(end) = after.find(']') else {
            return Vec::new();
        };
        &after[..end]
    } else {
        slice
    };
    body.split(',')
        .filter_map(|s| s.trim().parse::<T>().ok())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_escape_and_formatting_helpers() {
        assert_eq!(escape_json("a\"b\\c\n\t\x01"), "a\\\"b\\\\c\\n\\t\\u0001");
        assert_eq!(opt_path_json(None), "null");
        assert_eq!(
            opt_path_json(Some(Path::new(r"C:\tmp\a.bin"))),
            "\"C:\\\\tmp\\\\a.bin\""
        );

        let mut arr = String::new();
        push_f64_array(&mut arr, &[1.5, -2.25]);
        assert_eq!(arr, "[1.500000, -2.250000]");

        let mut arr2 = String::new();
        push_f64_array_prec(&mut arr2, &[1.5, f64::NAN], 2);
        assert_eq!(arr2, "[1.50, null]");

        assert_eq!(opt_f64_json(Some(0.25)), "0.250000");
        assert_eq!(opt_f64_json(None), "null");
        assert_eq!(opt_f64_json(Some(f64::INFINITY)), "null");
        assert_eq!(opt_f64_json_prec(Some(12.345), 2), "12.35");
    }

    #[test]
    fn test_escape_aware_extractors() {
        let json = r#"{
  "desc": "escaped \"k\": 999 and path C:\\dir\\\"next\"",
  "utf8": "café µs",
  "k": 10,
  "neg_float": -1.25e-4,
  "pos_exp": 3.5E+2,
  "null_num": null,
  "flag": true,
  "empty_flag": false,
  "nested": {"inner": {"k": 99}},
  "arr": [
    {"id": 1, "label": "a[0] }"},
    {"id": 2, "label": "b\\"}
  ]
}"#;
        assert_eq!(
            extract_json_string_field(json, "desc").as_deref(),
            Some("escaped \"k\": 999 and path C:\\dir\\\"next\"")
        );
        assert_eq!(
            extract_json_string_field(json, "utf8").as_deref(),
            Some("café µs")
        );
        // Direct top-level key wins over nested collision
        assert_eq!(extract_json_usize_field(json, "k"), Some(10));
        assert_eq!(extract_json_u64_field(json, "k"), Some(10));
        assert_eq!(extract_json_f64_field(json, "neg_float"), Some(-1.25e-4));
        assert_eq!(extract_json_f64_field(json, "pos_exp"), Some(350.0));
        assert_eq!(extract_json_f64_field(json, "null_num"), None);
        assert_eq!(extract_json_u64_field(json, "null_num"), None);
        assert_eq!(extract_json_bool_field(json, "flag"), Some(true));
        assert_eq!(extract_json_bool_field(json, "empty_flag"), Some(false));

        let root: Value = serde_json::from_str(json).unwrap();
        assert_eq!(
            extract_json_path(&root, &["nested", "inner", "k"]).and_then(Value::as_u64),
            Some(99)
        );
        assert_eq!(extract_json_path(&root, &["nested", "missing"]), None);

        let arr = extract_json_array_slice(json, "arr").unwrap();
        let objs = split_top_level_json_objects(arr);
        assert_eq!(objs.len(), 2);
        assert_eq!(extract_json_u64_field(objs[0], "id"), Some(1));
        assert_eq!(
            extract_json_string_field(objs[0], "label").as_deref(),
            Some("a[0] }")
        );
        assert_eq!(extract_json_u64_field(objs[1], "id"), Some(2));
        assert_eq!(
            extract_json_string_field(objs[1], "label").as_deref(),
            Some("b\\")
        );

        assert_eq!(
            parse_number_list::<i32>("\"indices\": [10, -2, 30]"),
            vec![10, -2, 30]
        );
        assert_eq!(parse_number_list::<u32>("10, 20, 30"), vec![10, 20, 30]);
        assert!(parse_number_list::<i32>("[1, 2").is_empty());
    }
}
