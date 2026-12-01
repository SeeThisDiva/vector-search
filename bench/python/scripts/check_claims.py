#!/usr/bin/env python3
"""Verify numeric values in results/CLAIMS.md against their source JSON reports."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_JSON_REF_RE = re.compile(r"results/[A-Za-z0-9_./-]+\.json")
_JSON_PATTERN_RE = re.compile(r"results/[A-Za-z0-9_./{},*-]+\.json")
_KEY_PATH_RE = re.compile(r"[A-Za-z0-9_-]+(\[\d+\])?(\.[A-Za-z0-9_-]+(\[\d+\])?)*")
_KEY_TOKEN_RE = re.compile(r"[^.\[\]]+|\[\d+\]")
_SEP_CELL_RE = re.compile(r":?-+:?")
_NUM_LITERAL_RE = re.compile(r"[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?")
_BACKTICK_SPAN_RE = re.compile(r"`([^`]+)`")
_SOURCE_COL_NAMES = ("Source Report JSON", "Report JSON Path", "Source JSON Path")
_DOC_REF_COL_NAMES = ("Doc + Line", "Doc Reference")
_DOC_VALUE_COL_NAMES = (
    "Documented Value",
    "Documented Value (`README.md`)",
    "Documented Value (`docs/BENCHMARKS.md`)",
)


@dataclass(frozen=True)
class ClaimMismatch:
    """Single mismatch or resolution error discovered in results/CLAIMS.md."""

    line_no: int
    source_file: str
    key_path: str
    reason: str
    documented_actual: str
    resolved_value: str | None = None


@dataclass(frozen=True)
class ClaimsCheckResult:
    """Aggregate summary returned by `check_claims`."""

    total_rows: int
    checked: int
    skipped: int
    failures: tuple[ClaimMismatch, ...]
    skip_reasons: tuple[tuple[str, int], ...] = ()
    orphan_jsons: tuple[str, ...] = ()
    doc_failures: tuple[ClaimMismatch, ...] = ()


def _expand_braces(pattern: str) -> list[str]:
    """Expand `{a,b}` brace groups in a path pattern into concrete strings."""
    open_idx = pattern.find("{")
    if open_idx == -1:
        return [pattern]
    close_idx = pattern.find("}", open_idx)
    if close_idx == -1:
        return [pattern]
    prefix = pattern[:open_idx]
    suffix = pattern[close_idx + 1 :]
    options = [opt.strip() for opt in pattern[open_idx + 1 : close_idx].split(",") if opt.strip()]
    out: list[str] = []
    for opt in options:
        out.extend(_expand_braces(f"{prefix}{opt}{suffix}"))
    return out


def _expand_json_patterns(text: str, repo_root: Path) -> set[str]:
    """Expand explicit paths, `{a,b}` patterns, and `*` globs under `results/`."""
    found: set[str] = set()
    for raw in _JSON_PATTERN_RE.findall(text):
        for expanded in _expand_braces(raw):
            if "*" in expanded:
                for match in repo_root.glob(expanded):
                    if match.is_file():
                        found.add(match.relative_to(repo_root).as_posix())
            else:
                found.add(expanded)
    return found


def resolve_json_path(obj: Any, path_str: str) -> tuple[bool, Any]:
    """Resolve dotted field names and `[n]` list indices on parsed JSON data."""
    if not _KEY_PATH_RE.fullmatch(path_str):
        return False, None
    tokens = _KEY_TOKEN_RE.findall(path_str)
    cur: Any = obj
    for tok in tokens:
        if tok.startswith("["):
            idx = int(tok[1:-1])
            if not isinstance(cur, list) or idx >= len(cur):
                return False, None
            cur = cur[idx]
        else:
            if not isinstance(cur, dict) or tok not in cur:
                return False, None
            cur = cur[tok]
    return True, cur


def check_claims(
    claims_path: Path,
    repo_root: Path,
    rel_tol: float = 0.005,
    *,
    verify_docs: bool = False,
    verify_orphans: bool = False,
) -> ClaimsCheckResult:
    """Validate single-JSON numeric rows in `claims_path`, doc citations, and orphans."""
    raw_claims = claims_path.read_text(encoding="utf-8")
    lines = raw_claims.splitlines()
    json_cache: dict[str, Any] = {}
    json_errors: dict[str, str] = {}
    headers: list[str] = []
    section_source: str | None = None
    total_rows = 0
    checked = 0
    skipped = 0
    skip_counts: Counter[str] = Counter()
    failures: list[ClaimMismatch] = []
    doc_failures: list[ClaimMismatch] = []
    tracked_jsons: set[str] = _expand_json_patterns(raw_claims, repo_root)

    doc_texts: dict[str, str] = {}
    if verify_docs:
        for rel_doc in ("README.md", "docs/BENCHMARKS.md"):
            doc_path = repo_root / rel_doc
            if not doc_path.is_file():
                doc_failures.append(
                    ClaimMismatch(
                        line_no=0,
                        source_file=rel_doc,
                        key_path="(file)",
                        reason="documented target markdown file missing",
                        documented_actual=rel_doc,
                    )
                )
            else:
                doc_texts[rel_doc] = doc_path.read_text(encoding="utf-8")

    def record_skip(reason: str) -> None:
        nonlocal skipped
        skipped += 1
        skip_counts[reason] += 1

    for lineno, line in enumerate(lines, start=1):
        if line.startswith("## "):
            section_source = None
            headers = []
            continue

        if not line.startswith("|"):
            if "Source report:" in line:
                found = _JSON_REF_RE.findall(line)
                section_source = found[0] if len(found) == 1 else None
            continue

        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells and all(_SEP_CELL_RE.fullmatch(c) for c in cells):
            continue
        if "JSON Key Path" in cells or "Actual JSON Value" in cells:
            headers = cells
            continue
        if not headers or len(cells) != len(headers):
            continue

        total_rows += 1
        row = dict(zip(headers, cells, strict=True))

        src_cell = ""
        has_source_col = any(col in row for col in _SOURCE_COL_NAMES)
        if has_source_col:
            for col in _SOURCE_COL_NAMES:
                if col in row:
                    src_cell = row[col]
                    break
        elif section_source is not None:
            src_cell = f"`{section_source}`"

        json_refs = _JSON_REF_RE.findall(src_cell)
        if len(json_refs) != 1 or "*" in src_cell or "{" in src_cell or "}" in src_cell:
            record_skip("multi-file/wildcard/non-JSON source")
            continue

        key_cell = row.get("JSON Key Path", "").strip("`").strip()
        if not _KEY_PATH_RE.fullmatch(key_cell):
            record_skip("compound/unsupported key path")
            continue

        rel_json = json_refs[0]
        val_cell = row.get("Actual JSON Value", "").strip()

        if rel_json in json_errors:
            failures.append(
                ClaimMismatch(
                    line_no=lineno,
                    source_file=rel_json,
                    key_path=key_cell,
                    reason=json_errors[rel_json],
                    documented_actual=val_cell,
                )
            )
            continue

        if rel_json not in json_cache:
            target = repo_root / rel_json
            if not target.is_file():
                err_reason = "source JSON file not found"
                json_errors[rel_json] = err_reason
                failures.append(
                    ClaimMismatch(
                        line_no=lineno,
                        source_file=rel_json,
                        key_path=key_cell,
                        reason=err_reason,
                        documented_actual=val_cell,
                    )
                )
                continue
            try:
                json_cache[rel_json] = json.loads(target.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                err_reason = f"malformed JSON ({exc.msg})"
                json_errors[rel_json] = err_reason
                failures.append(
                    ClaimMismatch(
                        line_no=lineno,
                        source_file=rel_json,
                        key_path=key_cell,
                        reason=err_reason,
                        documented_actual=val_cell,
                    )
                )
                continue

        ok, resolved = resolve_json_path(json_cache[rel_json], key_cell)
        if not ok:
            failures.append(
                ClaimMismatch(
                    line_no=lineno,
                    source_file=rel_json,
                    key_path=key_cell,
                    reason="JSON key path did not resolve",
                    documented_actual=val_cell,
                )
            )
            continue

        if isinstance(resolved, bool):
            record_skip("boolean JSON value")
            continue
        if not isinstance(resolved, (int, float)):
            record_skip(f"non-numeric JSON value ({type(resolved).__name__})")
            continue

        vclean = val_cell.strip("`").strip().replace(",", "")
        if not _NUM_LITERAL_RE.fullmatch(vclean):
            record_skip("non-numeric documented literal")
            continue

        expected = float(vclean)
        actual = float(resolved)
        checked += 1
        if not math.isfinite(actual):
            failures.append(
                ClaimMismatch(
                    line_no=lineno,
                    source_file=rel_json,
                    key_path=key_cell,
                    reason="non-finite JSON value",
                    documented_actual=vclean,
                    resolved_value=repr(resolved),
                )
            )
            continue

        denom = max(abs(actual), 1e-12)
        rel_err = abs(expected - actual) / denom
        if rel_err > rel_tol:
            failures.append(
                ClaimMismatch(
                    line_no=lineno,
                    source_file=rel_json,
                    key_path=key_cell,
                    reason=f"relative mismatch {rel_err * 100.0:.4f}% > {rel_tol * 100.0:.2f}%",
                    documented_actual=vclean,
                    resolved_value=repr(resolved),
                )
            )

        if verify_docs:
            doc_ref_cell = ""
            for col in _DOC_REF_COL_NAMES:
                if col in row:
                    doc_ref_cell = row[col]
                    break
            doc_val_cell = ""
            for col in _DOC_VALUE_COL_NAMES:
                if col in row:
                    doc_val_cell = row[col]
                    break
            target_docs = [d for d in ("README.md", "docs/BENCHMARKS.md") if d in doc_ref_cell]
            if target_docs and doc_val_cell:
                spans = _BACKTICK_SPAN_RE.findall(doc_val_cell)
                tokens = [s.strip() for s in spans if any(ch.isdigit() for ch in s)]
                if not tokens and any(ch.isdigit() for ch in doc_val_cell):
                    tokens = [doc_val_cell.strip()]
                for rel_doc in target_docs:
                    if rel_doc not in doc_texts:
                        continue
                    text = doc_texts[rel_doc]
                    missing = [tok for tok in tokens if tok not in text]
                    if missing:
                        doc_failures.append(
                            ClaimMismatch(
                                line_no=lineno,
                                source_file=rel_doc,
                                key_path=key_cell,
                                reason="documented value token missing from markdown file",
                                documented_actual=", ".join(missing),
                                resolved_value=doc_val_cell,
                            )
                        )

    if verify_docs:
        for rel_doc, text in doc_texts.items():
            cited = sorted(_expand_json_patterns(text, repo_root))
            for cited_json in cited:
                if not (repo_root / cited_json).is_file():
                    doc_failures.append(
                        ClaimMismatch(
                            line_no=0,
                            source_file=rel_doc,
                            key_path=cited_json,
                            reason="cited JSON file missing from disk",
                            documented_actual=cited_json,
                        )
                    )
                elif cited_json not in tracked_jsons:
                    doc_failures.append(
                        ClaimMismatch(
                            line_no=0,
                            source_file=rel_doc,
                            key_path=cited_json,
                            reason="cited JSON file not tracked in CLAIMS.md",
                            documented_actual=cited_json,
                        )
                    )

    orphan_jsons: list[str] = []
    if verify_orphans:
        results_dir = repo_root / "results"
        if results_dir.is_dir():
            for json_file in sorted(results_dir.rglob("*.json")):
                rel_posix = json_file.relative_to(repo_root).as_posix()
                if "/smoke/" in rel_posix:
                    continue
                if rel_posix not in tracked_jsons:
                    orphan_jsons.append(rel_posix)

    return ClaimsCheckResult(
        total_rows=total_rows,
        checked=checked,
        skipped=skipped,
        failures=tuple(failures),
        skip_reasons=tuple(skip_counts.most_common()),
        orphan_jsons=tuple(orphan_jsons),
        doc_failures=tuple(doc_failures),
    )


def main() -> int:
    """CLI entrypoint for validating results/CLAIMS.md, docs, and results JSON coverage."""
    repo_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(
        description="Verify results/CLAIMS.md, README/BENCHMARKS citations, and results JSONs."
    )
    parser.add_argument(
        "--claims",
        type=Path,
        default=repo_root / "results" / "CLAIMS.md",
        help="Path to CLAIMS.md ledger.",
    )
    parser.add_argument(
        "--rel-tol",
        type=float,
        default=0.005,
        help="Relative tolerance fraction (default: 0.005 = 0.5%%).",
    )
    parser.add_argument(
        "--no-doc-check",
        action="store_true",
        help="Skip cross-validating README.md and docs/BENCHMARKS.md against CLAIMS.md.",
    )
    parser.add_argument(
        "--no-orphan-check",
        action="store_true",
        help="Skip checking results/**/*.json for files unreferenced by CLAIMS.md.",
    )
    args = parser.parse_args()

    result = check_claims(
        args.claims,
        repo_root,
        rel_tol=args.rel_tol,
        verify_docs=not args.no_doc_check,
        verify_orphans=not args.no_orphan_check,
    )
    print(
        f"CLAIMS ledger check: {result.checked} checked, {result.skipped} skipped, "
        f"{len(result.failures)} JSON failures, {len(result.doc_failures)} doc failures, "
        f"{len(result.orphan_jsons)} orphan JSONs (total {result.total_rows} rows)"
    )
    if result.skip_reasons:
        breakdown = ", ".join(f"{reason}: {count}" for reason, count in result.skip_reasons)
        print(f"Skipped breakdown: {breakdown}")
    for item in result.failures:
        print(
            f"  FAIL L{item.line_no} {item.source_file}::{item.key_path}: "
            f"{item.reason} (doc={item.documented_actual!r}, json={item.resolved_value!r})",
            file=sys.stderr,
        )
    for item in result.doc_failures:
        print(
            f"  DOC_FAIL L{item.line_no} {item.source_file}::{item.key_path}: "
            f"{item.reason} (missing={item.documented_actual!r})",
            file=sys.stderr,
        )
    for orphan in result.orphan_jsons:
        print(f"  ORPHAN_JSON {orphan} is not referenced in results/CLAIMS.md", file=sys.stderr)
    has_errors = bool(result.failures or result.doc_failures or result.orphan_jsons)
    return 1 if has_errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
