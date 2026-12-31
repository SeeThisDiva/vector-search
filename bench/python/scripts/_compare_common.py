"""Shared dataset loading, CLI validation, and Mode 1/2 summary helpers for compare harnesses."""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from scripts._metrics import CONFIG_ID_MAP
from vs_ref.dataset import (
    generate_synthetic_sift,
    read_fvecs_prefix,
    read_ivecs_prefix,
)
from vs_ref.exact_knn import ExactKNN
from vs_ref.recall import verify_self_recall

_REPO_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_EF_SEARCH_LIST: tuple[int, ...] = (
    10,
    20,
    30,
    40,
    50,
    70,
    100,
    150,
    200,
    300,
    400,
    600,
)

ExactGtFn = Callable[[np.ndarray, np.ndarray, int], np.ndarray]


def compute_exact_l2_gt_ref(base: np.ndarray, query: np.ndarray, k: int) -> np.ndarray:
    """Compute exact squared-L2 ground truth IDs using the reference NumPy ExactKNN."""
    knn = ExactKNN(metric="l2").fit(base)
    ids, _ = knn.search(query, k=k)
    return np.ascontiguousarray(ids, dtype=np.int32)


def resolve_config_id(m: int, ef_construction: int, explicit: str | None = None) -> str:
    """Return canonical config ID (`C1`/`C2`/`C3`/`C4`) or explicit override."""
    if explicit is not None and explicit.strip():
        return explicit.strip()
    return CONFIG_ID_MAP.get((m, ef_construction), f"M{m}_efC{ef_construction}")


def display_path(path: Path | str) -> str:
    """Return a repository-relative POSIX path when inside the repo root."""
    p = Path(path)
    try:
        return p.resolve().relative_to(_REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return p.name or str(p)


def parse_ef_search_list(raw: str) -> list[int]:
    """Parse a comma-separated positive integer list for `--ef-search-list`."""
    items = [part.strip() for part in raw.split(",") if part.strip()]
    if not items:
        raise ValueError("ef-search-list cannot be empty")
    values = [int(x) for x in items]
    if any(v <= 0 for v in values):
        raise ValueError(f"All efSearch values must be positive, got {values}")
    return values


def validate_compare_args(
    *,
    k: int,
    m: int,
    ef_construction: int,
    query_reps: int,
    ef_search_list: Sequence[int],
    compare_mode: str,
) -> None:
    """Validate common HNSW comparison benchmark hyperparameters."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if m <= 0:
        raise ValueError(f"m must be positive, got {m}")
    if ef_construction <= 0:
        raise ValueError(f"ef_construction must be positive, got {ef_construction}")
    if query_reps <= 0:
        raise ValueError(f"query_reps must be positive, got {query_reps}")
    if not ef_search_list or any(ef <= 0 for ef in ef_search_list):
        raise ValueError(f"ef_search_list must contain positive integers, got {ef_search_list}")
    if compare_mode not in ("single", "multithread"):
        raise ValueError(f"compare_mode must be 'single' or 'multithread', got {compare_mode!r}")


def summarize_mode1_runs(num_queries: int, run_total_s: list[float]) -> dict[str, Any]:
    """Summarize repeated Mode 1 batch sweep timings."""
    run_mean_ms = [(t * 1000.0) / float(num_queries) for t in run_total_s]
    run_qps = [float(num_queries) / t if t > 0.0 else 0.0 for t in run_total_s]
    med_total_s = float(np.median(run_total_s))
    med_mean_ms = float(np.median(run_mean_ms))
    med_qps = float(num_queries) / med_total_s if med_total_s > 0.0 else 0.0
    return {
        "num_queries": num_queries,
        "total_s": round(med_total_s, 6),
        "qps": round(med_qps, 2),
        "mean_ms": round(med_mean_ms, 4),
        "mean_ms_min": round(min(run_mean_ms), 4),
        "mean_ms_max": round(max(run_mean_ms), 4),
        "mean_ms_spread": round(max(0.0, max(run_mean_ms) - min(run_mean_ms)), 4),
        "qps_min": round(min(run_qps), 2),
        "qps_max": round(max(run_qps), 2),
        "qps_spread": round(max(0.0, max(run_qps) - min(run_qps)), 2),
        "run_total_s": [round(x, 6) for x in run_total_s],
        "run_mean_ms": [round(x, 4) for x in run_mean_ms],
        "run_qps": [round(x, 2) for x in run_qps],
    }


def summarize_mode2_runs(
    num_queries: int,
    run_stats: list[dict[str, float]],
) -> dict[str, Any]:
    """Summarize repeated Mode 2 per-query latency distributions."""
    totals = [r["total_s"] for r in run_stats]
    mins = [r["min_ms"] for r in run_stats]
    means = [r["mean_ms"] for r in run_stats]
    p50s = [r["p50_ms"] for r in run_stats]
    p95s = [r["p95_ms"] for r in run_stats]
    p99s = [r["p99_ms"] for r in run_stats]
    maxs = [r["max_ms"] for r in run_stats]

    med_total_s = float(np.median(totals))
    med_qps = float(num_queries) / med_total_s if med_total_s > 0.0 else 0.0
    return {
        "num_queries": num_queries,
        "total_s": round(med_total_s, 6),
        "qps": round(med_qps, 2),
        "min_ms": round(float(np.median(mins)), 4),
        "mean_ms": round(float(np.median(means)), 4),
        "p50_ms": round(float(np.median(p50s)), 4),
        "p95_ms": round(float(np.median(p95s)), 4),
        "p99_ms": round(float(np.median(p99s)), 4),
        "max_ms": round(float(np.median(maxs)), 4),
        "mean_ms_min": round(min(means), 4),
        "mean_ms_max": round(max(means), 4),
        "mean_ms_spread": round(max(0.0, max(means) - min(means)), 4),
        "p99_ms_min": round(min(p99s), 4),
        "p99_ms_max": round(max(p99s), 4),
        "p99_ms_spread": round(max(0.0, max(p99s) - min(p99s)), 4),
        "run_total_s": [round(x, 6) for x in totals],
        "run_mean_ms": [round(x, 4) for x in means],
        "run_p99_ms": [round(x, 4) for x in p99s],
    }


def _load_file_dataset(
    *,
    dataset: str,
    synthetic: bool,
    scale: int | None,
    queries: int | None,
    dim: int,
    num_clusters: int,
    seed: int,
    k: int,
    base_fvecs: str | None,
    query_fvecs: str | None,
    gt_path: str | None,
    exact_gt_fn: ExactGtFn,
    exact_gt_label: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any], str, str | None]:
    if synthetic:
        num_base = 10_000 if scale is None else scale
        num_query = 100 if queries is None else queries
        base, query = generate_synthetic_sift(
            num_base=num_base,
            num_query=num_query,
            dim=dim,
            num_clusters=num_clusters,
            seed=seed,
        )
        if gt_path is not None:
            gt = read_ivecs_prefix(gt_path, max_rows=num_query)
            disp_gt = display_path(gt_path)
            gt_source = f"custom_ivecs ({disp_gt})"
            resolved_gt_path: str | None = disp_gt
        else:
            gt = exact_gt_fn(base, query, k)
            gt_source = f"{exact_gt_label} (synthetic N={num_base}, Q={num_query}, k={k})"
            resolved_gt_path = None
        dataset_meta = {
            "preset": "synthetic",
            "source_kind": "synthetic",
            "source_description": f"Synthetic Gaussian SIFT (N={num_base}, Q={num_query}, dim={dim}, seed={seed})",
            "is_authentic_sift": False,
            "scale_vectors": num_base,
            "num_base": num_base,
            "num_query": num_query,
            "dim": dim,
            "k": k,
            "seed": seed,
            "metric": "l2",
        }
        return base, query, gt, dataset_meta, gt_source, resolved_gt_path

    if dataset == "siftsmall":
        default_base = _REPO_ROOT / "data" / "siftsmall" / "siftsmall_base.fvecs"
        default_query = _REPO_ROOT / "data" / "siftsmall" / "siftsmall_query.fvecs"
        default_gt = _REPO_ROOT / "data" / "siftsmall" / "siftsmall_groundtruth.ivecs"
    else:
        default_base = _REPO_ROOT / "data" / "sift1m" / "sift_base.fvecs"
        default_query = _REPO_ROOT / "data" / "sift1m" / "sift_query.fvecs"
        default_gt = _REPO_ROOT / "data" / "sift1m" / "sift_groundtruth.ivecs"

    base_path = Path(base_fvecs) if base_fvecs is not None else default_base
    query_path = Path(query_fvecs) if query_fvecs is not None else default_query

    base = read_fvecs_prefix(base_path, max_rows=scale)
    query = read_fvecs_prefix(query_path, max_rows=queries)
    num_base, actual_dim = int(base.shape[0]), int(base.shape[1])
    num_query = int(query.shape[0])
    if int(query.shape[1]) != actual_dim:
        raise ValueError(
            f"Dimension mismatch: base has dim={actual_dim}, query has dim={query.shape[1]}"
        )

    is_default_corpus = base_fvecs is None and query_fvecs is None
    if gt_path is not None:
        gt = read_ivecs_prefix(gt_path, max_rows=num_query)
        disp_gt = display_path(gt_path)
        gt_source = f"custom_ivecs ({disp_gt})"
        resolved_gt_path = disp_gt
    elif (
        is_default_corpus
        and dataset == "siftsmall"
        and num_base == 10_000
        and default_gt.is_file()
    ):
        gt = read_ivecs_prefix(default_gt, max_rows=num_query)
        gt_source = "official_texmex_siftsmall_groundtruth_ivecs"
        resolved_gt_path = display_path(default_gt)
    elif (
        is_default_corpus
        and dataset == "sift1m"
        and num_base == 1_000_000
        and default_gt.is_file()
    ):
        gt = read_ivecs_prefix(default_gt, max_rows=num_query)
        gt_source = "official_texmex_sift1m_groundtruth_ivecs"
        resolved_gt_path = display_path(default_gt)
    elif (
        is_default_corpus
        and dataset == "sift1m"
        and num_base == 100_000
        and (_REPO_ROOT / "data" / "gt_100000_k100.ivecs").is_file()
    ):
        cached_100k_gt = _REPO_ROOT / "data" / "gt_100000_k100.ivecs"
        gt = read_ivecs_prefix(cached_100k_gt, max_rows=num_query)
        disp_cached_gt = display_path(cached_100k_gt)
        gt_source = f"cached_exact_knn_prefix_ivecs ({disp_cached_gt})"
        resolved_gt_path = disp_cached_gt
    else:
        gt = exact_gt_fn(base, query, k)
        gt_source = f"{exact_gt_label} (N={num_base}, Q={num_query}, k={k})"
        resolved_gt_path = None

    is_authentic = dataset in ("sift1m", "siftsmall") and base_fvecs is None
    dataset_meta = {
        "preset": dataset,
        "source_kind": f"authentic_{dataset}" if is_authentic else "custom_fvecs",
        "source_description": f"Texmex {dataset} ({display_path(base_path)})",
        "is_authentic_sift": is_authentic,
        "scale_vectors": num_base,
        "num_base": num_base,
        "num_query": num_query,
        "dim": actual_dim,
        "k": k,
        "seed": seed,
        "metric": "l2",
    }
    return base, query, gt, dataset_meta, gt_source, resolved_gt_path


def prepare_compare_dataset(
    *,
    base: np.ndarray | None,
    query: np.ndarray | None,
    gt: np.ndarray | None,
    dataset: str,
    synthetic: bool,
    scale: int | None,
    queries: int | None,
    dim: int,
    num_clusters: int,
    seed: int,
    k: int,
    base_fvecs: str | None,
    query_fvecs: str | None,
    gt_path: str | None,
    exact_gt_fn: ExactGtFn = compute_exact_l2_gt_ref,
    exact_gt_label: str = "computed_exact_knn_l2",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any], str, str | None]:
    """Load/validate base, query, and ground-truth arrays for comparison harnesses."""
    if base is not None and query is not None:
        base_arr = np.ascontiguousarray(base, dtype=np.float32)
        query_arr = np.ascontiguousarray(query, dtype=np.float32)
        num_base, actual_dim = int(base_arr.shape[0]), int(base_arr.shape[1])
        num_query = int(query_arr.shape[0])
        if gt is not None:
            gt_arr = np.ascontiguousarray(gt, dtype=np.int32)
            gt_source = "provided_in_memory_gt"
        else:
            gt_arr = exact_gt_fn(base_arr, query_arr, k)
            gt_source = f"{exact_gt_label} (N={num_base}, Q={num_query}, k={k})"
        resolved_gt_path: str | None = None
        dataset_meta: dict[str, Any] = {
            "preset": "in_memory",
            "source_kind": "in_memory",
            "source_description": f"In-memory float32 arrays (N={num_base}, Q={num_query}, dim={actual_dim})",
            "is_authentic_sift": False,
            "scale_vectors": num_base,
            "num_base": num_base,
            "num_query": num_query,
            "dim": actual_dim,
            "k": k,
            "seed": seed,
            "metric": "l2",
        }
    else:
        base_arr, query_arr, gt_arr, dataset_meta, gt_source, resolved_gt_path = (
            _load_file_dataset(
                dataset=dataset,
                synthetic=synthetic,
                scale=scale,
                queries=queries,
                dim=dim,
                num_clusters=num_clusters,
                seed=seed,
                k=k,
                base_fvecs=base_fvecs,
                query_fvecs=query_fvecs,
                gt_path=gt_path,
                exact_gt_fn=exact_gt_fn,
                exact_gt_label=exact_gt_label,
            )
        )
        num_base = int(base_arr.shape[0])
        num_query = int(query_arr.shape[0])

    if num_base < k:
        raise ValueError(f"num_base ({num_base}) must be >= k ({k})")
    if gt_arr.shape[0] != num_query or gt_arr.shape[1] < k:
        raise ValueError(
            f"Ground truth shape {gt_arr.shape} incompatible with queries={num_query}, k={k}"
        )
    if not verify_self_recall(gt_arr, k=k):
        raise ValueError("Ground truth failed verify_self_recall invariant")
    return base_arr, query_arr, gt_arr, dataset_meta, gt_source, resolved_gt_path


def add_common_compare_args(parser: argparse.ArgumentParser) -> None:
    """Register shared CLI arguments across comparison benchmark runners."""
    parser.add_argument(
        "--dataset",
        choices=("sift1m", "siftsmall"),
        default="sift1m",
        help="Named Texmex dataset preset when not using --synthetic (default: sift1m).",
    )
    parser.add_argument("--base-fvecs", default=None, help="Optional override path to base .fvecs file.")
    parser.add_argument("--query-fvecs", default=None, help="Optional override path to query .fvecs file.")
    parser.add_argument("--gt-path", default=None, help="Optional path to .ivecs ground truth file.")
    parser.add_argument(
        "--scale",
        type=int,
        default=None,
        help="Number of base vectors to load (prefix read for .fvecs; default 10000 under --synthetic).",
    )
    parser.add_argument(
        "--queries",
        type=int,
        default=None,
        help="Optional maximum number of query vectors to load (default 100 under --synthetic).",
    )
    parser.add_argument(
        "--dim",
        type=int,
        default=128,
        help="Vector dimensionality for --synthetic mode (default: 128).",
    )
    parser.add_argument(
        "--num-clusters",
        type=int,
        default=10,
        help="Cluster count for --synthetic mode (default: 10).",
    )
    parser.add_argument("--k", type=int, default=10, help="Top-k neighbors (default: 10).")
    parser.add_argument("--m", type=int, default=16, help="HNSW degree parameter M (default: 16).")
    parser.add_argument(
        "--ef-construction",
        type=int,
        default=100,
        help="HNSW efConstruction parameter (default: 100).",
    )
    parser.add_argument(
        "--ef-search-list",
        default=",".join(str(x) for x in DEFAULT_EF_SEARCH_LIST),
        help="Comma-separated efSearch values (default: 10,20,30,40,50,70,100,150,200,300,400,600).",
    )
    parser.add_argument(
        "--affinity",
        default=None,
        help="Optional CPU affinity mask in hex or decimal (e.g. 0x0004, 0x0555, 0xFFFF).",
    )
    parser.add_argument(
        "--build-reps",
        type=int,
        default=None,
        help="Number of index builds (default: 3 for N < 500k, 1 for N >= 500k).",
    )
    parser.add_argument(
        "--query-reps",
        type=int,
        default=5,
        help="Number of timed query sweep passes after 1 untimed warmup (default: 5).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument("--config-id", default=None, help="Optional explicit config label.")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use deterministic offline synthetic Gaussian SIFT vectors.",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="Optional output path to write structured JSON report.",
    )
    parser.add_argument(
        "--compare-mode",
        choices=("single", "multithread"),
        default="single",
        help="Benchmark mode: single (Mode 1 + Mode 2 + FFI delta) or multithread (Mode 1 batch).",
    )
    parser.add_argument(
        "--profile-rss-isolated",
        action="store_true",
        help="Spawn a fresh isolated child process so peak RSS is uncontaminated.",
    )
    parser.add_argument(
        "--internal-isolated-child",
        action="store_true",
        help=argparse.SUPPRESS,
    )


def spawn_isolated_rss_child(script_path: Path, raw_argv: list[str]) -> int:
    """Re-exec ``script_path`` without ``--profile-rss-isolated`` in an isolated child process."""
    child_args = [arg for arg in raw_argv if arg != "--profile-rss-isolated"]
    if "--internal-isolated-child" not in child_args:
        child_args.append("--internal-isolated-child")
    cmd = [sys.executable, str(script_path.resolve()), *child_args]
    proc = subprocess.run(cmd, check=False)
    return int(proc.returncode)
