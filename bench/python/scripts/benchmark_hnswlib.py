#!/usr/bin/env python3
"""Head-to-Head ``hnswlib`` Benchmark Harness.

Measures ``hnswlib.Index(space="l2", dim=dim)`` using the same dataset, CPU
affinity pinning, Mode 1 (batch ``knn_query``), Mode 2 (per-query
``knn_query``), peak RSS isolation, and canonical JSON report schema consumed by
``bench/python/scripts/plot_compare.py``.

Note: ``hnswlib`` is optional at import time (compiled from C++ via ``g++`` on
Linux; see ``bench/python/requirements.txt``). Calling ``run_hnswlib_benchmark``
when ``hnswlib`` is missing raises a clear ``RuntimeError``.
"""

from __future__ import annotations

import argparse
import datetime
import gc
import json
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

try:
    import hnswlib
except ImportError:
    hnswlib = None

_BENCH_PY_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_BENCH_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(_BENCH_PY_ROOT))

from vs_ref.recall import compute_recall_at_k

from scripts._compare_common import (
    DEFAULT_EF_SEARCH_LIST,
    add_common_compare_args,
    parse_ef_search_list,
    prepare_compare_dataset,
    resolve_config_id,
    spawn_isolated_rss_child,
    summarize_mode1_runs,
    summarize_mode2_runs,
    validate_compare_args,
)
from scripts._sys_env import (
    collect_hardware_and_environment,
    format_affinity_mask,
    get_peak_rss_mb,
    parse_affinity_mask,
    set_process_affinity_mask,
)

__all__ = [
    "DEFAULT_EF_SEARCH_LIST",
    "build_arg_parser",
    "collect_hnswlib_metadata",
    "compute_hnswlib_memory_profile",
    "main",
    "run_hnswlib_benchmark",
]


def _require_hnswlib() -> Any:
    if hnswlib is None:
        raise RuntimeError(
            "hnswlib is not installed; on Linux install with `pip install pybind11 hnswlib` "
            "(requires g++)."
        )
    return hnswlib


def collect_hnswlib_metadata(hnsw_mod: Any, threads: int) -> dict[str, Any]:
    """Collect installed ``hnswlib`` version, space, and thread configuration."""
    return {
        "version": str(getattr(hnsw_mod, "__version__", "unknown")),
        "index_class": "hnswlib.Index",
        "space": "l2",
        "threads": threads,
    }


def compute_hnswlib_memory_profile(
    *,
    num_vectors: int,
    dim: int,
    m: int,
    peak_rss_mb: float | None,
    isolated_process: bool,
) -> dict[str, Any]:
    """Compute hnswlib analytical graph link-list layout bytes alongside OS peak RSS.

    ``hnswlib`` does not expose internal C++ link buffer sizes cleanly across all
    builds without ``max_elements`` inspection, so graph-only bytes are derived
    analytically from ``size_links_level0 = M * 2 * 4 + 4``, expected upper-layer
    links ``(M * 4 + 4) / max(1, M - 1)``, and 16 B/vector label/table metadata.
    """
    level0_b_per_vec = float(m * 2 * 4 + 4)
    upper_b_per_vec = float(m * 4 + 4) / float(max(1, m - 1))
    overhead_b_per_vec = 16.0
    graph_only_b_per_vec = level0_b_per_vec + upper_b_per_vec + overhead_b_per_vec
    graph_only_bytes = round(graph_only_b_per_vec * float(num_vectors))
    raw_vec_b_per_vec = float(dim * 4)

    return {
        "peak_rss_mb": round(peak_rss_mb, 2) if peak_rss_mb is not None else None,
        "peak_rss_scope": (
            "isolated_child_process_high_water_mark"
            if isolated_process
            else "process_lifetime_high_water_mark"
        ),
        "graph_bytes_method": "hnswlib_analytical_layout",
        "graph_only_bytes_per_vector": round(graph_only_b_per_vec, 2),
        "graph_only_memory_bytes": graph_only_bytes,
        "graph_only_memory_mb": round(float(graph_only_bytes) / (1024.0 * 1024.0), 4),
        "raw_vector_bytes_per_vector": round(raw_vec_b_per_vec, 2),
        "total_with_vectors_bytes_per_vector": round(graph_only_b_per_vec + raw_vec_b_per_vec, 2),
    }


def _build_hnswlib_index(
    hnsw_mod: Any,
    base_arr: np.ndarray,
    *,
    actual_dim: int,
    m: int,
    ef_construction: int,
    threads: int,
    seed: int,
    build_reps: int | None,
) -> tuple[Any, list[float], int]:
    num_base = int(base_arr.shape[0])
    effective_build_reps = build_reps if build_reps is not None else (1 if num_base >= 500_000 else 3)
    if effective_build_reps <= 0:
        raise ValueError(f"build_reps must be positive, got {effective_build_reps}")

    ids = np.arange(num_base, dtype=np.int64)
    build_times_s: list[float] = []
    built_index: Any = None
    for _ in range(effective_build_reps):
        built_index = None
        gc.collect()
        t0 = time.perf_counter_ns()
        candidate = hnsw_mod.Index(space="l2", dim=actual_dim)
        candidate.init_index(
            max_elements=num_base,
            ef_construction=ef_construction,
            M=m,
            random_seed=seed,
        )
        candidate.set_num_threads(threads)
        candidate.add_items(base_arr, ids, num_threads=threads)
        t1 = time.perf_counter_ns()
        build_times_s.append(float(t1 - t0) / 1e9)
        built_index = candidate
    assert built_index is not None
    return built_index, build_times_s, effective_build_reps


def _measure_mode1_batch(
    index: Any,
    query_arr: np.ndarray,
    *,
    k: int,
    threads: int,
    query_reps: int,
) -> tuple[dict[str, Any], np.ndarray]:
    num_query = int(query_arr.shape[0])
    index.set_num_threads(threads)
    _ = index.knn_query(query_arr, k=k, num_threads=threads)
    run_total_s: list[float] = []
    last_ids = np.empty((num_query, k), dtype=np.int32)
    for _ in range(query_reps):
        t0 = time.perf_counter_ns()
        labels, _ = index.knn_query(query_arr, k=k, num_threads=threads)
        t1 = time.perf_counter_ns()
        run_total_s.append(float(t1 - t0) / 1e9)
        last_ids = np.asarray(labels, dtype=np.int32)
    return summarize_mode1_runs(num_query, run_total_s), last_ids


def _measure_mode2_per_query(
    index: Any,
    query_arr: np.ndarray,
    *,
    k: int,
    query_reps: int,
) -> tuple[dict[str, Any], np.ndarray]:
    num_query = int(query_arr.shape[0])
    index.set_num_threads(1)
    q_slices = [query_arr[i : i + 1] for i in range(num_query)]
    for i in range(num_query):
        index.knn_query(q_slices[i], k=k, num_threads=1)

    latencies_ms = np.empty(num_query, dtype=np.float64)
    loop_ids = np.empty((num_query, k), dtype=np.int32)
    run_stats: list[dict[str, float]] = []
    for rep in range(query_reps):
        capture_ids = rep + 1 == query_reps
        t_pass_start = time.perf_counter_ns()
        for i in range(num_query):
            tq0 = time.perf_counter_ns()
            labels, _ = index.knn_query(q_slices[i], k=k, num_threads=1)
            tq1 = time.perf_counter_ns()
            latencies_ms[i] = float(tq1 - tq0) / 1_000_000.0
            if capture_ids:
                loop_ids[i] = np.asarray(labels[0], dtype=np.int32)
        t_pass_end = time.perf_counter_ns()
        p50, p95, p99 = np.percentile(latencies_ms, [50.0, 95.0, 99.0], method="linear")
        run_stats.append(
            {
                "total_s": float(t_pass_end - t_pass_start) / 1e9,
                "min_ms": float(np.min(latencies_ms)),
                "mean_ms": float(np.mean(latencies_ms)),
                "p50_ms": float(p50),
                "p95_ms": float(p95),
                "p99_ms": float(p99),
                "max_ms": float(np.max(latencies_ms)),
            }
        )
    return summarize_mode2_runs(num_query, run_stats), loop_ids


def _run_ef_search_sweep(
    index: Any,
    query_arr: np.ndarray,
    gt_arr: np.ndarray,
    *,
    k: int,
    ef_search_list: Sequence[int],
    threads: int,
    query_reps: int,
    compare_mode: str,
) -> tuple[list[dict[str, Any]], bool]:
    num_query = int(query_arr.shape[0])
    run_mode2 = compare_mode == "single"
    sweep_results: list[dict[str, Any]] = []
    prev_recall = -1.0
    monotonic_recall = True

    for ef_search in ef_search_list:
        index.set_ef(int(ef_search))
        mode1_summary, i_batch = _measure_mode1_batch(
            index,
            query_arr,
            k=k,
            threads=threads,
            query_reps=query_reps,
        )
        recall_val = compute_recall_at_k(i_batch, gt_arr, k=k)
        if recall_val + 1e-12 < prev_recall:
            monotonic_recall = False
        prev_recall = recall_val

        mode2_summary: dict[str, Any] | None = None
        recall_mode2: float | None = None
        ffi_delta_us: float | None = None
        if run_mode2:
            mode2_summary, i_loop = _measure_mode2_per_query(
                index,
                query_arr,
                k=k,
                query_reps=query_reps,
            )
            recall_mode2 = compute_recall_at_k(i_loop, gt_arr, k=k)
            assert abs(recall_mode2 - recall_val) <= 1e-9, (
                f"Mode 1 vs Mode 2 recall mismatch at ef={ef_search}: "
                f"{recall_val} != {recall_mode2}"
            )
            ffi_delta_us = round(
                (float(mode2_summary["total_s"]) - float(mode1_summary["total_s"]))
                * 1_000_000.0
                / float(num_query),
                4,
            )

        sweep_results.append(
            {
                "ef_search": int(ef_search),
                "recall_at_k": round(recall_val, 6),
                "recall_at_k_mode2": round(recall_mode2, 6) if recall_mode2 is not None else None,
                "mode1_batch": mode1_summary,
                "mode2_per_query": mode2_summary,
                "ffi_delta_us": ffi_delta_us,
                "mode1_qps": mode1_summary["qps"],
                "mode1_mean_ms": mode1_summary["mean_ms"],
                "qps": mode1_summary["qps"],
                "mean_ms": (
                    mode2_summary["mean_ms"]
                    if mode2_summary is not None
                    else mode1_summary["mean_ms"]
                ),
                "p50_ms": mode2_summary["p50_ms"] if mode2_summary is not None else None,
                "p95_ms": mode2_summary["p95_ms"] if mode2_summary is not None else None,
                "p99_ms": mode2_summary["p99_ms"] if mode2_summary is not None else None,
            }
        )

    return sweep_results, monotonic_recall


def run_hnswlib_benchmark(
    *,
    base: np.ndarray | None = None,
    query: np.ndarray | None = None,
    gt: np.ndarray | None = None,
    dataset: str = "sift1m",
    synthetic: bool = False,
    scale: int | None = None,
    queries: int | None = None,
    dim: int = 128,
    num_clusters: int = 10,
    k: int = 10,
    m: int = 16,
    ef_construction: int = 100,
    ef_search_list: Sequence[int] = DEFAULT_EF_SEARCH_LIST,
    threads: int = 1,
    affinity: str | None = None,
    restore_affinity: bool = False,
    build_reps: int | None = None,
    query_reps: int = 5,
    seed: int = 42,
    config_id: str | None = None,
    base_fvecs: str | None = None,
    query_fvecs: str | None = None,
    gt_path: str | None = None,
    compare_mode: str = "single",
    isolated_process: bool = False,
) -> dict[str, Any]:
    """Run ``hnswlib`` build and Mode 1 / Mode 2 search benchmark."""
    hnsw_mod = _require_hnswlib()
    validate_compare_args(
        k=k,
        m=m,
        ef_construction=ef_construction,
        query_reps=query_reps,
        ef_search_list=ef_search_list,
        compare_mode=compare_mode,
    )
    if threads <= 0:
        raise ValueError(f"threads must be positive, got {threads}")

    previous_affinity: int | None = None
    affinity_pinned = False
    verified_affinity_str = "not_set"
    if affinity is not None:
        previous_affinity, verified_mask = set_process_affinity_mask(parse_affinity_mask(affinity))
        affinity_pinned = True
        verified_affinity_str = format_affinity_mask(verified_mask)

    try:
        base_arr, query_arr, gt_arr, dataset_meta, gt_source, resolved_gt_path = (
            prepare_compare_dataset(
                base=base,
                query=query,
                gt=gt,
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
            )
        )
        num_base, actual_dim = int(base_arr.shape[0]), int(base_arr.shape[1])

        hardware, environment, git_commit, git_dirty = collect_hardware_and_environment(
            affinity_mask=verified_affinity_str,
            affinity_pinned=affinity_pinned,
            threads=threads,
            repo_root=_REPO_ROOT,
        )
        hnswlib_meta = collect_hnswlib_metadata(hnsw_mod, threads=threads)

        index, build_times_s, effective_build_reps = _build_hnswlib_index(
            hnsw_mod,
            base_arr,
            actual_dim=actual_dim,
            m=m,
            ef_construction=ef_construction,
            threads=threads,
            seed=seed,
            build_reps=build_reps,
        )
        sweep_results, monotonic_recall = _run_ef_search_sweep(
            index,
            query_arr,
            gt_arr,
            k=k,
            ef_search_list=ef_search_list,
            threads=threads,
            query_reps=query_reps,
            compare_mode=compare_mode,
        )
        med_build_s = float(np.median(build_times_s))
        build_qps = float(num_base) / med_build_s if med_build_s > 0.0 else 0.0
        memory_profile = compute_hnswlib_memory_profile(
            num_vectors=num_base,
            dim=actual_dim,
            m=m,
            peak_rss_mb=get_peak_rss_mb(),
            isolated_process=isolated_process,
        )
        return {
            "schema_version": 1,
            "phase": 7,
            "phase_name": "hnswlib Comparison Benchmark",
            "engine": "hnswlib",
            "compare_mode": compare_mode,
            "config_id": resolve_config_id(m, ef_construction, explicit=config_id),
            "generated_at": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "git_commit": git_commit,
            "git_dirty": git_dirty,
            "isolated_process": isolated_process,
            "environment": environment,
            "hardware": hardware,
            "hnswlib": hnswlib_meta,
            "dataset": dataset_meta,
            "ground_truth_source": gt_source,
            "ground_truth_path": resolved_gt_path,
            "hnsw_config": {
                "m": m,
                "m_max": m,
                "m_max0": 2 * m,
                "ef_construction": ef_construction,
                "seed": seed,
            },
            "threads": threads,
            "warmup_performed": True,
            "build_reps": effective_build_reps,
            "query_reps": query_reps,
            "scale_vectors": num_base,
            "index_build": {
                "num_vectors": num_base,
                "build_time_s": round(med_build_s, 6),
                "build_time_min_s": round(min(build_times_s), 6),
                "build_time_max_s": round(max(build_times_s), 6),
                "build_time_spread_s": round(max(0.0, max(build_times_s) - min(build_times_s)), 6),
                "build_times_s": [round(x, 6) for x in build_times_s],
                "build_qps": round(build_qps, 2),
            },
            "memory_profile": memory_profile,
            "graph_only_bytes_per_vector": memory_profile["graph_only_bytes_per_vector"],
            "monotonic_recall": monotonic_recall,
            "ef_search_sweep": sweep_results,
        }
    finally:
        if restore_affinity and previous_affinity is not None:
            set_process_affinity_mask(previous_affinity)


def _print_console_summary(report: Mapping[str, Any]) -> None:
    ds = report["dataset"]
    hw = report["hardware"]
    env = report["environment"]
    hx = report["hnswlib"]
    ib = report["index_build"]
    mem = report["memory_profile"]

    print(
        f"[bench-vs-faiss:hnswlib] {report['config_id']} (M={report['hnsw_config']['m']}, "
        f"efC={report['hnsw_config']['ef_construction']}, mode={report['compare_mode']}, "
        f"T={report['threads']}, affinity={env['processor_affinity_mask']})"
    )
    print(f"  Hardware: {hw['summary']} | Power: {env['power_mode']}")
    print(f"  hnswlib {hx['version']} | space={hx['space']} | threads={hx['threads']}")
    print(
        f"  Dataset: {ds['source_kind']} N={ds['num_base']:,} Q={ds['num_query']:,} "
        f"dim={ds['dim']} k={ds['k']}"
    )
    print(
        f"  Build: median={ib['build_time_s']:.3f}s ({ib['build_qps']:.1f} vec/s, "
        f"reps={report['build_reps']}) | Graph~={mem['graph_only_bytes_per_vector']:.2f} B/vec | "
        f"PeakRSS={mem['peak_rss_mb']} MiB ({mem['peak_rss_scope']})"
    )
    print("  efSearch | Recall@k | Mode1 QPS | Mode1 ms | Mode2 p99 | FFI delta (us)")
    for pt in report["ef_search_sweep"]:
        p99_str = f"{pt['p99_ms']:9.4f}" if pt["p99_ms"] is not None else "      n/a"
        ffi_str = f"{pt['ffi_delta_us']:14.3f}" if pt["ffi_delta_us"] is not None else "           n/a"
        print(
            f"  {pt['ef_search']:8d} | {pt['recall_at_k']:8.6f} | {pt['mode1_qps']:9.2f} | "
            f"{pt['mode1_mean_ms']:8.4f} | {p99_str} | {ffi_str}"
        )


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for ``hnswlib`` comparison benchmarks."""
    parser = argparse.ArgumentParser(description="hnswlib Comparison Benchmark Runner")
    add_common_compare_args(parser)
    parser.add_argument(
        "--threads",
        type=int,
        default=1,
        help="hnswlib worker thread count passed to set_num_threads (default: 1).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for the ``hnswlib`` comparison benchmark harness."""
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_arg_parser()
    args = parser.parse_args(raw_argv)

    if args.profile_rss_isolated and not args.internal_isolated_child:
        return spawn_isolated_rss_child(Path(__file__), raw_argv)

    ef_search_list = parse_ef_search_list(args.ef_search_list)
    report = run_hnswlib_benchmark(
        dataset=args.dataset,
        synthetic=bool(args.synthetic),
        scale=args.scale,
        queries=args.queries,
        dim=args.dim,
        num_clusters=args.num_clusters,
        k=args.k,
        m=args.m,
        ef_construction=args.ef_construction,
        ef_search_list=ef_search_list,
        threads=args.threads,
        affinity=args.affinity,
        restore_affinity=False,
        build_reps=args.build_reps,
        query_reps=args.query_reps,
        seed=args.seed,
        config_id=args.config_id,
        base_fvecs=args.base_fvecs,
        query_fvecs=args.query_fvecs,
        gt_path=args.gt_path,
        compare_mode=args.compare_mode,
        isolated_process=bool(args.internal_isolated_child),
    )

    if args.json_out is not None:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"[bench-vs-faiss:hnswlib] Wrote JSON report: {out_path}")

    _print_console_summary(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
