"""Exact brute-force ground truth reference & recall evaluation harness."""

from vs_ref.benchmark import run_exact_benchmark
from vs_ref.dataset import (
    generate_synthetic_sift,
    read_fvecs,
    read_fvecs_prefix,
    read_ivecs,
    read_ivecs_prefix,
    write_fvecs,
    write_ivecs,
)
from vs_ref.exact_knn import ExactKNN
from vs_ref.recall import (
    compute_recall_at_k,
    evaluate_recall_summary,
    verify_self_recall,
)

__all__ = [
    "ExactKNN",
    "compute_recall_at_k",
    "evaluate_recall_summary",
    "generate_synthetic_sift",
    "read_fvecs",
    "read_fvecs_prefix",
    "read_ivecs",
    "read_ivecs_prefix",
    "run_exact_benchmark",
    "verify_self_recall",
    "write_fvecs",
    "write_ivecs",
]
