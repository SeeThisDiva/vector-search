#!/usr/bin/env bash
# Linux / WSL2 AVX2 + hnswlib + -C target-cpu=native Head-to-Head Runner
#
# Runs matched single-thread (C1, C2, C2-nkp, C3) and multi-thread (C2) benchmarks
# on native Linux ext4 storage with CPU core pinning, performance governor checks,
# verified FAISS AVX2 execution, hnswlib, and both default + native Rust targets.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

SCALE=1000000
DATA_DIR="${HOME}/sift1m"
OUTPUT_DIR="results/compare_linux"
AFFINITY="0x0004"
MT_THREADS="6,16"
SYNTHETIC=0

usage() {
  cat <<'EOF'
Usage: ./bench/scripts/run_linux_compare.sh [OPTIONS]

Options:
  --scale <N>          Base vectors to benchmark (default: 1000000; or e.g. 100000)
  --data-dir <PATH>    Native Linux SIFT1M directory (default: ~/sift1m; rejects /mnt/*)
  --output-dir <PATH>  Output JSON & chart directory (default: results/compare_linux)
  --affinity <MASK>    Hex/decimal single-core affinity mask (default: 0x0004)
  --mt-threads <CSV>   Comma-separated C2 multi-thread counts (default: 6,16)
  --synthetic          Run small offline smoke/benchmark mode with synthetic vectors
  -h, --help           Show this help message
EOF
}

require_arg() {
  if [[ $# -lt 2 ]]; then
    echo "[ERROR] Missing value for option $1" >&2
    usage >&2
    exit 2
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --scale)
      require_arg "$@"
      SCALE="$2"
      shift 2
      ;;
    --data-dir)
      require_arg "$@"
      DATA_DIR="$2"
      shift 2
      ;;
    --output-dir)
      require_arg "$@"
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --affinity)
      require_arg "$@"
      AFFINITY="$2"
      shift 2
      ;;
    --mt-threads)
      require_arg "$@"
      MT_THREADS="$2"
      shift 2
      ;;
    --synthetic)
      SYNTHETIC=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[ERROR] Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if ! [[ "${SCALE}" =~ ^[1-9][0-9]*$ ]]; then
  echo "[ERROR] --scale must be a positive integer, got '${SCALE}'." >&2
  exit 2
fi

cd "${REPO_ROOT}"

# 1. Require Linux
if [[ "$(uname -s)" != "Linux" ]]; then
  echo "[ERROR] This runner must be executed on Linux or WSL2 (detected: $(uname -s))." >&2
  exit 1
fi

# 2. Reject /mnt/* (WSL2 9P filesystem distorts mmap/file I/O timings)
RESOLVED_DATA_DIR="$(readlink -m "${DATA_DIR}")"
if [[ "${SYNTHETIC}" -eq 0 && "${RESOLVED_DATA_DIR}" == /mnt/* ]]; then
  echo "[ERROR] --data-dir '${RESOLVED_DATA_DIR}' is under /mnt/." >&2
  echo "        Copy SIFT1M into native Linux ext4 storage (e.g. ~/sift1m), never /mnt/c/." >&2
  exit 1
fi

# 3. Check required tools: taskset, g++, python3
for tool in cargo python3 taskset g++; do
  if ! command -v "${tool}" >/dev/null 2>&1; then
    echo "[ERROR] Required tool '${tool}' not found in PATH." >&2
    exit 1
  fi
done

# 4. Check AC power & Linux cpufreq scaling_governor
for supply in /sys/class/power_supply/*/online; do
  if [[ -r "${supply}" ]] && grep -qiE "ac|mains|adp" "$(dirname "${supply}")/type" 2>/dev/null; then
    online_val="$(tr -d '[:space:]' < "${supply}")"
    if [[ "${online_val}" != "1" && "${ALLOW_NON_PERF_GOVERNOR:-0}" != "1" ]]; then
      echo "[ERROR] AC power is disconnected (${supply}=${online_val}). Plug in the machine or set ALLOW_NON_PERF_GOVERNOR=1." >&2
      exit 1
    fi
  fi
done

GOV_PATH="/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"
if [[ -r "${GOV_PATH}" ]]; then
  GOV_VAL="$(tr -d '[:space:]' < "${GOV_PATH}")"
  if [[ "${GOV_VAL}" != "performance" && "${ALLOW_NON_PERF_GOVERNOR:-0}" != "1" ]]; then
    echo "[ERROR] CPU scaling governor is '${GOV_VAL}', expected 'performance' (${GOV_PATH})." >&2
    echo "        Switch with: sudo cpupower frequency-set -g performance (or set ALLOW_NON_PERF_GOVERNOR=1)." >&2
    exit 1
  fi
else
  echo "[WARN] cpufreq governor sysfs entry not exposed (e.g., WSL2 VM); relying on host high-performance power plan."
fi

# 5. Verify Python environment (hnswlib + FAISS AVX2)
export PYTHONPATH="${REPO_ROOT}/bench/python"
python3 - <<'PY'
from scripts.benchmark_faiss import collect_faiss_metadata, verify_faiss_avx2
import hnswlib  # noqa: F401

meta = collect_faiss_metadata(threads=1)
verify_faiss_avx2(meta)
print(
    f"[PREFLIGHT] FAISS {meta['version']} SIMD={meta['simd_level_name']} "
    f"(avx2_available={meta['avx2_available']}) | hnswlib={getattr(hnswlib, '__version__', 'unknown')}"
)
PY

# 6. Build default Rust and -C target-cpu=native Rust binaries
echo "[BUILD] Building default target bench-vs-faiss..."
cargo build --release -p vector-search-bench --bin bench-vs-faiss
RUST_DEFAULT_BIN="${REPO_ROOT}/target/release/bench-vs-faiss"

echo "[BUILD] Building -C target-cpu=native bench-vs-faiss..."
CARGO_TARGET_DIR="${REPO_ROOT}/target/native" \
  RUSTFLAGS="-C target-cpu=native" \
  cargo build --release -p vector-search-bench --bin bench-vs-faiss
RUST_NATIVE_BIN="${REPO_ROOT}/target/native/release/bench-vs-faiss"

# Map hex affinity mask to taskset hex string and pin CPU count for single-thread runs
export VECTOR_SEARCH_AFFINITY_MASK="${AFFINITY}"
mkdir -p "${OUTPUT_DIR}"

DATASET_ARGS=(--dataset sift1m --scale "${SCALE}")
if [[ "${SYNTHETIC}" -eq 1 ]]; then
  DATASET_ARGS=(--synthetic --scale "${SCALE}" --queries 100 --dim 32)
else
  BASE_FVECS="${RESOLVED_DATA_DIR}/sift_base.fvecs"
  QUERY_FVECS="${RESOLVED_DATA_DIR}/sift_query.fvecs"
  GT_IVECS="${RESOLVED_DATA_DIR}/sift_groundtruth.ivecs"
  if [[ ! -f "${BASE_FVECS}" || ! -f "${QUERY_FVECS}" ]]; then
    echo "[ERROR] Missing SIFT files in '${RESOLVED_DATA_DIR}'." >&2
    exit 1
  fi
  DATASET_ARGS=(--dataset sift1m --base-fvecs "${BASE_FVECS}" --query-fvecs "${QUERY_FVECS}" --scale "${SCALE}")
  if [[ "${SCALE}" -eq 1000000 && -f "${GT_IVECS}" ]]; then
    DATASET_ARGS+=(--gt-path "${GT_IVECS}")
  fi
fi

run_pinned_single() {
  local label="$1"
  shift
  echo "[RUN] ${label}"
  taskset "${AFFINITY}" "$@"
}

# 7. Single-thread suite (C1, C2, C2-nkp, C3)
for cfg in "C1 8 100" "C2 16 100" "C3 32 200"; do
  read -r CID M EFC <<< "${cfg}"
  run_pinned_single "rust ${CID} (N=${SCALE})" \
    "${RUST_DEFAULT_BIN}" "${DATASET_ARGS[@]}" --m "${M}" --ef-construction "${EFC}" \
    --config-id "${CID}" --engine-label rust --compare-mode single --threads 1 \
    --profile-rss-isolated --json-out "${OUTPUT_DIR}/rust_n${SCALE}_${CID}.json"

  run_pinned_single "rust-native ${CID} (N=${SCALE})" \
    "${RUST_NATIVE_BIN}" "${DATASET_ARGS[@]}" --m "${M}" --ef-construction "${EFC}" \
    --config-id "${CID}" --engine-label rust-native --compare-mode single --threads 1 \
    --profile-rss-isolated --json-out "${OUTPUT_DIR}/rust_native_n${SCALE}_${CID}.json"

  run_pinned_single "faiss-avx2 ${CID} (N=${SCALE})" \
    python3 bench/python/scripts/benchmark_faiss.py "${DATASET_ARGS[@]}" --m "${M}" --ef-construction "${EFC}" \
    --compare-mode single --threads 1 --require-avx2 --affinity "${AFFINITY}" \
    --profile-rss-isolated --json-out "${OUTPUT_DIR}/faiss_n${SCALE}_${CID}.json"

  run_pinned_single "hnswlib ${CID} (N=${SCALE})" \
    python3 bench/python/scripts/benchmark_hnswlib.py "${DATASET_ARGS[@]}" --m "${M}" --ef-construction "${EFC}" \
    --config-id "${CID}" --compare-mode single --threads 1 --affinity "${AFFINITY}" \
    --profile-rss-isolated --json-out "${OUTPUT_DIR}/hnswlib_n${SCALE}_${CID}.json"
done

# C2-nkp (Rust matched no-backfill shrink rule)
run_pinned_single "rust C2-nkp (N=${SCALE})" \
  "${RUST_DEFAULT_BIN}" "${DATASET_ARGS[@]}" --m 16 --ef-construction 100 \
  --no-keep-pruned-shrink --config-id C2-nkp --engine-label rust --compare-mode single --threads 1 \
  --profile-rss-isolated --json-out "${OUTPUT_DIR}/rust_n${SCALE}_C2-nkp.json"

run_pinned_single "rust-native C2-nkp (N=${SCALE})" \
  "${RUST_NATIVE_BIN}" "${DATASET_ARGS[@]}" --m 16 --ef-construction 100 \
  --no-keep-pruned-shrink --config-id C2-nkp --engine-label rust-native --compare-mode single --threads 1 \
  --profile-rss-isolated --json-out "${OUTPUT_DIR}/rust_native_n${SCALE}_C2-nkp.json"

# 8. Multi-thread C2 suite
IFS=',' read -ra MT_LIST <<< "${MT_THREADS}"
for T in "${MT_LIST[@]}"; do
  T_TRIM="$(echo "${T}" | tr -d '[:space:]')"
  [[ -z "${T_TRIM}" ]] && continue
  echo "[RUN] Multi-thread C2 T=${T_TRIM}"
  "${RUST_DEFAULT_BIN}" "${DATASET_ARGS[@]}" --m 16 --ef-construction 100 \
    --config-id C2 --engine-label rust --compare-mode multithread --threads "${T_TRIM}" \
    --profile-rss-isolated --json-out "${OUTPUT_DIR}/rust_n${SCALE}_C2_t${T_TRIM}.json"

  "${RUST_NATIVE_BIN}" "${DATASET_ARGS[@]}" --m 16 --ef-construction 100 \
    --config-id C2 --engine-label rust-native --compare-mode multithread --threads "${T_TRIM}" \
    --profile-rss-isolated --json-out "${OUTPUT_DIR}/rust_native_n${SCALE}_C2_t${T_TRIM}.json"

  python3 bench/python/scripts/benchmark_faiss.py "${DATASET_ARGS[@]}" --m 16 --ef-construction 100 \
    --compare-mode multithread --threads "${T_TRIM}" --require-avx2 \
    --profile-rss-isolated --json-out "${OUTPUT_DIR}/faiss_n${SCALE}_C2_t${T_TRIM}.json"

  python3 bench/python/scripts/benchmark_hnswlib.py "${DATASET_ARGS[@]}" --m 16 --ef-construction 100 \
    --config-id C2 --compare-mode multithread --threads "${T_TRIM}" \
    --profile-rss-isolated --json-out "${OUTPUT_DIR}/hnswlib_n${SCALE}_C2_t${T_TRIM}.json"
done

# 9. Generate comparison plots
python3 bench/python/scripts/plot_compare.py --results-dir "${OUTPUT_DIR}" --output-dir "${OUTPUT_DIR}"
echo "[DONE] Linux AVX2 comparison artifacts written to ${OUTPUT_DIR}"
