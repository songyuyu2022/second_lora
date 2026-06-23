#!/usr/bin/env bash
set -euo pipefail

echo ">>> Activating virtual environment..."
VENV_FOUND=0
for p in "./.venv/bin/activate" "./venv/bin/activate"; do
  if [[ -f "$p" ]]; then
    # shellcheck disable=SC1090
    source "$p"
    VENV_FOUND=1
    break
  fi
done
if [[ "$VENV_FOUND" -eq 0 ]]; then
  echo "[WARNING] Virtual environment not found. Assuming Python is in PATH."
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
echo ">>> Project root = $ROOT"

# ================================================================
# Global environment
# ================================================================
export COMM_SIM_DIR="${COMM_SIM_DIR:-comm_sim}"
export INSTANCES_FILE="${INSTANCES_FILE:-instances.json}"
export FUNC_MAP_FILE="${FUNC_MAP_FILE:-func_map.json}"

# Single GPU setting
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export DEVICE="${DEVICE:-cuda}"
export AMP_ENABLED="${AMP_ENABLED:-1}"
export AMP_DTYPE="${AMP_DTYPE:-bf16}"
export SERIALIZE_TENSORS="${SERIALIZE_TENSORS:-0}"

# Execution mode
export USE_HTTP_EXEC="${USE_HTTP_EXEC:-0}"
export LOCAL_COMPUTE="${LOCAL_COMPUTE:-1}"
export FAST_LOCAL_BYPASS_COMM="${FAST_LOCAL_BYPASS_COMM:-1}"

# Serverless/network simulation
export DEFAULT_NET_LATENCY_MS="${DEFAULT_NET_LATENCY_MS:-50.0}"
export USE_TRACE_CALIB="${USE_TRACE_CALIB:-1}"
export LOCAL_OOM_PROB="${LOCAL_OOM_PROB:-0.01}"
export LOCAL_BUSY_PROB="${LOCAL_BUSY_PROB:-0.00}"
export RETRY_BACKOFF_MS="${RETRY_BACKOFF_MS:-5}"
export RETRY_BACKOFF_MAX_MS="${RETRY_BACKOFF_MAX_MS:-50}"
export MIN_NET_LATENCY_RATIO="${MIN_NET_LATENCY_RATIO:-0.05}"

# Cold start / eviction
export KEEP_ALIVE_MS="${KEEP_ALIVE_MS:-1000}"
export EVICTION_BASE_PROB="${EVICTION_BASE_PROB:-0.09}"
export EVICTION_TAU_MS="${EVICTION_TAU_MS:-3000}"
export COLD_EXPERT_LOAD_MS="${COLD_EXPERT_LOAD_MS:-400}"

# Workload/model pressure
export NUM_EXPERTS="${NUM_EXPERTS:-16}"
export TOP_K="${TOP_K:-2}"
export SEQ_LEN="${SEQ_LEN:-512}"
export MICRO_BATCH="${MICRO_BATCH:-8}"
export BATCH_SIZE="${BATCH_SIZE:-16}"
export MAX_INFLIGHT_MICROBATCH="${MAX_INFLIGHT_MICROBATCH:-2}"
export MAX_INFLIGHT_EXPERT="${MAX_INFLIGHT_EXPERT:-4}"
export EXP_MAX_CONCURRENCY="${EXP_MAX_CONCURRENCY:-4}"
export HOT_PROB="${HOT_PROB:-0.40}"
export WARM_PROB="${WARM_PROB:-0.25}"
export HOTSPOT_DRIFT_EVERY="${HOTSPOT_DRIFT_EVERY:-20}"
export EMB_DIM="${EMB_DIM:-768}"
export GRAD_CLIP_NORM="${GRAD_CLIP_NORM:-1.0}"

# Hot/cold policy.
# IMPORTANT: HEATMAP_DECAY should match the paper formula:
# H_e(t) = alpha * H_e(t-1) + (1-alpha) * c_e(t)
# Larger alpha means smoother heat estimation.
export HOTSET_SIZE="${HOTSET_SIZE:-2}"
export HOT_ENTER_P="${HOT_ENTER_P:-0.55}"
export HOT_EXIT_P="${HOT_EXIT_P:-0.45}"
export HOT_MIN_STAY_STEPS="${HOT_MIN_STAY_STEPS:-8}"
export HEATMAP_UPDATE_EVERY="${HEATMAP_UPDATE_EVERY:-1}"
export HEATMAP_DECAY="${HEATMAP_DECAY:-0.95}"
export HEATMAP_TREND_DECAY="${HEATMAP_TREND_DECAY:-0.85}"
export COLD_ACC_STEPS="${COLD_ACC_STEPS:-5}"

# NSGA-II defaults for sensitivity study.
# Make sure nsga2_bw.py reads these environment variables.
export NSGA_POP_SIZE="${NSGA_POP_SIZE:-24}"
export NSGA_GENERATIONS="${NSGA_GENERATIONS:-8}"
export NSGA_MUTATION_PROB="${NSGA_MUTATION_PROB:-0.15}"
export NSGA_CROSSOVER_PROB="${NSGA_CROSSOVER_PROB:-0.80}"

# Metrics / predictor monitoring
export ACC_EVERY="${ACC_EVERY:-1}"
export ACC_FILL_NAN="${ACC_FILL_NAN:-0}"
export PRED_TARGET="${PRED_TARGET:-nocold}"
export PRED_MONITOR_WINDOW="${PRED_MONITOR_WINDOW:-200}"
export MAX_STEPS="${MAX_STEPS:-500}"
export MAX_GPU_COMPUTE_MS="${MAX_GPU_COMPUTE_MS:-800.0}"

export LR_PRE="${LR_PRE:-3e-4}"
export LR_POST="${LR_POST:-3e-4}"
export LR_EXP="${LR_EXP:-3e-4}"

export NN_TRUST_WARMUP="${NN_TRUST_WARMUP:-60}"
export NN_TRUST_R2_TH="${NN_TRUST_R2_TH:-0.20}"
export NN_TRUST_MAE_TH="${NN_TRUST_MAE_TH:-200.0}"
export NN_CLIP_LO="${NN_CLIP_LO:-0.6}"
export NN_CLIP_HI="${NN_CLIP_HI:-1.6}"

# ================================================================
# Result directory
# ================================================================
RESULT_ROOT="$ROOT/results"
mkdir -p "$RESULT_ROOT"

# You can reuse an existing result directory when补跑 missing modes.
# Example:
#   RUN_DIR_OVERRIDE=/path/to/results/2026-xx-xx_xx-xx-xx bash run_local.sh
if [[ -n "${RUN_DIR_OVERRIDE:-}" ]]; then
  RUN_DIR="$RUN_DIR_OVERRIDE"
else
  TS="$(date +%F_%H-%M-%S)"
  RUN_DIR="$RESULT_ROOT/$TS"
fi
mkdir -p "$RUN_DIR"

echo ">>> Results will be saved to:"
echo "    $RUN_DIR"

# ================================================================
# Experiment mode groups
# ================================================================
FULL_MODE="full"

ABLATION_MODES=(
  "no_hotcold"
  "no_nsga"
  "no_online"
  "no_heuristic"
)

BASELINE_MODES=(
  "round_robin"
  "random"
  "greedy"
  "bsp"
  "asp"
  "ssp"
)

# You can edit this line for quick custom tests.
CUSTOM_MODES=(
  "full"
  "no_nsga"
  "no_online"
  "no_heuristic"
  "greedy"
  "bsp"
  "asp"
)

# ================================================================
# Menu
# ================================================================
echo "================================================"
echo " Serverless MoE Local Simulation"
echo " Multi-Seed + Camera-ready Experiment Runner"
echo "================================================"
echo " [1] Run Ours (Full)"
echo " [2] Run Ablations"
echo " [3] Run Baselines"
echo " [4] Run ALL Main Paper Set"
echo " [5] Run Parameter Sensitivity"
echo " [6] Run Bounded-Staleness / Convergence Check"
echo " [7] Run Communication Pressure Stress"
echo " [8] Run Scale Stress"
echo " [9] Run Custom Modes"
echo " [10] Run Missing Main-Set Modes: seed=1 / no_online + no_heuristic"
echo "================================================"
echo " [S] Single seed"
echo " [M] Multi-seed (0,1,2)"
echo " [M5] Multi-seed (0,1,2,3,4)"
echo "================================================"

read -r -p "Enter choice (e.g. 4 M): " choice
read -r exp_choice seed_mode <<<"$choice"
seed_mode="${seed_mode:-M}"
seed_mode="$(echo "$seed_mode" | tr '[:lower:]' '[:upper:]')"

if [[ "$seed_mode" == "S" ]]; then
  read -r -p "Enter SEED (default 0): " seed_in
  seed_in="${seed_in:-0}"
  SEEDS=("$seed_in")
elif [[ "$seed_mode" == "M5" ]]; then
  SEEDS=(0 1 2 3 4)
else
  SEEDS=(0 1 2)
fi

# Option 10 is a fixed补跑 task for the missing 4M results.
# It always runs seed=1 only, no matter what seed mode is entered.
if [[ "${exp_choice}" == "10" ]]; then
  SEEDS=(1)
fi

# ================================================================
# Helpers
# ================================================================
cleanup_data() {
  if [[ -d "$COMM_SIM_DIR" ]]; then
    rm -rf "$COMM_SIM_DIR" || true
  fi
  find . -type d -name "__pycache__" -prune -exec rm -rf {} + 2>/dev/null || true
  sleep 0.2
}

sanitize_tag() {
  local raw="$1"
  echo "$raw" | sed 's/[^A-Za-z0-9_.-]/_/g'
}

run_controller() {
  local etype="$1"
  local mode="$2"
  local seed="$3"
  local tag="${4:-}"

  export SEED="$seed"
  cleanup_data

  local subdir="$RUN_DIR/$etype"
  mkdir -p "$subdir"

  local suffix=""
  if [[ -n "$tag" ]]; then
    suffix="_$(sanitize_tag "$tag")"
  fi

  if [[ "$etype" == "baseline" ]]; then
    export EXPERIMENT_TYPE="baseline"
    export BASELINE_MODE="$mode"
    unset ABLATION_MODE || true
    export METRICS_FILE="$subdir/metrics_baseline_${mode}_seed${seed}${suffix}.csv"
  else
    export EXPERIMENT_TYPE="ablation"
    export ABLATION_MODE="$mode"
    unset BASELINE_MODE || true
    export METRICS_FILE="$subdir/metrics_${mode}_seed${seed}${suffix}.csv"
  fi

  local log_file="$subdir/log_${etype}_${mode}_seed${seed}${suffix}.txt"

  echo ">>> Running $etype / $mode / seed=$seed / tag=${tag:-none}"
  echo ">>> Output: $METRICS_FILE"
  echo ">>> Log:    $log_file"

  python controller.py 2>&1 | tee "$log_file"

  echo ">>> Finished $etype / $mode / seed=$seed / tag=${tag:-none}"
  echo "------------------------------------------------"
}

declare -A ENV_SNAPSHOT

capture_env() {
  ENV_SNAPSHOT=()
  for k in "$@"; do
    if [[ -v "$k" ]]; then
      ENV_SNAPSHOT["$k"]="${!k}"
    else
      ENV_SNAPSHOT["$k"]="__UNSET__"
    fi
  done
}

restore_env() {
  for k in "${!ENV_SNAPSHOT[@]}"; do
    if [[ "${ENV_SNAPSHOT[$k]}" == "__UNSET__" ]]; then
      unset "$k" || true
    else
      export "$k=${ENV_SNAPSHOT[$k]}"
    fi
  done
}

regenerate_instances_if_possible() {
  if [[ -f "generate_instances.py" ]]; then
    echo ">>> Regenerating instances.json with current env..."
    python generate_instances.py
  else
    echo "[WARNING] generate_instances.py not found. Skip instance regeneration."
  fi
}

run_full() {
  local seed="$1"
  run_controller "ablation" "$FULL_MODE" "$seed"
}

run_ablations() {
  local seed="$1"
  for m in "${ABLATION_MODES[@]}"; do
    run_controller "ablation" "$m" "$seed"
  done
}

run_baselines() {
  local seed="$1"
  for m in "${BASELINE_MODES[@]}"; do
    run_controller "baseline" "$m" "$seed"
  done
}

run_main_paper_set() {
  local seed="$1"
  run_full "$seed"
  run_baselines "$seed"
  run_ablations "$seed"
}

run_custom() {
  local seed="$1"
  for m in "${CUSTOM_MODES[@]}"; do
    case "$m" in
      round_robin|random|greedy|bsp|asp|ssp)
        run_controller "baseline" "$m" "$seed"
        ;;
      *)
        run_controller "ablation" "$m" "$seed"
        ;;
    esac
  done
}

run_sensitivity() {
  local seed="$1"

  capture_env HEATMAP_DECAY HOTSET_SIZE COLD_ACC_STEPS NSGA_POP_SIZE NSGA_GENERATIONS

  for v in 0.90 0.95 0.97 0.99; do
    restore_env
    export HEATMAP_DECAY="$v"
    run_controller "ablation" "$FULL_MODE" "$seed" "sens_decay_${v}"
  done

  for v in 1 2 4 8; do
    restore_env
    export HOTSET_SIZE="$v"
    run_controller "ablation" "$FULL_MODE" "$seed" "sens_hotk_${v}"
  done

  for v in 2 4 8 16; do
    restore_env
    export COLD_ACC_STEPS="$v"
    run_controller "ablation" "$FULL_MODE" "$seed" "sens_acc_${v}"
  done

  for v in 12 24 48; do
    restore_env
    export NSGA_POP_SIZE="$v"
    run_controller "ablation" "$FULL_MODE" "$seed" "sens_pop_${v}"
  done

  for v in 4 8 16; do
    restore_env
    export NSGA_GENERATIONS="$v"
    run_controller "ablation" "$FULL_MODE" "$seed" "sens_gen_${v}"
  done

  restore_env
}

run_bounded_staleness() {
  local seed="$1"

  capture_env COLD_ACC_STEPS

  # Synchronous/asynchronous reference methods.
  for m in bsp ssp asp; do
    run_controller "baseline" "$m" "$seed" "staleness_ref"
  done

  # HeatMoE under different cold-expert accumulation intervals.
  for v in 2 4 8 16; do
    restore_env
    export COLD_ACC_STEPS="$v"
    run_controller "ablation" "$FULL_MODE" "$seed" "staleness_acc_${v}"
  done

  restore_env
}

run_comm_pressure() {
  local seed="$1"

  capture_env DEFAULT_NET_LATENCY_MS COLD_STORAGE_MS COLD_NET_MUL HOT_NET_MUL

  # name net_latency cold_storage cold_multiplier
  local settings=(
    "normal 50 12 2.0"
    "medium 80 30 3.0"
    "high 120 60 5.0"
  )

  for row in "${settings[@]}"; do
    read -r name net cold mul <<<"$row"
    restore_env

    export DEFAULT_NET_LATENCY_MS="$net"
    export COLD_STORAGE_MS="$cold"
    export COLD_NET_MUL="$mul"

    run_controller "ablation" "$FULL_MODE" "$seed" "comm_${name}"
    run_controller "ablation" "no_hotcold" "$seed" "comm_${name}"
    run_controller "baseline" "greedy" "$seed" "comm_${name}"
    run_controller "baseline" "bsp" "$seed" "comm_${name}"
    run_controller "baseline" "asp" "$seed" "comm_${name}"
  done

  restore_env
}

run_scale_stress() {
  local seed="$1"

  capture_env NUM_EXPERTS EMB_DIM SEQ_LEN BATCH_SIZE MICRO_BATCH DEFAULT_NET_LATENCY_MS COLD_STORAGE_MS COLD_NET_MUL HOTSET_SIZE

  # name experts emb_dim seq_len batch micro_batch net cold_storage cold_mul hotset
  local settings=(
    "s16 16 768 512 16 8 50 12 2.0 2"
    "s32 32 512 768 12 4 80 30 3.0 4"
    "s64 64 384 512 8 2 120 60 5.0 8"
  )

  for row in "${settings[@]}"; do
    read -r name experts emb seq batch micro net cold mul hotk <<<"$row"
    restore_env

    export NUM_EXPERTS="$experts"
    export EMB_DIM="$emb"
    export SEQ_LEN="$seq"
    export BATCH_SIZE="$batch"
    export MICRO_BATCH="$micro"
    export DEFAULT_NET_LATENCY_MS="$net"
    export COLD_STORAGE_MS="$cold"
    export COLD_NET_MUL="$mul"
    export HOTSET_SIZE="$hotk"

    regenerate_instances_if_possible

    run_controller "ablation" "$FULL_MODE" "$seed" "scale_${name}"
    run_controller "ablation" "no_hotcold" "$seed" "scale_${name}"
    run_controller "baseline" "greedy" "$seed" "scale_${name}"
    run_controller "baseline" "bsp" "$seed" "scale_${name}"
    run_controller "baseline" "asp" "$seed" "scale_${name}"
  done

  restore_env
  regenerate_instances_if_possible
}

run_missing_seed1_main_set() {
  # Only补跑 the missing 4M main-paper-set ablations:
  # seed=1 / no_online + no_heuristic.
  local seed="1"

  echo ">>>补跑 missing main-set ablations only:"
  echo ">>>   seed=$seed / no_online"
  echo ">>>   seed=$seed / no_heuristic"

  run_controller "ablation" "no_online" "$seed"
  run_controller "ablation" "no_heuristic" "$seed"
}

run_choice() {
  local c="$1"
  local seed="$2"

  case "$c" in
    "1")
      run_full "$seed"
      ;;
    "2")
      run_ablations "$seed"
      ;;
    "3")
      run_baselines "$seed"
      ;;
    "4")
      run_main_paper_set "$seed"
      ;;
    "5")
      run_sensitivity "$seed"
      ;;
    "6")
      run_bounded_staleness "$seed"
      ;;
    "7")
      run_comm_pressure "$seed"
      ;;
    "8")
      run_scale_stress "$seed"
      ;;
    "9")
      run_custom "$seed"
      ;;
    "10")
      run_missing_seed1_main_set
      ;;
    *)
      echo "Invalid selection: $c"
      exit 1
      ;;
  esac
}

# ================================================================
# Execute
# ================================================================
for s in "${SEEDS[@]}"; do
  echo "=============================="
  echo " Running seed = $s"
  echo "=============================="
  run_choice "$exp_choice" "$s"
done

echo "All runs finished."
echo "Results saved under:"
echo "  $RUN_DIR"

# Optional aggregation if available.
if [[ -f "tools/aggregate_results.py" ]]; then
  echo ">>> Aggregating results..."
  python tools/aggregate_results.py --root "$RUN_DIR" --out "$RUN_DIR/summary" || true
  echo ">>> Summary saved under: $RUN_DIR/summary"
else
  echo "[INFO] tools/aggregate_results.py not found. Skip aggregation."
fi
