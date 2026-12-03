#!/usr/bin/env bash
# Runs one research round: every run trains and is then benchmarked; slots execute in parallel, slot i on GPU i.
#
# Usage: research/infra/start_round.sh PHASE SLOT [SLOT ...] [--smoke]
#   PHASE  directory name under research/, e.g. ar03_flux2 (must contain phase.sh)
#   SLOT   a run ID (0007) or several IDs joined by "+" (0007+0008), run one after another on the same GPU
#   --smoke  few steps, no benchmark cache preparation, no logs written
# Environment: TRAINING_TIME_LIMIT (timeout duration per training, default from phase.sh), PYTHON.
#
# research/<phase>/phase.sh defines:
#   DEFAULT_TRAINING_TIME_LIMIT   e.g. 35m
#   phase_train RUN_FILE [--smoke]       optional, default: research/infra/train_run.py
#   phase_benchmark RUN_FILE [--smoke]   required
#   phase_prepare                        optional, fills shared benchmark caches once before parallel benchmarks
# Logs: outputs/research/<phase>/<run>/logs/{train,benchmark}.log. A failed run does not stop the others.

set -u

REPOSITORY_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPOSITORY_ROOT"

PHASE="${1:-}"
shift || true
PHASE_DIRECTORY="research/${PHASE}"
if [[ -z "$PHASE" || ! -f "${PHASE_DIRECTORY}/phase.sh" ]]; then
    echo "Usage: $0 PHASE SLOT [SLOT ...] [--smoke]; ${PHASE_DIRECTORY}/phase.sh not found" >&2
    exit 2
fi

PYTHON="${PYTHON:-$REPOSITORY_ROOT/.venv/bin/python}"
KILL_GRACE_PERIOD="60s"
NUM_GPUS="$(nvidia-smi --list-gpus | wc -l)"

phase_train() {
    "$PYTHON" -u research/infra/train_run.py "$@"
}
phase_prepare() {
    :
}
# shellcheck source=/dev/null
source "${PHASE_DIRECTORY}/phase.sh"
TRAINING_TIME_LIMIT="${TRAINING_TIME_LIMIT:-${DEFAULT_TRAINING_TIME_LIMIT:-35m}}"
export -f phase_train phase_benchmark
export PYTHON

slots=()
smoke_arguments=()
is_smoke=0
for argument in "$@"; do
    if [[ "$argument" == "--smoke" ]]; then
        smoke_arguments=(--smoke)
        is_smoke=1
    elif [[ "$argument" =~ ^[0-9]{4}(\+[0-9]{4})*$ ]]; then
        slots+=("$argument")
    else
        echo "Unknown argument: $argument" >&2
        exit 2
    fi
done

if [[ ${#slots[@]} -eq 0 || ${#slots[@]} -gt $NUM_GPUS ]]; then
    echo "Need 1..${NUM_GPUS} slots" >&2
    exit 2
fi

for slot in "${slots[@]}"; do
    for run_id in ${slot//+/ }; do
        if [[ ! -f "${PHASE_DIRECTORY}/runs/run_${run_id}.py" ]]; then
            echo "Missing run file: ${PHASE_DIRECTORY}/runs/run_${run_id}.py" >&2
            exit 2
        fi
    done
done

status_directory="$(mktemp -d)"
trap 'rm -rf "$status_directory"' EXIT

log_output() {
    if [[ $is_smoke -eq 1 ]]; then
        sed -u "s/^/[$1] /"
    else
        tee "$2" | sed -u "s/^/[$1] /"
    fi
}

# Usage: execute_run RUN_ID GPU_INDEX
execute_run() {
    local run_id="$1"
    local run_name="run_${run_id}"
    local run_file="${PHASE_DIRECTORY}/runs/${run_name}.py"
    local log_directory="outputs/research/${PHASE}/${run_name}/logs"
    export CUDA_VISIBLE_DEVICES="$2"
    [[ $is_smoke -eq 0 ]] && mkdir -p "$log_directory"

    echo "=== ${run_name}: training on GPU $2 ==="
    timeout --kill-after="$KILL_GRACE_PERIOD" "$TRAINING_TIME_LIMIT" \
        bash -c 'phase_train "$@"' _ "$run_file" "${smoke_arguments[@]}" \
        2>&1 | log_output "$run_name" "${log_directory}/train.log"
    local training_status=${PIPESTATUS[0]}
    if [[ $training_status -eq 124 || $training_status -eq 137 ]]; then
        echo "${run_name}: training TIMEOUT (exit ${training_status}), benchmark skipped" >"$status_directory/$run_id"
        return
    elif [[ $training_status -ne 0 ]]; then
        echo "${run_name}: training FAILED (exit ${training_status}), benchmark skipped" >"$status_directory/$run_id"
        return
    fi

    echo "=== ${run_name}: benchmark ==="
    phase_benchmark "$run_file" "${smoke_arguments[@]}" 2>&1 | log_output "$run_name" "${log_directory}/benchmark.log"
    local benchmark_status=${PIPESTATUS[0]}
    if [[ $benchmark_status -ne 0 ]]; then
        echo "${run_name}: training ok, benchmark FAILED (exit ${benchmark_status})" >"$status_directory/$run_id"
    else
        echo "${run_name}: ok" >"$status_directory/$run_id"
    fi
}

execute_slot() {
    local slot="$1"
    local gpu_index="$2"
    for run_id in ${slot//+/ }; do
        execute_run "$run_id" "$gpu_index"
    done
}

if [[ $is_smoke -eq 0 ]]; then
    echo "=== Preparing benchmark cache ==="
    CUDA_VISIBLE_DEVICES=0 phase_prepare || exit 1
fi

for gpu_index in "${!slots[@]}"; do
    execute_slot "${slots[$gpu_index]}" "$gpu_index" &
done
wait

round_failed=0
echo "=== Round summary ==="
for slot in "${slots[@]}"; do
    for run_id in ${slot//+/ }; do
        outcome="$(cat "$status_directory/$run_id" 2>/dev/null || echo "run_${run_id}: no status (crashed)")"
        echo "$outcome"
        [[ "$outcome" == *": ok" ]] || round_failed=1
    done
done
exit $round_failed
