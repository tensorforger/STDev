#!/usr/bin/env bash
# Usage: ./ar7_infra/start_round.sh SLOT [SLOT ...] [--smoke]
# A slot is a run ID (0001) or several run IDs joined by "+" (0003+0004) that run one after another on the same GPU.
# Slot i runs on GPU i; each run trains and then benchmarks. A failed run does not stop the others.
# TRAINING_TIME_LIMIT (timeout duration per training, default 45m) guards against hangs.

set -u

REPOSITORY_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPOSITORY_ROOT"

PYTHON="${PYTHON:-$REPOSITORY_ROOT/.venv/bin/python}"
TRAINING_TIME_LIMIT="${TRAINING_TIME_LIMIT:-45m}"
KILL_GRACE_PERIOD="60s"
NUM_GPUS="$(nvidia-smi --list-gpus | wc -l)"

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
        if [[ ! -f "src/stdev/ar7/runs/run_${run_id}.py" ]]; then
            echo "Missing run file: src/stdev/ar7/runs/run_${run_id}.py" >&2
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
    local log_directory="train_logs/ar7/${run_name}"
    export CUDA_VISIBLE_DEVICES="$2"
    [[ $is_smoke -eq 0 ]] && mkdir -p "$log_directory"

    echo "=== ${run_name}: training on GPU $2 ==="
    timeout --kill-after="$KILL_GRACE_PERIOD" "$TRAINING_TIME_LIMIT" \
        "$PYTHON" -u ar7_infra/run_training.py "$run_id" "${smoke_arguments[@]}" \
        2>&1 | log_output "$run_name" "${log_directory}/train.log"
    local training_status=${PIPESTATUS[0]}
    if [[ $training_status -ne 0 ]]; then
        echo "${run_name}: training FAILED or TIMEOUT (exit ${training_status}), benchmark skipped" >"$status_directory/$run_id"
        return
    fi
    if [[ $is_smoke -eq 1 ]]; then
        echo "${run_name}: ok" >"$status_directory/$run_id"
        return
    fi

    echo "=== ${run_name}: benchmark ==="
    "$PYTHON" -u scripts/run_ar7_benchmark.py "$run_name" 2>&1 | log_output "$run_name" "${log_directory}/benchmark.log"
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
