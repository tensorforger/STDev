#!/usr/bin/env bash
# Run from the repository root. Preparation, smoke and evaluation are untimed.
set -euo pipefail

export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1
folder=research/ar09_vae/learnability
python=.venv/bin/python
logs=dev/ar09_vae/learnability
if [[ -n "${AR09_DIT_COMPARISON:-}" ]]; then
    logs="$("$python" -I -c 'import sys; sys.path.insert(0,sys.argv[1]); from common import SCRATCH;print(SCRATCH)' "$folder")"
fi
mkdir -p "$logs"
mapfile -t names < <("$python" -I -c 'import sys; sys.path.insert(0,sys.argv[1]); from common import VAE_NAMES; print(*VAE_NAMES,sep="\n")' "$folder")
test "${#names[@]}" -eq 4
declare -A running
stop_workers() {
    for pid in "${!running[@]}"; do
        kill "$pid" 2>/dev/null || true
    done
}
trap stop_workers EXIT

run_group() {
    local phase=$1 port=$2 rank log pid done_pid
    local -a arguments
    for rank in 0 1 2 3; do
        log="$logs/${phase}_${names[rank]}.log"
        if [[ "$phase" == prepare ]]; then
            arguments=(prepare.py "${names[rank]}")
            if [[ "$rank" == 1 ]]; then arguments+=(--reference); fi
        else
            arguments=(train.py --rank "$rank" --port "$port")
            if [[ "$phase" == smoke ]]; then arguments+=(--smoke); fi
        fi
        CUDA_VISIBLE_DEVICES="$rank" "$python" -I -u "$folder/${arguments[0]}" "${arguments[@]:1}" >"$log" 2>&1 &
        pid=$!
        running[$pid]=$log
    done
    for rank in 0 1 2 3; do
        if ! wait -n -p done_pid; then
            echo "Failed at ${running[$done_pid]}" >&2
            tail -c 3600 "${running[$done_pid]}" >&2
            unset 'running[$done_pid]'
            exit 1
        fi
        unset 'running[$done_pid]'
    done
    echo "$phase completed"
}
case "${1:-all}" in
    all) run_group prepare 0; run_group smoke 29852; run_group train 29853 ;;
    prepare) run_group prepare 0 ;;
    smoke) run_group smoke 29852 ;;
    train) run_group train 29853 ;;
    *) echo 'Usage: run.sh [all|prepare|smoke|train]' >&2; exit 2 ;;
esac
