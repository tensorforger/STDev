#!/usr/bin/env bash
# Independent frozen VAE experiments on 128² to 256² transparent layers.
set -euo pipefail
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1
options=()
while [[ $# -gt 0 && $1 == --* ]]; do
    case "$1" in
        --smoke|--matched) options+=("$1"); shift ;;
        --seed|--decoder) options+=("$1" "$2"); shift 2 ;;
        *) echo "Unexpected option $1"; exit 2 ;;
    esac
done
(( $# >=1 && $# <=4 )) || exit 2
names=("$@")
declare -A used
for name in "${names[@]}"; do
    [[ "$name" =~ ^([0-9]{4}|ming|bicubic)$ && -z "${used[$name]:-}" ]] || exit 2
    used["$name"]=1
done
pids=()
for rank in "${!names[@]}"; do
    name="${names[$rank]}"
    (
        CUDA_VISIBLE_DEVICES="$rank" .venv/bin/python -I -u research/ar10_rgba/steppe/run_layers.py "$name" "${options[@]}" 2>&1 | sed -u "s/^/[$name] /"
    ) &
    pids+=("$!")
done
result=0
for pid in "${pids[@]}"; do
    wait "$pid" || result=1
done
exit "$result"
