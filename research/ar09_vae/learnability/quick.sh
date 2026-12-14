#!/usr/bin/env bash
# Standalone evaluation for one to four frozen VAEs. Run from the repository root.
set -euo pipefail
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1
folder=research/ar09_vae/learnability
python=.venv/bin/python
logs=dev/ar09_vae/learnability
mkdir -p "$logs"
smoke=()
prefix=quick
if [[ "${1:-}" == "--smoke" ]]; then
    smoke=(--smoke)
    prefix=quick_smoke
    shift
fi
if (( $# < 1 || $# > 4 )); then
    echo "Usage: quick.sh [--smoke] MODEL [MODEL ...]" >&2
    exit 2
fi
names=("$@")
declare -A unique_names
for name in "${names[@]}"; do
    [[ "$name" =~ ^([0-9]{4}|flux2|kvae|initial(4|8|16|32)|late((Raw|Weak|Gram|Fixed)P?|Low|Half|Ratio(Half|Double)?|(Raw|Gram|Fixed)Ratio))$ && -z "${unique_names[$name]:-}" ]]
    unique_names[$name]=1
done
"$python" -I -u "$folder/prepare.py" --reference
pids=()
for rank in "${!names[@]}"; do
    name=${names[rank]}
    CUDA_VISIBLE_DEVICES="$rank" "$python" -I -u "$folder/quick.py" "$name" "${smoke[@]}" >"$logs/${prefix}_$name.log" 2>&1 &
    pids+=("$!")
done
result=0
for rank in "${!names[@]}"; do
    name=${names[rank]}
    if ! wait "${pids[rank]}"; then
        tail -c 1500 "$logs/${prefix}_$name.log" >&2
        result=1
    fi
done
if (( result == 0 )); then
    "$python" -I "$folder/quick_report.py" "${smoke[@]}" "${names[@]}"
fi
exit "$result"
