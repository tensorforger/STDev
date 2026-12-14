#!/usr/bin/env bash
# Run both channel transforms per VAE, using two GPUs per frozen VAE.
set -euo pipefail
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1
folder=research/ar09_vae/learnability
python=.venv/bin/python
logs=dev/ar09_vae/learnability
mkdir -p "$logs"
smoke=()
prefix=spatial
if [[ "${1:-}" == "--smoke" ]]; then
    smoke=(--smoke)
    prefix=spatial_smoke
    shift
fi
(( $# == 1 || $# == 2 ))
[[ "$1" != "${2:-}" ]]
pids=()
names=()
for name in "$@"; do
    [[ "$name" =~ ^([0-9]{4}|flux2|kvae)$ ]]
    for mode in smooth rough; do
        CUDA_VISIBLE_DEVICES="${#pids[@]}" "$python" -I -u "$folder/spatial.py" "$name" "$mode" "${smoke[@]}" >"$logs/${prefix}_$name$mode.log" 2>&1 &
        pids+=("$!")
        names+=("$name$mode")
    done
done
failed=0
for rank in "${!names[@]}"; do
    if ! wait "${pids[rank]}"; then
        tail -c 1900 "$logs/${prefix}_${names[rank]}.log" >&2
        failed=1
    fi
done
if [[ $failed == 1 ]]; then exit 1;fi
if [[ ${#smoke[@]} == 1 ]]; then
    "$python" -I "$folder/quick_report.py" --smoke "${names[@]}"
else
    for name in "$@";do
        "$python" -I "$folder/quick_report.py" --compare-to "$name" "${name}smooth" "${name}rough"
        "$python" -I "$folder/quick_report.py" --compare-to "${name}rough" "${name}smooth"
    done
fi
