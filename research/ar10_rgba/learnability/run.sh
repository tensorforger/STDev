#!/usr/bin/env bash
# One independent evaluation worker per candidate, from the repository root.
set -euo pipefail
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1
python=.venv/bin/python
folder=research/ar10_rgba/learnability
task="${1:?Use photo, layers, both, response, updates or replay as the first argument}"
shift
options=()
smoke=0
while [[ "$#" -gt 0 && "$1" == --* ]]; do
    case "$1" in
        --smoke) options+=("$1"); smoke=1; shift ;;
        --color-only|--smoke-weights) options+=("$1"); shift ;;
        --seed|--seconds|--updates) options+=("$1" "$2"); shift 2 ;;
        *) echo "Unexpected option $1"; exit 2 ;;
    esac
done
case "$task" in
    both) tasks=(layers photo) ;;
    photo|layers|response|updates|replay) tasks=("$task") ;;
    *) exit 2 ;;
esac
(( $# >= 1 && $# <= 4 )) || exit 2
names=("$@")
declare -A used
for name in "${names[@]}"; do
    [[ "$name" =~ ^([0-9]{4}|ming|full)$ && -z "${used[$name]:-}" ]] || exit 2
    used["$name"]=1
done
if [[ $smoke -eq 0 && ( "$task" == layers || "$task" == both ) && ! -f data/cache/benchmarks/rgba_generation_v1/training-reference.json ]]; then
    CUDA_VISIBLE_DEVICES=0 "$python" -I -u "$folder/scores.py"
fi
photos=data/cache/benchmarks/ar09_imagenette_128
if [[ ( "$task" == photo || "$task" == both ) && ( ! -f "$photos/features.pt" || ! -f "$photos/reference.json" || ! -f "$photos/fid_val_3925.pt" ) ]]; then
    CUDA_VISIBLE_DEVICES=0 "$python" -I -u "$folder/scores.py" --photos
fi
for test in "${tasks[@]}"; do
    pids=()
    for rank in "${!names[@]}"; do
        name="${names[$rank]}"
        (
            export CUDA_VISIBLE_DEVICES="$rank"
            {
                if [[ "$test" == response ]]; then
                    "$python" -I -u scripts/analysis/rgba/robustness.py "$name" "${options[@]}"
                elif [[ "$test" == updates ]]; then
                    "$python" -I -u scripts/analysis/rgba/at_updates.py "$name"
                elif [[ "$test" == replay ]]; then
                    "$python" -I -u scripts/analysis/rgba/at_updates.py --verify "$name"
                else
                    "$python" -I -u "$folder/probe.py" "$name" "$test" "${options[@]}"
                fi
            } 2>&1 | sed -u "s/^/[$test $name] /"
        ) &
        pids+=("$!")
    done
    result=0
    for pid in "${pids[@]}"; do
        wait "$pid" || result=1
    done
    (( result == 0 )) || exit "$result"
done
