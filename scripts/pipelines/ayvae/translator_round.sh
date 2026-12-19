#!/bin/bash
# Run q012 on eight GPUs. Invoke in a background terminal with an exit watcher.
set -eu
source scripts/pipelines/ayvae/compact_run/env
python_path=.venv/bin/python
trials=(warmflow warmreg randomflow randomreg)
root=$("$python_path" -I -c 'from stdev.pipelines.ayvae.translator import run;print(run("q012"))')
mkdir -p "$root/logs"
run_group() {
    local stage="$1" index trial calls failed=0
    local -a workers=() parameters
    if [[ "$stage" == smoke ]]; then
        parameters=(12 --smoke)
    else
        parameters=(2700)
    fi
    for index in "${!trials[@]}"; do
        trial="${trials[index]}"
        CUDA_VISIBLE_DEVICES=$((2*index)),$((2*index+1)) "$python_path" -I -u -m torch.distributed.run \
            --standalone --nproc-per-node=2 "$P/translator_train.py" flow "${parameters[@]}" --trial "$trial" \
            > "$root/logs/${stage}_$trial.log" 2>&1 &
        workers+=("$!")
    done
    for index in "${!workers[@]}"; do
        if ! wait "${workers[index]}"; then
            tail -100 "$root/logs/${stage}_${trials[index]}.log"
            failed=1
        fi
    done
    return "$failed"
}
run_axis() {
    local device=0 trial calls failed=0
    local -a workers=()
    for trial in "${trials[@]}"; do
        for calls in 1 2 4; do
            if [[ "$trial" == *reg && "$calls" != 1 ]]; then continue; fi
            CUDA_VISIBLE_DEVICES=$device "$python_path" -I -u "$P/translator_axis.py" "q012$trial" --noise 0 --calls "$calls" \
                > "$root/logs/axis_${trial}_$calls.log" 2>&1 &
            workers+=("$!")
            device=$((device+1))
        done
    done
    for worker in "${workers[@]}"; do
        wait "$worker" || failed=1
    done
    return "$failed"
}
case "${1:-all}" in
    smoke|train) run_group "$1" ;;
    axis) run_axis ;;
    all) run_group smoke && run_group train && run_axis ;;
    *) exit 2 ;;
esac
