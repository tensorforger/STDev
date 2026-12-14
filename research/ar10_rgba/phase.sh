DEFAULT_TRAINING_TIME_LIMIT=36m
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1

phase_prepare() {
    "$PYTHON" -I -u research/ar10_rgba/transparent.py
}

phase_train() {
    "$PYTHON" -I -u research/infra/train_run.py "$@"
}

phase_benchmark() {
    "$PYTHON" -I -u research/ar10_rgba/benchmark.py "$@" || return $?
    if [[ $# -eq 1 ]]; then
        local name="${1##*run_}"
        name="${name%.py}"
        if [[ -f "outputs/research/ar10_rgba/run_$name/checkpoints/matched.pt" ]]; then
            "$PYTHON" -I -u research/ar10_rgba/benchmark.py "$@" --checkpoint matched.pt --paired || return $?
        fi
    fi
}
