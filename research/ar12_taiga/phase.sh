DEFAULT_TRAINING_TIME_LIMIT=90m
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=6
export PYTORCH_ALLOC_CONF=expandable_segments:True
phase_train() {
    "$PYTHON" -I -u research/infra/train_run.py "$@"
}
phase_benchmark() {
    "$PYTHON" -I -u research/ar12_taiga/benchmark.py "$@" || return $?
    if [[ " $* " != *" --smoke "* ]]; then
        local viewer_options=()
        if [[ -n "${TAIGA_VIEWER_COPY:-}" ]]; then
            viewer_options+=(--copy "$TAIGA_VIEWER_COPY")
        fi
        "$PYTHON" -I scripts/analysis/ar12_taiga/viewer.py "${viewer_options[@]}"
    fi
}
