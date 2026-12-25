DEFAULT_TRAINING_TIME_LIMIT=6h
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=6
export PYTORCH_ALLOC_CONF=expandable_segments:True
phase_train() {
    "$PYTHON" -I -u research/infra/train_run.py "$@"
}
phase_benchmark() {
    "$PYTHON" -I -u research/ar13_recursive/evaluate.py --run "$@" || return $?
    if [[ " $* " != *" --smoke "* ]]; then
        "$PYTHON" -I scripts/analysis/ar13_recursive/viewer.py
    fi
}
