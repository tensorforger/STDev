DEFAULT_TRAINING_TIME_LIMIT=40m
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=6
phase_train() {
    "$PYTHON" -I -u research/infra/train_run.py "$@"
}
phase_benchmark() {
    "$PYTHON" -I -u research/ar11_ayvae/benchmark.py "$@"
}
