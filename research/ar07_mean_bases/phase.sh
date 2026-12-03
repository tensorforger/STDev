# Round hooks of ar07 (mean models as flow bases), sourced by research/infra/start_round.sh. Runs are RunConfig files.
DEFAULT_TRAINING_TIME_LIMIT="45m"

phase_train() {
    "$PYTHON" -u research/ar07_mean_bases/train.py "$@"
}

phase_benchmark() {
    local run_file="$1"
    shift
    "$PYTHON" -u research/ar07_mean_bases/benchmark.py "$(basename "$run_file" .py)" "$@"
}

phase_prepare() {
    "$PYTHON" -u research/ar07_mean_bases/benchmark.py --prepare-cache
}
