# Round hooks of ar06 (H3 -> FLUX.2 latent translator), sourced by research/infra/start_round.sh.
DEFAULT_TRAINING_TIME_LIMIT="35m"

phase_benchmark() {
    "$PYTHON" -u scripts/benchmarks/latent_translation.py --run "$@"
}

phase_prepare() {
    "$PYTHON" -u scripts/benchmarks/latent_translation.py --prepare-cache
}
