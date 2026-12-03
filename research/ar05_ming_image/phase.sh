# Round hooks of ar05_ming_image (2x latent upscaler, suite ming_image), sourced by research/infra/start_round.sh.
DEFAULT_TRAINING_TIME_LIMIT="35m"

phase_benchmark() {
    "$PYTHON" -u scripts/benchmarks/latent_upscale.py --suite ming_image --run "$@"
}

phase_prepare() {
    "$PYTHON" -u scripts/benchmarks/latent_upscale.py --suite ming_image --prepare-cache
}
