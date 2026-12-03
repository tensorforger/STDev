# Round hooks of ar03_flux2 (2x latent upscaler, suite flux2), sourced by research/infra/start_round.sh.
DEFAULT_TRAINING_TIME_LIMIT="35m"

phase_benchmark() {
    "$PYTHON" -u scripts/benchmarks/latent_upscale.py --suite flux2 --run "$@"
}

phase_prepare() {
    "$PYTHON" -u scripts/benchmarks/latent_upscale.py --suite flux2 --prepare-cache
}
