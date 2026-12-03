# Round hooks of ar04_qwen_image_2_1 (2x latent upscaler, suite qwen_image_2_1), sourced by research/infra/start_round.sh.
DEFAULT_TRAINING_TIME_LIMIT="35m"

phase_benchmark() {
    "$PYTHON" -u scripts/benchmarks/latent_upscale.py --suite qwen_image_2_1 --run "$@"
}

phase_prepare() {
    "$PYTHON" -u scripts/benchmarks/latent_upscale.py --suite qwen_image_2_1 --prepare-cache
}
