# Round hooks of ar02 (Wan 2.1 latent upscaler), sourced by research/infra/start_round.sh.
DEFAULT_TRAINING_TIME_LIMIT="35m"
WAN_BENCHMARK_DATASETS=(data/benchmarks/wan_image data/benchmarks/wan_video)

phase_benchmark() {
    "$PYTHON" -u research/ar02_wan2_1/benchmark.py --datasets "${WAN_BENCHMARK_DATASETS[@]}" --upscaler "$@"
}

phase_prepare() {
    "$PYTHON" -u research/ar02_wan2_1/benchmark.py --datasets "${WAN_BENCHMARK_DATASETS[@]}" --prepare-cache
}
