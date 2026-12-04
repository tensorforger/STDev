# Round hooks of ar08_h3_video (MiniMax-H3 video latent upscaler 256x256x22 -> 512x512x39), sourced by
# research/infra/start_round.sh. 60 min of training measured inside the run + compile (max-autotune) + save.
DEFAULT_TRAINING_TIME_LIMIT="80m"

phase_benchmark() {
    "$PYTHON" -u research/ar08_h3_video/benchmark.py --run "$@"
}

phase_prepare() {
    if [[ ! -f data/cache/benchmarks/vk50k_1k_h3_video/video_statistics.pt ]]; then
        "$PYTHON" -u research/ar08_h3_video/benchmark.py --prepare-cache
    fi
}
