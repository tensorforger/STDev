set -e
source scripts/pipelines/ayvae/compact_run/env
for gpu in {0..7}; do
    (
    export CUDA_VISIBLE_DEVICES="$gpu"
    if ((gpu<4)); then size=100;else size=20;fi
    run=ayvae_s${size}m_v1
    case $((gpu%4)) in
    0) weights=raw; extra=(); suffix="" ;;
    1) weights=ema; extra=(--target-hff); suffix="_hff_cfg1" ;;
    2) weights=ema; extra=(--target-hff --guidance 1.5); suffix="_hff_cfg1.5" ;;
    3) weights=raw; extra=(--target-hff); suffix="_hff_cfg1" ;;
    esac
    .venv/bin/python -I -u scripts/analysis/ayvae_scaling/sampler_axis.py --run-name "$run" --weights "$weights" --calls 1 --shift 1 --correction 0 --visual "${extra[@]}"
    .venv/bin/python -I scripts/pipelines/ayvae/gallery.py "final_${weights}_1_1_0${suffix}" --run-name "$run" --weights "$weights"
    ) >"outputs/training/ayvae_compact_v1/logs/final$gpu.log" 2>&1 &
    jobs_to_wait+=($!)
done
status=0
for pid in "${jobs_to_wait[@]}"; do wait "$pid" || status=1; done
exit "$status"
