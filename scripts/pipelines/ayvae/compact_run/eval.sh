set -e
source scripts/pipelines/ayvae/compact_run/env
size=$1
run=ayvae_s${size}m_v1
label=$2
if [ "$3" = full ];then
  .venv/bin/python -I -u scripts/analysis/ayvae_scaling/sampler_axis.py --run-name "$run" --snapshot "outputs/training/$run/snapshots/$label.safetensors" --weights ema --calls 1 --shift 1 --correction 0 --visual
  label=${label}_ema_1_1_0
else
  .venv/bin/python -I scripts/pipelines/ayvae/compact_run/check.py "$size" "$label"
fi
.venv/bin/python -I scripts/pipelines/ayvae/gallery.py "$label" --run-name "$run" --weights ema
