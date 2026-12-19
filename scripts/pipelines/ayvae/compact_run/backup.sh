set -e
source scripts/pipelines/ayvae/compact_run/env
run=ayvae_s${1}m_v1
root=outputs/training/$run
file=$(.venv/bin/python -I -c 'import json,sys;print(json.load(open(sys.argv[1]))["checkpoint"])' "$root/finished.json")
for path in "$root/snapshots/final.safetensors" "$root/checkpoints/$file" "$root/checkpoints/before_decay.pt" "$root/finished.json";do
 .venv/bin/python -I scripts/storage/upload_checkpoint.py "$path" --bucket checkpoints --key "$run/${path##*/}"
done
