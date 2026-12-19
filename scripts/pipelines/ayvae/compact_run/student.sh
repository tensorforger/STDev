source scripts/pipelines/ayvae/compact_run/env
if [ "$1" = 100 ]; then export CUDA_VISIBLE_DEVICES=3,4,5,6; ranks=4; else export CUDA_VISIBLE_DEVICES=7; ranks=1; fi
run=ayvae_s${1}m_v1
if [ "$2" = --smoke ];then run=${run}_smoke; fi
log=outputs/training/$run/logs
mkdir -p "$log"
exec .venv/bin/python -I -u -m torch.distributed.run --standalone --nproc-per-node=$ranks scripts/pipelines/ayvae/compact.py --size "$@" >>"$log"/trainer.log 2>&1
