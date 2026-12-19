source scripts/pipelines/ayvae/compact_run/env
log=outputs/training/ayvae_compact_v1/logs
mkdir -p "$log"
.venv/bin/python -I -u scripts/pipelines/ayvae/compact_run/supervise.py >>"$log/supervisor.log" 2>&1
result=$?
echo $result >"$log/exit.tmp"
mv "$log/exit.tmp" "$log/exit"
exit "$result"
