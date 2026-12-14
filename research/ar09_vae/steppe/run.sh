#!/usr/bin/env bash
# Run from the repository root with one VAE per GPU, e.g. run.sh smoke flux2 0103 0106 0110
set -euo pipefail

mode=${1:?Expected smoke, encode, train, benchmark or all}
shift
names=("$@")
world=${#names[@]}
(( world>=1 && world<=4 ))
if [[ "$mode" == all || "$mode" == train ]]; then
    (( world==4 ))
    [[ "${names[0]}" == flux2 ]]
fi
declare -A unique=()
for name in "${names[@]}"; do
    [[ "$name" =~ ^(flux2|[0-9]{4})$ ]]
    [[ -z "${unique[$name]:-}" ]]
    unique[$name]=1
done

export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1
export GLOO_SOCKET_IFNAME=lo TORCHINDUCTOR_COMPILE_THREADS=${TORCHINDUCTOR_COMPILE_THREADS:-6}
folder=research/ar09_vae/steppe
python=.venv/bin/python
logs=dev/ar09_vae/steppe
mkdir -p "$logs"
session=$(mktemp -d "$logs/$mode.XXXXXXXX")
echo "Session logs in $session"
read -r -a devices <<<"${AR09_STEPPE_DEVICES:-0 1 2 3}"
(( ${#devices[@]}>=world ))
declare -A running=()
stop_workers() {
    local child
    for child in "${!running[@]}"; do
        kill "$child" 2>/dev/null || true
    done
}
trap stop_workers EXIT

run_group() {
    local phase=$1 rank log pid done_pid name
    local -a arguments
    for ((rank=0;rank<world;rank++)); do
        name=${names[rank]}
        log="$session/${phase}_$name.log"
        arguments=("$name")
        if [[ "$phase" == encode ]]; then
            arguments=("${names[@]}")
            log="$session/encode_shard_$rank.log"
        fi
        if [[ "$phase" == train || "$phase" == encode ]]; then
            arguments+=(--rank "$rank" --world "$world" --rendezvous "$session/${phase}_rendezvous")
        fi
        if [[ "$mode" == smoke ]]; then
            arguments+=(--smoke)
            if [[ "$phase" == benchmark && "${AR09_STEPPE_COMPILE_SMOKE:-0}" == 1 ]]; then
                arguments+=(--compile-smoke)
            fi
        elif [[ "$phase" == benchmark ]]; then
            arguments+=(--minute "${AR09_STEPPE_MINUTE:-120}")
        fi
        CUDA_VISIBLE_DEVICES="${devices[rank]}" "$python" -I -u "$folder/$phase.py" "${arguments[@]}" >"$log" 2>&1 &
        pid=$!
        running[$pid]=$log
    done
    for ((rank=0;rank<world;rank++)); do
        if ! wait -n -p done_pid; then
            echo "Failed at ${running[$done_pid]}" >&2
            tail -c 3900 "${running[$done_pid]}" >&2
            unset 'running[$done_pid]'
            exit 1
        fi
        unset 'running[$done_pid]'
    done
    echo "$phase completed"
}
case "$mode" in
    all|smoke) run_group encode; run_group train; run_group benchmark ;;
    encode|train|benchmark) run_group "$mode" ;;
    *) echo 'Usage: run.sh [smoke|all|encode|train|benchmark] vae [vae ...]' >&2; exit 2 ;;
esac
