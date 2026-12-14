DEFAULT_TRAINING_TIME_LIMIT=35m
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1

phase_train() {
    "$PYTHON" -I -u research/infra/train_run.py "$@"
}

phase_prepare() {
    if [[ -n "${AR09_LEARNABILITY:-}" && "$AR09_LEARNABILITY" != 0 ]]; then
        "$PYTHON" -I -u research/ar09_vae/learnability/prepare.py --reference
    fi
}

phase_benchmark() {
    "$PYTHON" -I -u research/ar09_vae/benchmark.py "$@" || return $?
    if [[ $# -eq 1 ]]; then
        local name="${1##*run_}"
        name="${name%.py}"
        case ",${AR09_LEARNABILITY:-}," in
            *,1,*|*,all,*|*,"$name",*)
                "$PYTHON" -I -u research/ar09_vae/learnability/quick.py "$name"
                ;;
        esac
    fi
}
