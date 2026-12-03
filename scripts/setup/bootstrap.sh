#!/usr/bin/env bash
# Fresh machine setup: virtual environment, torch, the stdev package, weights of the given groups, preflight.
#
# Usage: scripts/setup/bootstrap.sh [GROUP ...]          e.g. scripts/setup/bootstrap.sh flux2 h3
# Environment: TORCH_INDEX_URL (default: CUDA 13.0 stable wheels), adjust to the machine's driver.
# Requires: uv (https://docs.astral.sh/uv/), .env with HF_TOKEN (and S3_* for checkpoint upload), see docs/setup.md.

set -euo pipefail

REPOSITORY_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPOSITORY_ROOT"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu130}"

if [[ ! -d .venv ]]; then
    uv venv --python=3.12
fi
uv pip install --python .venv/bin/python torch torchvision torchaudio --index-url "$TORCH_INDEX_URL"
uv pip install --python .venv/bin/python -e ".[dev]"

[[ -f .env ]] || echo "WARNING: .env not found, gated downloads and S3 upload will fail (docs/setup.md)" >&2

group_arguments=()
for group in "$@"; do
    group_arguments+=(--group "$group")
done
if [[ ${#group_arguments[@]} -gt 0 ]]; then
    .venv/bin/python scripts/setup/download_models.py "${group_arguments[@]}"
fi
.venv/bin/python scripts/setup/preflight.py "${group_arguments[@]}"
