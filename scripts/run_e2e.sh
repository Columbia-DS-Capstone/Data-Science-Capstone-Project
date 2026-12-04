#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 1 ]]; then
  echo "Usage: bash scripts/run_e2e.sh <bank_marketing|default|polish|ieee_cis>" >&2
  exit 2
fi
case "$1" in
  bank_marketing|default|polish|ieee_cis) dataset="$1" ;;
  *) echo "Unknown dataset: $1" >&2; exit 2 ;;
esac

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
if [[ -f .env ]]; then
  set -a
  source .env
  set +a
fi
: "${GOOGLE_CLOUD_PROJECT:?Set GOOGLE_CLOUD_PROJECT in .env}"
: "${GOOGLE_CLOUD_LOCATION:?Set GOOGLE_CLOUD_LOCATION in .env}"
: "${VERTEX_MODEL:?Set VERTEX_MODEL in .env}"

# Use the OpenMP library already bundled with scikit-learn on macOS.
for sklearn_lib in "$repo_root"/.venv/lib/python*/site-packages/sklearn/.dylibs; do
  if [[ -d "$sklearn_lib" ]]; then
    export DYLD_LIBRARY_PATH="$sklearn_lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
    break
  fi
done
export LANGSMITH_TRACING="${LANGSMITH_TRACING:-false}"
export LANGSMITH_HIDE_INPUTS="${LANGSMITH_HIDE_INPUTS:-true}"
export LANGSMITH_HIDE_OUTPUTS="${LANGSMITH_HIDE_OUTPUTS:-true}"
export AGENTIC_GAN_PROGRESS=1
exec uv run --frozen python -u -m agentic_gan.orchestrator --dataset "$dataset"
