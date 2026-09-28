#!/usr/bin/env bash
set -euo pipefail

# One-command GPU handoff. CUDA_VISIBLE_DEVICES is intentionally supplied by
# the operator so this script cannot silently select a different physical GPU.
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

TARGET="${1:-core}"
case "${TARGET}" in
  core|all) ;;
  *)
    echo "usage: $0 {core|all}" >&2
    exit 2
    ;;
esac

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "CUDA_VISIBLE_DEVICES must explicitly select the operator-approved GPU" >&2
  exit 1
fi

GPU_COUNT="${GPU_COUNT:-1}"
export GPU_COUNT

scripts/setup_remote_gpu_env.sh
scripts/train_remote_models.sh "${TARGET}"
scripts/evaluate_remote_models.sh "${TARGET}"
.conda/gpu/bin/python scripts/check_perception_ready.py --models-only
