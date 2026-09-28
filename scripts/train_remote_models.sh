#!/usr/bin/env bash
set -euo pipefail

# This script intentionally has no CPU fallback. It must only be invoked by the
# user on the remote GPU computer after setup_remote_gpu_env.sh succeeds.
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

TARGET="${1:-core}"
case "${TARGET}" in
  detector|action|fisheye|core|all) ;;
  *)
    echo "usage: $0 {detector|action|fisheye|core|all}" >&2
    exit 2
    ;;
esac

PYTHON="${PROJECT_ROOT}/.conda/gpu/bin/python"
if [[ ! -x "${PYTHON}" ]]; then
  echo "GPU environment is missing; run scripts/setup_remote_gpu_env.sh first" >&2
  exit 1
fi

export PYTHONPATH="${PROJECT_ROOT}/src:${PROJECT_ROOT}/external/vendor/mmdetection:${PROJECT_ROOT}/external/vendor/mmpose:${PROJECT_ROOT}/external/vendor/mmaction2"
export PIP_CACHE_DIR="${PROJECT_ROOT}/external/cache/pip-gpu"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
# Required by PyTorch deterministic algorithms for CUDA >= 10.2.  The
# training commands below deliberately enable deterministic execution.
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
# MMEngine 0.10 checkpoints contain trusted training metadata that PyTorch
# 2.6+'s default weights-only unpickler cannot deserialize.  This script only
# loads project-locked pretrained files and locally generated checkpoints.
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="${TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD:-1}"
mkdir -p models/trained logs/environment
for output_dir in models/trained logs/environment; do
  if [[ ! -w "${output_dir}" ]]; then
    echo "training output directory is not writable: ${output_dir}" >&2
    echo "fix ownership before starting GPU work" >&2
    exit 1
  fi
done

"${PYTHON}" scripts/inspect_remote_environment.py
GPU_COUNT="${GPU_COUNT:-$("${PYTHON}" -c 'import torch; print(torch.cuda.device_count())')}"
if ! [[ "${GPU_COUNT}" =~ ^[1-9][0-9]*$ ]]; then
  echo "GPU_COUNT must be a positive integer" >&2
  exit 1
fi

resume_args=()
if [[ "${RESUME:-0}" == "1" ]]; then
  resume_args=(--resume)
fi

run_distributed() {
  local train_script="$1"
  shift
  if [[ "${GPU_COUNT}" -eq 1 ]]; then
    "${PYTHON}" "${train_script}" "$@"
  else
    "${PYTHON}" -m torch.distributed.run \
      --standalone --nproc_per_node="${GPU_COUNT}" \
      "${train_script}" "$@" --launcher pytorch
  fi
}

train_detector() {
  run_distributed external/vendor/mmdetection/tools/train.py \
    models/configs/mmdetection/rtmdet_tiny_youtube_gdd.py \
    --work-dir models/trained/rtmdet_tiny_youtube_gdd \
    --amp --auto-scale-lr "${resume_args[@]}" \
    --cfg-options randomness.seed=20260914 randomness.deterministic=True
  PYTHONPATH=src "${PYTHON}" scripts/promote_best_checkpoint.py detector
}

train_action() {
  run_distributed external/vendor/mmaction2/tools/train.py \
    models/configs/mmaction2/tsm_r50_firearm_actions.py \
    --work-dir models/trained/tsm_r50_firearm_actions \
    --amp --auto-scale-lr --seed 20260914 --deterministic "${resume_args[@]}"
  PYTHONPATH=src "${PYTHON}" scripts/promote_best_checkpoint.py action
}

train_fisheye_ablation() {
  run_distributed external/vendor/mmdetection/tools/train.py \
    models/configs/mmdetection/rtmdet_tiny_youtube_gdd_fisheye.py \
    --work-dir models/trained/rtmdet_tiny_youtube_gdd_fisheye_360 \
    --amp --auto-scale-lr "${resume_args[@]}" \
    --cfg-options randomness.seed=20260914 randomness.deterministic=True
  PYTHONPATH=src "${PYTHON}" scripts/promote_best_checkpoint.py fisheye_detector
}

case "${TARGET}" in
  detector) train_detector ;;
  action) train_action ;;
  fisheye) train_fisheye_ablation ;;
  core)
    train_detector
    train_action
    ;;
  all)
    train_detector
    train_fisheye_ablation
    train_action
    ;;
esac

if [[ "${TARGET}" == "core" || "${TARGET}" == "all" ]]; then
  PYTHONPATH=src "${PYTHON}" scripts/check_perception_ready.py \
    --skip-module-check --models-only
fi
echo "Remote GPU training target '${TARGET}' completed with ${GPU_COUNT} GPU(s)"
