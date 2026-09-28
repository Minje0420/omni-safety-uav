#!/usr/bin/env bash
set -euo pipefail

# Train only the new 360-degree fisheye detector and firearm hard-negative
# verifier.  Existing avoidance, action, and perspective detector artifacts are
# not modified.  The caller must explicitly select the physical GPU.
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "CUDA_VISIBLE_DEVICES must explicitly select the approved physical GPU" >&2
  exit 2
fi
if [[ "${GPU_COUNT:-1}" != "1" ]]; then
  echo "this reproducible training run requires GPU_COUNT=1" >&2
  exit 2
fi

PYTHON="${PROJECT_ROOT}/.conda/gpu/bin/python"
if [[ ! -x "${PYTHON}" ]]; then
  echo "missing conda GPU environment: ${PYTHON}" >&2
  exit 1
fi
for path in models/trained logs/training logs/evaluation/openmmlab; do
  mkdir -p "${path}"
  if [[ ! -w "${path}" ]]; then
    echo "output path is not writable: ${path}" >&2
    exit 1
  fi
done

export PYTHONPATH="${PROJECT_ROOT}/src:${PROJECT_ROOT}/external/vendor/mmdetection:${PROJECT_ROOT}/external/vendor/mmpose:${PROJECT_ROOT}/external/vendor/mmaction2"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="${TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD:-1}"

"${PYTHON}" scripts/train_firearm_verifier.py \
  --epochs 20 \
  --batch-size 128 \
  --num-workers 8 \
  --device cuda:0 \
  --minimum-recall 0.95 \
  --output-dir models/trained/firearm_verifier \
  2>&1 | tee logs/training/firearm_verifier_gpu0.log

"${PYTHON}" external/vendor/mmdetection/tools/train.py \
  models/configs/mmdetection/rtmdet_tiny_youtube_gdd_fisheye.py \
  --work-dir models/trained/rtmdet_tiny_youtube_gdd_fisheye_360 \
  --amp --auto-scale-lr \
  --cfg-options randomness.seed=20260914 randomness.deterministic=True \
  2>&1 | tee logs/training/fisheye_360_gpu0.log

PYTHONPATH=src "${PYTHON}" scripts/promote_best_checkpoint.py fisheye_detector

"${PYTHON}" external/vendor/mmdetection/tools/test.py \
  models/configs/mmdetection/rtmdet_tiny_youtube_gdd_fisheye_eval.py \
  models/trained/rtmdet_tiny_youtube_gdd/best.pth \
  --work-dir logs/evaluation/openmmlab/perspective_detector_on_fisheye \
  --out logs/evaluation/openmmlab/perspective_detector_on_fisheye_predictions.pkl

"${PYTHON}" external/vendor/mmdetection/tools/test.py \
  models/configs/mmdetection/rtmdet_tiny_youtube_gdd_fisheye_eval.py \
  models/trained/rtmdet_tiny_youtube_gdd_fisheye_360/best.pth \
  --work-dir logs/evaluation/openmmlab/fisheye_detector_on_fisheye \
  --out logs/evaluation/openmmlab/fisheye_detector_on_fisheye_predictions.pkl

PYTHONPATH=src "${PYTHON}" scripts/summarize_openmmlab_evaluation.py \
  --output-root logs/evaluation/openmmlab
PYTHONPATH=src "${PYTHON}" scripts/check_perception_ready.py \
  --skip-module-check --models-only
PYTHONPATH=src "${PYTHON}" scripts/smoke_openmmlab_runtime.py \
  --frames 10 \
  --output logs/evaluation/openmmlab/runtime_smoke_360_verified.json

echo "360-degree threat-perception training and evaluation completed"
