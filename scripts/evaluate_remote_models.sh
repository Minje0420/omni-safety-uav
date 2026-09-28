#!/usr/bin/env bash
set -euo pipefail

# GPU evaluation companion to train_remote_models.sh. It writes all metrics and
# prediction dumps below logs/evaluation/openmmlab.
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

TARGET="${1:-core}"
if [[ "${TARGET}" != "core" && "${TARGET}" != "all" ]]; then
  echo "usage: $0 {core|all}" >&2
  exit 2
fi

PYTHON="${PROJECT_ROOT}/.conda/gpu/bin/python"
if [[ ! -x "${PYTHON}" ]]; then
  echo "GPU environment is missing; run scripts/setup_remote_gpu_env.sh first" >&2
  exit 1
fi

export PYTHONPATH="${PROJECT_ROOT}/src:${PROJECT_ROOT}/external/vendor/mmdetection:${PROJECT_ROOT}/external/vendor/mmpose:${PROJECT_ROOT}/external/vendor/mmaction2"
# The evaluated files are locally generated project checkpoints. MMEngine
# 0.10 stores HistoryBuffer/NumPy metadata that PyTorch 2.6+'s weights-only
# default rejects even though the model state itself is valid.
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="${TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD:-1}"
PYTHONPATH=src "${PYTHON}" scripts/check_perception_ready.py \
  --skip-module-check --models-only
"${PYTHON}" scripts/inspect_remote_environment.py

OUTPUT_ROOT="${PROJECT_ROOT}/logs/evaluation/openmmlab"
mkdir -p "${OUTPUT_ROOT}"

"${PYTHON}" external/vendor/mmdetection/tools/test.py \
  models/configs/mmdetection/rtmdet_tiny_youtube_gdd.py \
  models/trained/rtmdet_tiny_youtube_gdd/best.pth \
  --work-dir "${OUTPUT_ROOT}/detector_perspective" \
  --out "${OUTPUT_ROOT}/detector_perspective_predictions.pkl"

"${PYTHON}" external/vendor/mmdetection/tools/test.py \
  models/configs/mmdetection/rtmdet_tiny_youtube_gdd_fisheye_eval.py \
  models/trained/rtmdet_tiny_youtube_gdd/best.pth \
  --work-dir "${OUTPUT_ROOT}/perspective_detector_on_fisheye" \
  --out "${OUTPUT_ROOT}/perspective_detector_on_fisheye_predictions.pkl"

"${PYTHON}" external/vendor/mmaction2/tools/test.py \
  models/configs/mmaction2/tsm_r50_firearm_actions.py \
  models/trained/tsm_r50_firearm_actions/best.pth \
  --work-dir "${OUTPUT_ROOT}/action" \
  --dump "${OUTPUT_ROOT}/action_predictions.pkl"

if [[ "${TARGET}" == "all" ]]; then
  fisheye_best="models/trained/rtmdet_tiny_youtube_gdd_fisheye_360/best.pth"
  if [[ ! -f "${fisheye_best}" ]]; then
    echo "missing promoted fisheye checkpoint: ${fisheye_best}" >&2
    exit 1
  fi
  "${PYTHON}" external/vendor/mmdetection/tools/test.py \
    models/configs/mmdetection/rtmdet_tiny_youtube_gdd_fisheye_eval.py \
    "${fisheye_best}" \
    --work-dir "${OUTPUT_ROOT}/fisheye_detector_on_fisheye" \
    --out "${OUTPUT_ROOT}/fisheye_detector_on_fisheye_predictions.pkl"
fi

PYTHONPATH=src "${PYTHON}" scripts/summarize_openmmlab_evaluation.py \
  --output-root "${OUTPUT_ROOT}"

echo "Remote GPU evaluation target '${TARGET}' completed under ${OUTPUT_ROOT}"
