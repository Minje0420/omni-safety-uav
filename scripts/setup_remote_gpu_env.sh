#!/usr/bin/env bash
set -euo pipefail

# Run this only on the remote NVIDIA GPU computer. The conda environment and
# download cache deliberately remain inside the project directory.
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONDA_BIN="${CONDA_BIN:-conda}"
GPU_ENV="${PROJECT_ROOT}/.conda/gpu"
PIP_CACHE_DIR="${PROJECT_ROOT}/external/cache/pip-gpu"
CONDA_PKGS_DIRS="${PROJECT_ROOT}/external/cache/conda-gpu"
export PIP_CACHE_DIR
export CONDA_PKGS_DIRS

if ! command -v "${CONDA_BIN}" >/dev/null 2>&1; then
  echo "conda is required on the remote GPU computer" >&2
  exit 1
fi

if [[ ! -x "${GPU_ENV}/bin/python" ]]; then
  CONDA_SOLVER=classic "${CONDA_BIN}" --no-plugins create \
    --yes --prefix "${GPU_ENV}" python=3.10 pip
fi
PYTHON="${GPU_ENV}/bin/python"
mkdir -p "${PIP_CACHE_DIR}" "${CONDA_PKGS_DIRS}"

"${PYTHON}" -m pip install --upgrade pip wheel 'setuptools<81'
"${PYTHON}" -m pip install \
  torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 \
  --index-url https://download.pytorch.org/whl/cu128
"${PYTHON}" -m pip install \
  numpy==1.26.4 mmengine==0.10.7 ninja psutil

# OpenMMLab does not publish an MMCV 2.1 wheel for the PyTorch 2.7/CUDA 12.8
# combination required by Blackwell. Install only the CUDA compiler components
# needed to build its custom operators inside this project-local conda prefix.
CONDA_SOLVER=classic "${CONDA_BIN}" --no-plugins install \
  --yes --prefix "${GPU_ENV}" -c nvidia \
  cuda-nvcc=12.8.93 cuda-cudart-dev=12.8.90 cuda-nvtx=12.8.90

if ! "${PYTHON}" - <<'PY'
import torch

assert torch.__version__.startswith("2.7.1+")
assert torch.version.cuda == "12.8"
import mmcv
from mmcv.ops import get_compiling_cuda_version

assert mmcv.__version__ == "2.1.0"
assert str(get_compiling_cuda_version()).startswith("12.8")
PY
then
  "${PYTHON}" -m pip uninstall --yes mmcv mmcv-lite || true
  CUDA_HOME="${GPU_ENV}" \
  CUDACXX="${GPU_ENV}/bin/nvcc" \
  CPATH="${GPU_ENV}/targets/x86_64-linux/include${CPATH:+:${CPATH}}" \
  LIBRARY_PATH="${GPU_ENV}/targets/x86_64-linux/lib${LIBRARY_PATH:+:${LIBRARY_PATH}}" \
  FORCE_CUDA=1 \
  MAX_JOBS="${MAX_JOBS:-8}" \
  TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.0}" \
    "${PYTHON}" -m pip install --no-build-isolation --no-binary=mmcv mmcv==2.1.0
fi

"${PYTHON}" -m pip install --no-build-isolation chumpy
"${PYTHON}" -m pip install \
  cython_bbox 'decord>=0.4.1' einops importlib-metadata json_tricks lap matplotlib \
  loguru munkres opencv-contrib-python-headless==4.10.0.84 pillow pycocotools \
  scipy shapely six terminaltables thop tqdm 'xtcocotools>=1.12'
"${PYTHON}" -m pip install --no-build-isolation --no-deps \
  -e "${PROJECT_ROOT}/external/vendor/mmdetection" \
  -e "${PROJECT_ROOT}/external/vendor/mmpose" \
  -e "${PROJECT_ROOT}/external/vendor/mmaction2"

export PYTHONPATH="${PROJECT_ROOT}/src:${PROJECT_ROOT}/external/vendor/mmdetection:${PROJECT_ROOT}/external/vendor/mmpose:${PROJECT_ROOT}/external/vendor/mmaction2"
"${PYTHON}" "${PROJECT_ROOT}/scripts/inspect_remote_environment.py"
echo "Remote GPU conda environment is ready in ${GPU_ENV}"
