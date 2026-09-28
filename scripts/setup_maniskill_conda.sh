#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
env_prefix="${project_root}/.conda/maniskill"
cache_root="${project_root}/.cache"

mkdir -p "${project_root}/.conda/pkgs" "${cache_root}/pip-maniskill"

if [[ ! -x "${env_prefix}/bin/python" ]]; then
  XDG_CACHE_HOME="${cache_root}" \
  CONDA_PKGS_DIRS="${project_root}/.conda/pkgs" \
    conda create -y --prefix "${env_prefix}" python=3.10 pip
fi

"${env_prefix}/bin/python" -m pip install \
  --cache-dir "${cache_root}/pip-maniskill" \
  --index-url https://download.pytorch.org/whl/cpu \
  'torch==2.5.1'
"${env_prefix}/bin/python" -m pip install \
  --cache-dir "${cache_root}/pip-maniskill" \
  'mani-skill==3.0.1'

echo "ManiSkill conda environment ready: ${env_prefix}"
