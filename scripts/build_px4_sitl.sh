#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PX4_ROOT="${PROJECT_ROOT}/external/vendor/PX4-Autopilot"
PX4_COMMIT="54f0455ffcd755534539a7cf33a09a20bf71d29d"
PX4_VENV="${PROJECT_ROOT}/.venv-px4"

if [[ ! -d "${PX4_ROOT}/.git" ]]; then
  echo "PX4 source is missing; run: python3 scripts/fetch_sources.py --group simulation" >&2
  exit 1
fi

actual_commit="$(git -C "${PX4_ROOT}" rev-parse HEAD)"
if [[ "${actual_commit}" != "${PX4_COMMIT}" ]]; then
  echo "PX4 commit mismatch: expected ${PX4_COMMIT}, got ${actual_commit}" >&2
  exit 1
fi

git -C "${PX4_ROOT}" submodule update --init --recursive --jobs "${PX4_SUBMODULE_JOBS:-8}"
if git -C "${PX4_ROOT}" submodule status --recursive | grep -Eq '^[-+U]'; then
  echo "PX4 has an uninitialized or mismatched recursive submodule" >&2
  exit 1
fi

if [[ ! -x "${PX4_VENV}/bin/python" ]]; then
  python3 -m venv --without-pip "${PX4_VENV}"
fi

mkdir -p "${PROJECT_ROOT}/external/cache/pip"
if ! "${PX4_VENV}/bin/python" -c 'import kconfiglib, jinja2' 2>/dev/null; then
  python3 -m pip --python "${PX4_VENV}" install pip wheel
  PIP_CACHE_DIR="${PROJECT_ROOT}/external/cache/pip" \
    python3 -m pip --python "${PX4_VENV}" install \
      -r "${PX4_ROOT}/Tools/setup/requirements.txt"
fi

PATH="${PX4_VENV}/bin:${PATH}" make -C "${PX4_ROOT}" px4_sitl_default
test -x "${PX4_ROOT}/build/px4_sitl_default/bin/px4"
echo "PX4 v1.16.2 SITL build passed"
