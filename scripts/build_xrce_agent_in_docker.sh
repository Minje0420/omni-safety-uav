#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
AGENT_ROOT="${PROJECT_ROOT}/external/vendor/Micro-XRCE-DDS-Agent"
AGENT_COMMIT="57d086216d01ec43121845d385894a25987f8a2c"
IMAGE="${ROS2_IMAGE:-ros:humble-ros-base-jammy}"

if [[ ! -d "${AGENT_ROOT}/.git" ]]; then
  echo "Micro XRCE-DDS Agent source is missing; run: python3 scripts/fetch_sources.py --group simulation" >&2
  exit 1
fi

actual_commit="$(git -C "${AGENT_ROOT}" rev-parse HEAD)"
if [[ "${actual_commit}" != "${AGENT_COMMIT}" ]]; then
  echo "Agent commit mismatch: expected ${AGENT_COMMIT}, got ${actual_commit}" >&2
  exit 1
fi

# Agent v2.4.2's standalone superbuild references a retired Fast-DDS branch.
# ROS 2 Humble already provides compatible Fast-DDS/Fast-CDR/spdlog packages,
# so the official system-library switches avoid patching the vendored source.
docker run --rm \
  --env XRCE_BUILD_JOBS="${XRCE_BUILD_JOBS:-8}" \
  --volume "${PROJECT_ROOT}:/workspace" \
  --workdir /workspace/external/vendor/Micro-XRCE-DDS-Agent \
  "${IMAGE}" \
  bash -lc '
    set -euo pipefail
    set +u
    source /opt/ros/humble/setup.bash
    set -u
    cmake -S . -B build-ros-humble \
      -DCMAKE_BUILD_TYPE=Release \
      -DUAGENT_BUILD_TESTS=OFF \
      -DUAGENT_USE_SYSTEM_FASTDDS=ON \
      -DUAGENT_USE_SYSTEM_FASTCDR=ON \
      -DUAGENT_USE_SYSTEM_LOGGER=ON
    cmake --build build-ros-humble --parallel "${XRCE_BUILD_JOBS:-8}"
    chmod -R a+rX build-ros-humble
  '

test -x "${AGENT_ROOT}/build-ros-humble/MicroXRCEAgent"
echo "Micro XRCE-DDS Agent v2.4.2 build passed"
