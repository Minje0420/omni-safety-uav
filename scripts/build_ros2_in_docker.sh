#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="ros:humble-ros-base-jammy"

docker run --rm \
  --volume "${PROJECT_ROOT}:/workspace" \
  --workdir /workspace \
  "${IMAGE}" \
  bash -lc '
    apt-get update -qq
    apt-get install -y -qq python3-pip python3-numpy python3-opencv >/tmp/omni-apt.log
    source /opt/ros/humble/setup.bash
    python3 -m pip install . --no-deps >/tmp/omni-pip.log
    colcon --log-base ros2_ws/log build \
      --base-paths ros2_ws/src external/vendor/px4_msgs \
      --build-base ros2_ws/build \
      --install-base ros2_ws/install \
      --event-handlers console_cohesion+
  '
