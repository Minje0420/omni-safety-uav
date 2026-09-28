#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

set +u
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
set -u
export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-167}"

mkdir -p logs/integration
launch_log="logs/integration/ros2_closed_loop_nodes.log"
launch_pid=""

cleanup() {
  if [[ -n "${launch_pid}" ]]; then
    kill -INT "${launch_pid}" 2>/dev/null || true
    for _attempt in $(seq 1 50); do
      if ! kill -0 "${launch_pid}" 2>/dev/null; then
        break
      fi
      sleep 0.1
    done
    if kill -0 "${launch_pid}" 2>/dev/null; then
      kill -TERM "${launch_pid}" 2>/dev/null || true
    fi
    wait "${launch_pid}" 2>/dev/null || true
  fi
}
trap cleanup EXIT

ros2 launch omni_safety_ros onboard.launch.py \
  project_root:="${PROJECT_ROOT}" \
  simulation:=true \
  >"${launch_log}" 2>&1 &
launch_pid=$!
sleep 1

if ! python3 scripts/ros2_closed_loop_probe.py \
  --output logs/integration/ros2_closed_loop_smoke.json; then
  tail -n 120 "${launch_log}" >&2
  exit 1
fi

echo "ROS 2 closed-loop safety smoke test passed"
