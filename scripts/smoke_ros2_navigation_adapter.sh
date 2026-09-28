#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

set +u
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
set -u

NODE_LOG="$(mktemp)"
ODOM_LOG="$(mktemp)"
CLOUD_LOG="$(mktemp)"
node_pid=""

cleanup() {
  if [[ -n "${node_pid}" ]]; then
    kill "${node_pid}" 2>/dev/null || true
    wait "${node_pid}" 2>/dev/null || true
  fi
  rm -f "${NODE_LOG}" "${ODOM_LOG}" "${CLOUD_LOG}"
}
trap cleanup EXIT

ros2 run omni_safety_ros navigation_adapter --ros-args \
  -p input_odometry_topic:=/test/d2slam/odometry \
  -p input_pointcloud_topic:=/test/d2slam/cloud >"${NODE_LOG}" 2>&1 &
node_pid=$!
sleep 1

timeout 8 ros2 topic echo --once /omni/navigation/odometry \
  nav_msgs/msg/Odometry >"${ODOM_LOG}" &
odom_echo_pid=$!
timeout 8 ros2 topic echo --once /omni/navigation/map \
  sensor_msgs/msg/PointCloud2 >"${CLOUD_LOG}" &
cloud_echo_pid=$!
sleep 1

ros2 topic pub --once /test/d2slam/odometry nav_msgs/msg/Odometry \
  "{header: {frame_id: world}, child_frame_id: imu, pose: {pose: {orientation: {w: 1.0}}}}" \
  >/dev/null
ros2 topic pub --once /test/d2slam/cloud sensor_msgs/msg/PointCloud2 \
  "{header: {frame_id: world}, height: 1, width: 0, point_step: 0, row_step: 0, is_dense: true}" \
  >/dev/null

wait "${odom_echo_pid}"
wait "${cloud_echo_pid}"
grep -q "frame_id: map" "${ODOM_LOG}"
grep -q "child_frame_id: base_link" "${ODOM_LOG}"
grep -q "frame_id: map" "${CLOUD_LOG}"
echo "navigation adapter ROS 2 smoke test passed"
