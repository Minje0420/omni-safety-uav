#!/usr/bin/env bash
set -euo pipefail

# Full non-arming SIL path: PX4 SIH + uXRCE-DDS + ROS 2 supervisor/planner/guard.
# Recognition observations and obstacle map are deterministic test inputs; PX4
# status and odometry are real SIH DDS outputs. No arm command is sent.
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${ROS2_IMAGE:-ros:humble-ros-base-jammy}"

docker run --rm --network host \
  --volume "${PROJECT_ROOT}:/project" \
  --workdir /project \
  "${IMAGE}" \
  bash -lc '
    set -euo pipefail
    set +u
    source /opt/ros/humble/setup.bash
    source /project/ros2_ws/install/setup.bash
    set -u
    export ROS_DOMAIN_ID=0
    export PYTHONPATH=/project/src${PYTHONPATH:+:${PYTHONPATH}}

    log_dir=/project/logs/sitl
    agent_log=${log_dir}/full_loop_agent.log
    px4_log=${log_dir}/full_loop_px4.log
    onboard_log=${log_dir}/full_loop_onboard.log
    input_fifo=/tmp/omni-px4-full-loop-input
    agent_pid=""
    px4_pid=""
    onboard_pid=""
    listener_pid=""
    mkdir -p "${log_dir}"
    rm -f "${input_fifo}"
    mkfifo "${input_fifo}"
    exec 3<>"${input_fifo}"

    stop_bounded() {
      local signal="$1"
      local pid="$2"
      kill -"${signal}" "${pid}" 2>/dev/null || true
      for _attempt in $(seq 1 30); do
        kill -0 "${pid}" 2>/dev/null || return 0
        sleep 0.1
      done
      kill -TERM "${pid}" 2>/dev/null || true
    }

    cleanup() {
      [[ -n "${listener_pid}" ]] && wait "${listener_pid}" 2>/dev/null || true
      if [[ -n "${onboard_pid}" ]] && kill -0 "${onboard_pid}" 2>/dev/null; then
        stop_bounded INT "${onboard_pid}"
      fi
      [[ -n "${onboard_pid}" ]] && wait "${onboard_pid}" 2>/dev/null || true
      if [[ -n "${px4_pid}" ]] && kill -0 "${px4_pid}" 2>/dev/null; then
        echo shutdown >&3 || true
        stop_bounded TERM "${px4_pid}"
      fi
      [[ -n "${px4_pid}" ]] && wait "${px4_pid}" 2>/dev/null || true
      [[ -n "${agent_pid}" ]] && kill -TERM "${agent_pid}" 2>/dev/null || true
      [[ -n "${agent_pid}" ]] && wait "${agent_pid}" 2>/dev/null || true
      exec 3>&-
      rm -f "${input_fifo}"
      chmod 664 "${agent_log}" "${px4_log}" "${onboard_log}" 2>/dev/null || true
    }
    trap cleanup EXIT

    base=/project/external/vendor/Micro-XRCE-DDS-Agent/build-ros-humble
    client=${base}/microxrcedds_client/src/microxrcedds_client-build
    microcdr=${client}/microcdr/src/microcdr-build
    export LD_LIBRARY_PATH=${base}:${client}:${microcdr}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}
    ${base}/MicroXRCEAgent udp4 -p 8888 -v 4 >"${agent_log}" 2>&1 &
    agent_pid=$!
    sleep 1
    kill -0 "${agent_pid}"

    cd /project/external/vendor/PX4-Autopilot/build/px4_sitl_default
    env PX4_SIM_MODEL=sihsim_quadx PX4_SIMULATOR=sihsim \
      ./bin/px4 <"${input_fifo}" >"${px4_log}" 2>&1 &
    px4_pid=$!
    sleep 1
    kill -0 "${px4_pid}"

    cd /project
    ros2 launch omni_safety_ros onboard.launch.py \
      project_root:=/project simulation:=true >"${onboard_log}" 2>&1 &
    onboard_pid=$!
    sleep 1
    kill -0 "${onboard_pid}"

    python3 scripts/ros2_px4_offboard_probe.py \
      --output logs/sitl/full_loop_offboard_handshake.json

    (sleep 4; echo "listener trajectory_setpoint 1" >&3) &
    listener_pid=$!
    python3 scripts/ros2_closed_loop_probe.py --external-px4 \
      --output logs/sitl/px4_full_closed_loop.json
    wait "${listener_pid}"
    listener_pid=""
    echo "uxrce_dds_client status" >&3
    sleep 1

    grep -q "Running, connected" "${px4_log}"
    grep -q "trajectory_setpoint" "${px4_log}"
    grep -q "\"external_px4\": true" \
      /project/logs/sitl/px4_full_closed_loop.json
  '

echo "PX4 non-arming full closed-loop SIL smoke test passed"
