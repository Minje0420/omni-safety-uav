#!/usr/bin/env bash
set -euo pipefail

# Non-arming SIL handshake: guard authorization -> heartbeat prestream -> PX4
# offboard mode -> guard hold setpoint. No arm command is sent.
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
    agent_log=${log_dir}/offboard_agent.log
    px4_log=${log_dir}/offboard_px4.log
    guard_log=${log_dir}/offboard_guard.log
    input_fifo=/tmp/omni-px4-offboard-input
    agent_pid=""
    px4_pid=""
    guard_pid=""
    mkdir -p "${log_dir}"
    rm -f "${input_fifo}"
    mkfifo "${input_fifo}"
    exec 3<>"${input_fifo}"

    cleanup() {
      if [[ -n "${guard_pid}" ]] && kill -0 "${guard_pid}" 2>/dev/null; then
        kill -INT "${guard_pid}" 2>/dev/null || true
        for _attempt in $(seq 1 30); do
          kill -0 "${guard_pid}" 2>/dev/null || break
          sleep 0.1
        done
        kill -TERM "${guard_pid}" 2>/dev/null || true
      fi
      [[ -n "${guard_pid}" ]] && wait "${guard_pid}" 2>/dev/null || true
      if [[ -n "${px4_pid}" ]] && kill -0 "${px4_pid}" 2>/dev/null; then
        echo shutdown >&3 || true
        for _attempt in $(seq 1 30); do
          kill -0 "${px4_pid}" 2>/dev/null || break
          sleep 0.1
        done
        kill -TERM "${px4_pid}" 2>/dev/null || true
      fi
      [[ -n "${px4_pid}" ]] && wait "${px4_pid}" 2>/dev/null || true
      [[ -n "${agent_pid}" ]] && kill -TERM "${agent_pid}" 2>/dev/null || true
      [[ -n "${agent_pid}" ]] && wait "${agent_pid}" 2>/dev/null || true
      exec 3>&-
      rm -f "${input_fifo}"
      chmod 664 "${agent_log}" "${px4_log}" "${guard_log}" 2>/dev/null || true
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
    ros2 run omni_safety_ros px4_command_guard --ros-args \
      -p project_root:=/project >"${guard_log}" 2>&1 &
    guard_pid=$!
    sleep 1
    kill -0 "${guard_pid}"

    python3 scripts/ros2_px4_offboard_probe.py \
      --output logs/sitl/px4_offboard_handshake.json
    echo "uxrce_dds_client status" >&3
    sleep 1
    grep -q "Running, connected" "${px4_log}"
  '

echo "PX4 non-arming offboard handshake smoke test passed"
