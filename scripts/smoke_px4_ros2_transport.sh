#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PX4_BIN="${PROJECT_ROOT}/external/vendor/PX4-Autopilot/build/px4_sitl_default/bin/px4"
AGENT_BIN="${PROJECT_ROOT}/external/vendor/Micro-XRCE-DDS-Agent/build-ros-humble/MicroXRCEAgent"
IMAGE="${ROS2_IMAGE:-ros:humble-ros-base-jammy}"

if [[ ! -x "${PX4_BIN}" ]]; then
  echo "PX4 SITL binary is missing; run: scripts/build_px4_sitl.sh" >&2
  exit 1
fi
if [[ ! -x "${AGENT_BIN}" ]]; then
  echo "Micro XRCE-DDS Agent is missing; run: scripts/build_xrce_agent_in_docker.sh" >&2
  exit 1
fi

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

    log_dir=/project/logs/sitl
    agent_log=${log_dir}/micro_xrce_agent.log
    px4_log=${log_dir}/px4_sih_dds.log
    topic_log=${log_dir}/px4_vehicle_status.txt
    odometry_log=${log_dir}/px4_vehicle_odometry.txt
    topic_list=${log_dir}/px4_ros2_topics.txt
    input_fifo=/tmp/omni-px4-input
    agent_pid=""
    px4_pid=""
    mkdir -p "${log_dir}"
    rm -f "${input_fifo}"
    mkfifo "${input_fifo}"
    exec 3<>"${input_fifo}"

    cleanup() {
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
      chmod 664 "${agent_log}" "${px4_log}" "${topic_log}" "${odometry_log}" "${topic_list}" 2>/dev/null || true
    }
    trap cleanup EXIT

    base=/project/external/vendor/Micro-XRCE-DDS-Agent/build-ros-humble
    client=${base}/microxrcedds_client/src/microxrcedds_client-build
    microcdr=${client}/microcdr/src/microcdr-build
    export LD_LIBRARY_PATH=${base}:${client}:${microcdr}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}
    ${base}/MicroXRCEAgent udp4 -p 8888 -v 4 >"${agent_log}" 2>&1 &
    agent_pid=$!
    sleep 1
    if ! kill -0 "${agent_pid}" 2>/dev/null; then
      echo "Micro XRCE-DDS Agent failed to start" >&2
      cat "${agent_log}" >&2
      exit 1
    fi

    cd /project/external/vendor/PX4-Autopilot/build/px4_sitl_default
    env PX4_SIM_MODEL=sihsim_quadx PX4_SIMULATOR=sihsim \
      ./bin/px4 <"${input_fifo}" >"${px4_log}" 2>&1 &
    px4_pid=$!
    sleep 1
    if ! kill -0 "${px4_pid}" 2>/dev/null; then
      echo "PX4 SIH failed to start" >&2
      cat "${px4_log}" >&2
      exit 1
    fi

    found=0
    for _attempt in $(seq 1 30); do
      ros2 topic list -t >"${topic_list}" 2>/dev/null || true
      if grep -q "^/fmu/out/vehicle_status_v1 " "${topic_list}"; then
        found=1
        break
      fi
      sleep 0.5
    done
    if [[ "${found}" -ne 1 ]]; then
      echo "vehicle_status_v1 topic not discovered" >&2
      tail -n 80 "${agent_log}" >&2 || true
      tail -n 120 "${px4_log}" >&2 || true
      exit 1
    fi

    timeout 8 ros2 topic echo --once \
      /fmu/out/vehicle_status_v1 px4_msgs/msg/VehicleStatus >"${topic_log}"
    timeout 8 ros2 topic echo --once \
      /fmu/out/vehicle_odometry px4_msgs/msg/VehicleOdometry >"${odometry_log}"
    echo "uxrce_dds_client status" >&3
    sleep 1
    grep -q "arming_state:" "${topic_log}"
    grep -q "Running, connected" "${px4_log}"
  '

python3 "${PROJECT_ROOT}/scripts/validate_px4_transport.py" \
  --log-dir "${PROJECT_ROOT}/logs/sitl"
