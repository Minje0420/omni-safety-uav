#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_ROOT="${PROJECT_ROOT}/external/vendor/PX4-Autopilot/build/px4_sitl_default"
PX4_BIN="${BUILD_ROOT}/bin/px4"
LOG_DIR="${PROJECT_ROOT}/logs/sitl"
PX4_LOG="${LOG_DIR}/px4_sih_boot.log"

if [[ ! -x "${PX4_BIN}" ]]; then
  echo "PX4 SITL binary is missing; run: scripts/build_px4_sitl.sh" >&2
  exit 1
fi

mkdir -p "${LOG_DIR}"
set +e
(
  sleep 4
  echo "uxrce_dds_client status"
  sleep 1
  echo shutdown
) | (
  cd "${BUILD_ROOT}"
  timeout --signal=TERM 20s env \
    PX4_SIM_MODEL=sihsim_quadx \
    PX4_SIMULATOR=sihsim \
    "${PX4_BIN}"
) >"${PX4_LOG}" 2>&1
px4_status="${PIPESTATUS[1]}"
set -e

if [[ "${px4_status}" -ne 0 ]]; then
  tail -n 120 "${PX4_LOG}" >&2
  exit "${px4_status}"
fi

grep -q "Simulation loop with 250 Hz" "${PX4_LOG}"
grep -q "Startup script returned successfully" "${PX4_LOG}"
grep -q "Ready for takeoff" "${PX4_LOG}"
grep -q "Running, disconnected" "${PX4_LOG}"
grep -q "Exiting NOW" "${PX4_LOG}"
chmod 664 "${PX4_LOG}"
echo "PX4 SIH boot smoke test passed"
