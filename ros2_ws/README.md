# ROS 2 workspace

목표 배포판은 Ubuntu 22.04의 ROS 2 Humble과 PX4 v1.16/`px4_msgs` release/1.16이다. `external/vendor/px4_msgs`를 이 workspace의 `src/` 아래로 복사하지 않고 colcon invocation에서 별도 base path로 연결하거나, 필요 시 프로젝트 내부 심볼릭 링크를 만든다.

호스트에는 `ros2` 실행 환경이 없지만 `ros:humble-ros-base-jammy` 컨테이너에서 `omni_safety_interfaces`, `px4_msgs`, `omni_safety_ros`의 colcon 빌드를 검증했다. 빌드 산출물은 이 폴더의 `ros2_ws/build`, `ros2_ws/install`, `ros2_ws/log`에 저장된다.

```bash
scripts/build_ros2_in_docker.sh
```

핵심 상태 로직은 ROS 2와 독립적이며 루트의 CPU 단위시험으로 검증된다.

고정 D2SLAM의 ROS 1 표준 메시지가 bridge로 ROS 2에 노출된 뒤에는 `navigation_adapter`가 `world`/`imu` 프레임을 검증하고 `/omni/navigation/odometry`와 `/omni/navigation/map`으로 정규화한다. ROS 2 메시지 왕복 smoke test는 Humble 환경에서 다음과 같이 실행한다.

```bash
bash scripts/smoke_ros2_navigation_adapter.sh
```

상태기계, 안전 궤적 생성기, 최종 PX4 명령 guard를 하나의 결정론적 시나리오로 검증하려면 다음 시험을 실행한다. 시험은 실제 기체나 GPU를 사용하지 않고 ROS 2 메시지만 주입한다. 결과는 `logs/integration/ros2_closed_loop_smoke.json`에 남는다.

```bash
bash scripts/smoke_ros2_closed_loop.sh
```

실제 PX4 SIH와 DDS를 연결해 운영자 승인, Offboard heartbeat 선행 송출, 비무장 Offboard 전환, guard hold setpoint까지 확인하는 시험은 프로젝트 루트에서 실행한다. 이 시험은 arm 명령을 보내지 않는다.

```bash
scripts/smoke_px4_offboard_handshake.sh
```

같은 비무장 PX4 SIH에 supervisor·planner·guard 전체를 연결하고 실제 PX4 status/odometry를 사용해 위험 상태 전환과 안전 setpoint를 검증하려면 다음을 실행한다. 인식·지도 입력만 결정론적 시험 데이터이며 결과는 `logs/sitl/px4_full_closed_loop.json`에 남는다.

```bash
scripts/smoke_px4_full_closed_loop.sh
```
