# Interface contract

## Coordinate frames

| 프레임 | 의미 | 규약 |
|---|---|---|
| `map` | 로컬 지도 기준 | ROS ENU |
| `odom` | 연속 VIO 기준 | ROS ENU |
| `base_link` | UAV 본체 | ROS FLU |
| `camera_<n>` | 각 어안카메라 optical frame | ROS optical convention |
| PX4 local/body | 비행제어 내부 | NED/FRD |

ENU/FLU에서 NED/FRD로의 변환은 PX4 어댑터 한 곳에서만 수행한다. 핵심 안전 로직과 플래너는 ROS ENU/FLU를 사용한다.

## Remote perception envelope

요청 프레임에는 다음 필드가 필요하다.

- `schema_version`
- `capture_id`: 실행 전체에서 유일한 문자열
- `sequence`: onboard 카메라 파이프라인의 단조 증가 번호
- `capture_monotonic_ns`: onboard 캡처 시각
- `camera_ids`와 각 RGB 이미지의 shape/encoding
- 선택적인 동일 해상도 `png16` metric depth와 `meters_per_unit` (0은 미관측, 값은 광선 방향 radial range)
- `calibration_id`

응답은 요청의 `capture_id`, `sequence`, `capture_monotonic_ns`를 수정 없이 복사하고 사람별로 다음을 제공한다.

- `track_id`
- `actions`: `neutral`, `carrying`, `pointing_like`, `aiming_like`, `unknown`
- `uav_alignment_probability`
- `object_association_probability`
- `distance_m`
- `track_confidence`, `pose_confidence`, `uncertainty`
- `threat_azimuth_rad`, `threat_elevation_rad`
- 가능한 경우 `threat_position_enu`; metric depth나 보정이 없으면 원격 backend는 성공한 빈 장면으로 처리하지 않고 실패한다.

원격 처리 시작·종료 시각은 성능 로그로만 쓰며 안전 freshness 계산에는 쓰지 않는다.

### Remote wire format

배포 기준 요청에는 하부 단일 어안카메라 스트림 하나가 들어간다. 전송 프로토콜 자체는 향후 확장을 위해 `OMNICAP1` magic, JSON header 길이, JSON header, 카메라별 압축 RGB와 선택적인 lossless uint16 depth 바이트를 순서대로 붙이는 형식을 유지한다. 스트림별 CRC32, 최대 8개 카메라, 스트림당 8 MiB, 전체 48 MiB, RGB-깊이 5 ms 동기 오차 제한을 검증한다. HTTP 요청과 응답은 프로젝트 내부 key 파일의 HMAC-SHA256으로 인증한다. 운영 서버는 `package.module:factory` 형식의 실제 backend가 없으면 시작하지 않는다.

연결은 keep-alive로 재사용하며 호출 timeout 기본값은 500 ms다. 송신 작업자는 `LatestFrameBuffer` 한 칸만 사용하여 추론 중 쌓인 프레임을 오래된 순서대로 처리하지 않는다.

공유키는 `PYTHONPATH=src python3 scripts/create_remote_key.py`로 한 번만 생성한다. 기본 경로는 Git에서 제외된 `config/secrets/remote_perception.key`이며 권한은 `0600`이다. 기존 파일은 절대 덮어쓰지 않는다.

평문 HTTP endpoint는 `localhost`와 loopback IP에서만 허용한다. 실제 원격 컴퓨터에는 HTTPS를 사용하고 서버의 `--tls-cert`/`--tls-key` 및 onboard 노드의 `remote_ca_file`을 모두 프로젝트 내부 파일로 지정한다. HMAC은 요청 무결성과 양단 공유키 인증을, TLS는 영상과 결과의 기밀성을 담당한다.

## ROS 2 topic boundary

| Topic | Producer | Consumer | QoS intent |
|---|---|---|---|
| `/omni/capture/envelope` | onboard capture | remote perception | best effort, depth 1 |
| `/omni/perception/threats` | remote perception | onboard gate | best effort, depth 1, finite lifespan |
| `/omni/safety/state` | safety manager | operator/planner | reliable, transient local |
| `/omni/safety/alert` | safety manager | operator | reliable |
| `/omni/planner/candidates` | planner adapter | arbiter | best effort, depth 1 |
| `/omni/planner/validated_setpoint` | collision validator | PX4 command guard | best effort, depth 1, 120 ms app TTL |
| `/omni/mission/validated_setpoint` | normal mission validator | PX4 command guard | best effort, depth 1, 120 ms app TTL |
| `/omni/navigation/odometry` | metric fisheye VIO bridge | temporal mapper/safety manager | best effort, depth 1, 100 ms app TTL |
| `/omni/navigation/map` | temporal fisheye mapper 또는 legacy map bridge 중 하나 | safety manager/planner | best effort, depth 1, 150 ms app TTL |
| `/omni/planner/ready` | planner adapter | safety manager | best effort, depth 1, 500 ms app TTL |
| `/omni/flight/authorize_offboard` | operator service | PX4 command guard | `SetBool`; valid PX4 odometry required |
| `/fmu/in/offboard_control_mode` | PX4 adapter | PX4 | PX4 recommended QoS |
| `/fmu/in/trajectory_setpoint` | PX4 adapter | PX4 | PX4 recommended QoS |

센서와 원격 결과에는 최신 값 우선의 depth 1 정책을 사용한다. 경고와 상태 전환 이벤트에는 reliable을 사용한다. DDS lifespan 외에도 애플리케이션 계층에서 단조 시각을 재검증한다.

`unknown_is_occupied=true`일 때 `/omni/navigation/map`은 `x/y/z` 외에 float
`occupancy` field를 포함해야 한다. `1.0`은 occupied, `0.0`은 촬영 광선으로
확인한 known-free voxel이다. field가 없거나 known-free voxel이 하나도 없으면
플래너는 지도를 거부한다. temporal mapper와 legacy point-cloud bridge가 같은
토픽을 동시에 발행해서는 안 된다.

PX4 command guard는 `/omni/flight/authorize_offboard`가 승인되기 전에는 Offboard heartbeat도 내보내지 않는다. 승인 후에는 유효한 NED odometry가 있는 동안 heartbeat만 선행 송출하며 trajectory setpoint는 PX4가 실제 Offboard 상태에 들어간 뒤에만 발행한다. PX4가 Offboard에서 이탈하거나 odometry가 만료되면 승인을 자동 폐기하고 운영자의 재승인을 요구한다. arm 및 모드 전환 명령은 이 서비스가 수행하지 않는다.

ROS `CaptureEnvelope`에도 카메라 드라이버가 기록한 `capture_monotonic_ns`를 별도 필드로 넣는다. `std_msgs/Header.stamp`를 단조시각으로 재해석하지 않는다. `remote_perception_client`는 depth-1 입력을 한 개짜리 비동기 송신 mailbox로 옮기며, 응답 또한 최신 sequence 하나만 ROS에 발행한다.

`/omni/safety/authorize_recovery` (`std_srvs/SetBool`)는 실제 비행에서 운영자가 위험 해제 후 복귀를 명시적으로 승인할 때만 사용한다. 새 `ABORT` 또는 `NORMAL` 전환 시 기존 승인은 자동 폐기된다.

`safety_supervisor`는 실행마다 `logs/<experiment_id>/`를 만들고 상태 전환을 append-only `events.jsonl`에 기록한다. 설정 SHA-256, 위험 구성요소, 항법·지도·플래너 건강상태, 위치와 추적 인원 수를 함께 남기며 기존 실험 디렉터리는 덮어쓰지 않는다.

`SafetyState`는 현재 위험의 방위각·고도각·거리와 `threat_valid`를 함께 전달한다. `ABORT` 진입 당시의 ENU 위치는 `recovery_reference_enu`로 보존된다. 원격 freshness 제한 때문에 새 관측이 사라져도 이미 시작된 `ABORT`가 잘못된 기본 방향으로 이동하지 않도록, safety manager는 해당 상태가 끝날 때까지 마지막 유효 위험 기하를 유지한다.

동시에 관측된 모든 사람은 `person_track_ids`, ENU 위치·속도·관측 단조시각·위치 불확실성 배열로 플래너에 전달된다. 배열 길이가 다르거나 값이 비정상이면 전체 목록을 거부한다. 최고 위험 사람은 상태 전환과 위험 반대 방향을 정하는 데 쓰고, 전체 사람 목록은 경로의 최소 사람 거리와 동적 충돌 예측에 쓴다.

`safety_planner`는 30 Hz에서 다음 순서로 동작한다.

1. `map` 프레임의 odometry와 occupied/free `PointCloud2`가 각각 100 ms/150 ms 이내인지 확인한다.
2. `ABORT`에서는 5 Hz 2.5D known-free route search로 벽을 우회하는 다음 waypoint를 구하고, 그 국소 진행방향의 수직 평면에서 난수 후보 23개와 중심 fallback 1개를 생성한다. route를 만들 수 없는 열린 공간 fallback은 공격자에서 진입 위치를 통과하는 도주축의 4 m 전방 평면에서 난수 후보 24개를 생성한다. `RECOVERY`에서도 5 Hz로 저장된 기준 위치를 향한 known-free 경로를 만들며, route가 없을 때만 직접 및 좌우 60° 후보를 호환 fallback으로 사용한다. 위치·속도 허용오차 안에서는 새 후보 발행을 멈추고 command guard의 hold로 안정화한다.
3. 전체 후보를 정적 점군, 모든 관측 인물의 위치·속도·불확실성, 최소거리 및 지오펜스로 재검증한다.
4. 선택된 경로의 현재 설정상 520 ms look-ahead 지점만 120 ms 유효 setpoint로 발행한다.
5. 어떤 조건이라도 충족하지 못하면 setpoint를 발행하지 않아 PX4 command guard가 현재 위치 호버링을 선택하게 한다.

## Verified legacy topics

고정한 외부 소스에서 확인한 실제 연결 지점은 다음과 같다.

- D2SLAM quad-camera input: `/oak_ffc_4p/assemble_image`
- D2SLAM IMU input: 기본 예시 `/mavros/imu/data_raw`
- D2SLAM VIO output: `odometry`, `imu_propagation`
- D2SLAM depth output: `/depth_estimation/pointcloud`
- EGO-Planner map input: `/grid_map/cloud`
- EGO-Planner odometry input: `/grid_map/odom`
- EGO-Planner trajectory output: `/planning/bspline`
- EGO-Planner sampled command output: `/position_cmd` 또는 launch remap의 `planning/pos_cmd`

어댑터가 토픽 이름을 parameter로 받게 해 외부 소스 내부의 하드코딩을 수정하지 않는다.

위 목록은 고정 소스에서 확인한 ROS 1 토픽이다. 현재 저장소의 실행 노드는 ROS 2 Humble이므로 표준 `nav_msgs/Odometry`와 `sensor_msgs/PointCloud2`를 ROS 2의 `/omni/navigation/*`로 전달하는 브리지는 아직 배포 환경에서 검증해야 한다. EGO-Planner의 사용자 정의 `Bspline`/`PositionCommand`를 PX4에 직접 연결하지 않으며, 연결하더라도 `ValidatedTrajectory` 후보로 변환한 뒤 onboard 검증기를 반드시 통과시킨다.
