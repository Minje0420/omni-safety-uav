# External component plan

외부 코드는 `external/sources.lock.json`의 정확한 커밋으로 고정하며 `scripts/fetch_sources.py`가 프로젝트 내부의 `external/vendor/`에만 내려받는다. 가져오는 행위는 빌드나 GPU 실행을 포함하지 않는다.

| 역할 | 재사용 구현 | 연결 방식 | 라이선스 주의 |
|---|---|---|---|
| 어안 VIO·보정 구조 | OmniNxt | 어안 투영·토픽·보정 구조 참고(본 프로젝트의 하부 단일 카메라 구성에 맞춰 축소) | 저장소에 명시적 LICENSE가 보이지 않아 재배포 전 확인 |
| 어안-관성 VIO/Depth | D2SLAM `pr_fix_main` | 하부 단일 어안 구성으로 조정한 ROS 1 토픽을 정규화 어댑터에 입력 | GPL-3.0 |
| 하부 단일 어안 입력 | 실제 센서의 vendor driver(기종 미정) | 단일 RGB/IMU → stamped frame bridge | 센서 선정 후 라이선스 확인 필요 |
| 카메라 보정 | quarterKalibr | 결과 YAML을 calibration adapter가 읽음 | 명시적 LICENSE 확인 필요 |
| 지역 경로계획 | EGO-Planner | `PlannerPort` 구현체 | GPL-3.0 |
| 비행제어 | PX4 v1.16 + `px4_msgs` release/1.16 | uXRCE-DDS ROS 2 adapter | BSD-3-Clause |
| PX4-ROS 2 전송 | Micro XRCE-DDS Agent v2.4.2 | PX4 SITL client의 UDP 8888을 ROS 2 DDS로 연결 | Apache-2.0 |
| 객체 검출 | MMDetection | 원격 perception service 내부 | Apache-2.0 |
| 신체 포즈 | MMPose | 원격 perception service 내부 | Apache-2.0 |
| 시간 행동 | MMAction2 | track clip/keypoint 입력 | Apache-2.0 |
| 추적 기준선 | ByteTrack | 단일 어안 스트림 추적 후 원형 주변부·가림 구간 시간 연결 | MIT |

Ultralytics는 편리하지만 AGPL 조건이 전체 통합 결과에 미치는 영향이 커 기본 구현에서 제외했다. 필요하면 별도 프로세스 어댑터와 라이선스 검토 후 선택할 수 있다.

## Compatibility boundary

D2SLAM, 기존 카메라 드라이버와 EGO-Planner는 ROS 1 중심이고, 현재 PX4 연결은 ROS 2가 기준이다. 한 프로세스에서 억지로 합치지 않고 다음 경계를 둔다.

1. ROS 1 perception/navigation domain은 기존 토픽을 유지한다.
2. bridge adapter가 pose, point cloud, image envelope만 정규화한다.
3. 안전관리기와 PX4 adapter는 ROS 2 domain에서 실행한다.
4. 프레임 이름과 변환은 `docs/interfaces.md` 계약을 따른다.

이 구조는 기존 프로젝트의 내부 코드를 대규모 수정하지 않고 연결하기 위한 것이다.
