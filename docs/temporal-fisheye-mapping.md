# 단일 어안 시간적 매핑

## 구현 범위

단일 RGB 어안영상 한 장에서는 metric depth가 관측되지 않는다. 이 구현은 서로
다른 시각에 촬영한 동일 특징점과 IMU가 결합된 VIO의 metric pose 두 개를 이용해
시간적 스테레오를 구성한다.

```text
raw fisheye Image ─→ forward/backward LK feature tracking ─┐
                                                          ├→ bearing-ray triangulation
capture-time VIO Odometry ─→ pose interpolation ──────────┘
                                                          ↓
                                         occupied/free/unknown rolling voxels
                                                          ↓
                              /omni/navigation/map (PointCloud2 + occupancy)
```

ROS 노드는 위치를 자체 추정하지 않는다. `/omni/navigation/odometry`에는 어안과
IMU를 사용하는 VIO 또는 동등한 metric odometry가 들어와야 한다. 현재 저장소의
`navigation_adapter`는 이 표준 경계를 제공하지만, 실제 단일 어안 VIO 엔진과
카메라 드라이버는 기체에서 별도로 연결·검증해야 한다.

## 깊이 생성

원본 Mei 어안 모델에서 픽셀을 단위 광선으로 직접 변환한다. 파노라마 또는
원근영상 전체를 만들지 않는다. Lucas–Kanade 광류를 앞뒤로 계산하고 왕복 오차가
1.5 px 이하인 특징만 남긴다. 두 촬영 위치 사이의 baseline, 광선 시차, 광선 간
최근접 거리와 거리 범위가 모두 설정을 통과할 때만 3D 점을 생성한다.

기본 gate는 다음과 같다.

| 항목 | 값 |
|---|---:|
| 최대 특징 | 800 |
| 최소 추적 특징 | 80 |
| 최소 baseline | 0.08 m |
| 최소 시차 | 1.0° |
| 최대 광선 불일치 | 0.20 m |
| 유효 거리 | 0.40–15.0 m |
| 최대 keyframe 시간 | 500 ms |
| 최대 odometry 보간 간격 | 50 ms |

조건을 만족하지 않으면 잘못된 깊이를 채우지 않고 해당 프레임에서는 지도를
발행하지 않는다.

## 빠른 rolling 점유지도

현재 기본 구현은 외부 Wavemap을 필수 의존성으로 만들지 않는 작은 log-odds voxel
map이다. voxel은 `occupied`, `known-free`, `unknown` 중 하나이며 기본 해상도는
0.5 m, 반경은 12 m다. 삼각측량 표면 voxel은 occupied evidence를 받고, 카메라와
표면 사이의 광선 voxel은 free evidence를 받는다.

- known-free evidence: 500 ms 뒤 만료
- occupied evidence: 5 s 뒤 만료
- 반경 12 m 밖 voxel: 즉시 제거
- 최대 voxel 수: 500,000

발행하는 `PointCloud2`에는 `x`, `y`, `z`, `occupancy` float field가 들어간다.
`occupancy=1`은 점유, `0`은 관측된 자유공간이다. 안전 플래너는 설정상
`unknown_is_occupied=true`일 때 occupancy field가 없거나 자유 voxel이 없는 지도를
거부하며, 후보 궤적이 unknown voxel을 통과해도 거부한다.

Wavemap 또는 nvblox는 동일한 occupied/free 출력 계약을 구현하는 후속 backend로
교체할 수 있다. 우선 이 작은 baseline으로 실제 end-to-end p99와 지도 recall을
측정한 뒤 탑재 컴퓨터에 따라 backend를 선택한다.

## ROS 2 실행

실제 보정 파일 `config/calibration/<id>.json`이 있어야 한다. D2SLAM 어댑터에서
odometry만 받고 기존 depth point cloud는 전달하지 않는 예시는 다음과 같다.

```bash
ros2 launch omni_safety_ros onboard.launch.py \
  project_root:=/workspace \
  enable_navigation_adapter:=true \
  forward_navigation_pointcloud:=false \
  enable_temporal_fisheye_mapper:=true \
  fisheye_calibration_id:=<actual-calibration-id> \
  fisheye_camera_id:=fisheye_down \
  fisheye_image_topic:=/omni/camera/fisheye/image_raw
```

기존 point-cloud adapter와 temporal mapper를 동시에 `/omni/navigation/map`에
연결하면 안 된다.

## 아직 필요한 실제 검증

- 단일 어안–IMU VIO 엔진 및 하드웨어 시간동기 연결
- 실제 Mei intrinsics와 camera-to-body extrinsics
- 모션 블러·저조도·무텍스처 벽에서 깊이 recall 측정
- 어안이 보지 못하는 천장과 상부 공간 처리
- 실기체에서 image capture부터 map publish까지 p50/p95/p99 측정
- 속도별 관측 자유거리와 전체 정지거리 비교

이 항목이 없으면 30 m/s 실내 안전 지도로 간주하지 않는다.
