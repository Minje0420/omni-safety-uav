# 저지연 지도와 기체별 안전 여유

## 권장 구조

정밀 전역 지도를 매 제어주기 완성하지 않는다. 회피에는 20~30 Hz의 거친
로컬 안전층을 사용하고, 회복에는 저주파 누적 지도를 사용한다. 현재 단일 어안
baseline은 시간적 삼각측량 결과를 즉시 occupied/free/unknown rolling voxel에
통합한다. 상세 계약은 [단일 어안 시간적 매핑](temporal-fisheye-mapping.md)에 있다.

```text
최근 metric depth ─→ NanoMap/RAPPIDS형 즉시 충돌 검사 ─┐
                                                       ├→ 난수 후보 승인
누적 depth/pointcloud ─→ nvblox/FIESTA/Wavemap 지도 ───┘
```

후보군은 다음과 같다.

| 후보 | 장점 | 제약 |
|---|---|---|
| [nvblox](https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_nvblox) | NVIDIA GPU 기반 TSDF/ESDF, ROS 2, 공식 Orin 계열 core timing 제공 | metric depth 또는 3D LiDAR와 CUDA 필요 |
| [FIESTA](https://arxiv.org/abs/1903.02144) | CPU 증분 ESDF, local map과 quadrotor onboard 검증 | ROS 1 중심의 오래된 통합 기반 |
| [Wavemap](https://github.com/ethz-asl/wavemap) | ARM CPU 지원, 다중 해상도·메모리 효율·명시적 free space | 직접 ESDF가 필요하면 별도 계층 필요 |
| [Voxblox](https://arxiv.org/abs/1611.03631) | CPU 단일 코어 실시간 TSDF→ESDF 기준선 | 최신 GPU 방식보다 업데이트 비용이 큼 |
| [NanoMap](https://arxiv.org/abs/1802.09076) | 최근 depth와 자세 이력을 지연 융합하고 pose uncertainty를 query에 반영 | 완전한 전역 지도는 아님 |
| [RAPPIDS](https://arxiv.org/abs/2003.01245) | 최신 depth 한 장에서 다수 궤적을 빠르게 검사, 30 Hz 실기 사례 | depth FOV 밖의 기억은 별도 지도 필요 |

Jetson Orin 계열이면 `nvblox + 최근 depth 직접 검사`, CPU 전용이면
`FIESTA 또는 Wavemap + NanoMap형 최근 프레임 검사`를 우선 비교한다.

## 전체 지연

지도 수신 시각이 아니라 센서 촬영 시각부터 실제 기체 응답까지 측정한다.

```text
Ttotal = Tsensor_to_map(p99)
       + Tplanning(p99)
       + Tcommand_transport(p99)
       + Tvehicle_response(p99)
```

현재 속도에서 지연 중 이동거리와 이후 제동거리를 더한다.

```text
dvehicle = vehicle_radius
         + 3 * position_sigma
         + tracking_error_p99
         + map_registration_error
         + voxel_half_diagonal

drequired = max(base_clearance, dvehicle)
          + distance_during_Ttotal
          + braking_distance
```

이 스칼라 값은 사전 설계용 하한이다. 런타임에서는 위치·속도·가속도 벡터를
명령 적용 시각까지 전파하고 기체 swept volume 전체를 지도와 검사해야 한다.

40 m/s에서는 지도 지연만으로도 다음 거리를 이동한다.

| 지연 | 이동거리 |
|---:|---:|
| 5 ms | 0.2 m |
| 10 ms | 0.4 m |
| 25 ms | 1.0 m |
| 50 ms | 2.0 m |
| 100 ms | 4.0 m |
| 200 ms | 8.0 m |

검토한 실내 상한 30 m/s도 20 ms 동안 0.6 m, 현재 설정의 전체 220 ms
센서-응답 예산 동안 단순 등속 기준 6.6 m를 이동한다. 따라서 최대속도 숫자만
30으로 바꿔서는 안 되며, 해당 탑재중량에서 제동감속도·저크·응답지연·추종오차를
실측하고 관측 가능한 자유공간이 전체 정지거리보다 클 때만 속도를 허용해야 한다.

따라서 map core가 수 ms여도 어안 전처리, metric-depth 추론, pose 정렬 및
제어기 응답을 포함한 end-to-end p99가 더 중요하다.

## 기체 프로파일

활성 프로파일은 `config/system.json`의 `vehicle_profile`로 선택한다.
속도·가속도·제동감속도·저크·응답지연·충돌반경·위치오차는
`config/vehicles/`에 기체별로 둔다. 계획기의 속도·가속도·저크 한도는 선택된
프로파일에서 주입된다.

`scripts/estimate_latency_envelope.py`는 활성 프로파일의 보수적 지연·제동
거리를 출력한다. 이 계산은 런타임 충돌 검사를 대신하지 않는다.

## 현재 구현 경계

- 기체 프로파일 선택과 값 검증: 구현됨
- 센서→지도→계획→명령→기체응답 p99 예산: 설정 및 사전 계산 구현됨
- 미측정 30/40 m/s 템플릿의 활성화 거부: 구현됨
- PointCloud2 원본 센서 시각으로 지도 나이를 계산하고 오래된 지도를 거부: 구현됨
- raw Mei 어안 광선, capture-time pose 보간, 시간적 광선 삼각측량: 구현됨
- occupied/free/unknown rolling voxel과 unknown 궤적 거부: 구현됨
- 현재 고도층 known-free 그래프의 5 Hz 국소 벽 우회와 동적 장애물 팽창: 구현됨
- 현재 속도·가속도에서 명령 적용시각까지 전파하는 vector rollout: 구현됨
- 기체 반경·위치/지도/추종 오차를 포함한 구형 swept-volume 검사: 구현됨
- 검증된 단일 어안–IMU VIO 엔진의 실기체 연결: 아직 미구현
- 어안 시야 밖 천장·상부 unknown 공간을 관측하는 기능: 센서 구성상 불가능
- 실제 fisheye metric-depth end-to-end latency benchmark: 아직 미측정

마지막 세 항목과 실기체 프로파일 보정이 완료되기 전에는 고속 실기체용
안전검증으로 간주하지 않는다.
