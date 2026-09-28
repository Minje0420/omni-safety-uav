# Omni Safety UAV

대화 컨텍스트가 갱신될 때는 [프로젝트 컨텍스트](docs/project-context.md)에서 목적·현재 상태·문서 우선순위를 먼저 복원한다.
이 저장소의 작업 방식, 특히 GPU micro-batch 조정과 긴 작업의 확인 주기는 [AGENTS.md](AGENTS.md)를 따른다.

현재 활성 연구는 [드론 하부 단일 어안카메라 자신을 향한 조준 판별 98% 목표](docs/uav-self-aim-98.md)다.
기존 RGB 분류 모델의 `aiming_like`는 카메라 지향 정답이 아니며, 현재 보유 자료에는
직접 목표를 검증할 라벨이 없다. 기존 [고정 RGB 카메라 모델](docs/security-camera-target.md)은
초기 가중치 후보이며, 실제 하부 어안·기체 운동 조건의 성능으로 전용하지 않는다.
[항공 RGB 보조 전이 시험](docs/uav-self-aim-98.md#공개자료-확인-범위)에서도 기존
분류기의 소총 모형 감지는 촬영 그룹 4/70에 그쳐, 목표 모델의 검증 없이
기존 모델을 그대로 사용하는 것은 부적절하다.

앞서 완료한 **보안 카메라 RGB 이미지 분류**는 [`docs/security-rgb.md`](docs/security-rgb.md)에 별도로 정리했다. 일상 행동·총기 휴대·조준 유사 행동을 분류하는 독립 학습/추론 모듈이며 아래의 기존 UAV 통합 코드와 연결하지 않는다.

RGB 모델의 GPU 학습과 원본 이미지 평가를 완료했다. [실행 명령](docs/security-rgb.md#바로-실행), [시험 결과와 한계](models/security_rgb/resnet18_regions_v1/evaluation.md)를 확인할 수 있다. 이는 주요 인물 한 명 기준의 연구용 모델이며 현장 무오류 동작이나 다인 장면 전체의 안전 판정을 보장하지 않는다.

기체 하부 단일 어안카메라 영상의 위험행동 인식 결과를 안전한 UAV 상태 전환에 연결하는 연구용 통합 프로젝트다. 상세 연구 목표와 완료 조건은 [`goal.md`](goal.md)를 기준으로 한다.

기준 카메라 구성은 기체 하부 중앙에 아래를 향해 장착한 단일 200° 어안렌즈다. 하방 반구에서 360° 방위각을 관측하지만 전 구면 카메라는 아니며, 시뮬레이션 명목 배치는 `config/simulation/maniskill_underbody_rig.json`에 둔다. 실제 기체에서는 반드시 실측 보정값으로 교체한다.

기체의 속도·가속도·제동감속도·저크·제어응답·충돌반경은 `config/vehicles/`의 선택형 프로파일로 관리한다. 단일 어안 시간적 지도는 [`docs/temporal-fisheye-mapping.md`](docs/temporal-fisheye-mapping.md), 지도 지연 안전여유는 [`docs/mapping-latency.md`](docs/mapping-latency.md), 구현된 난수 action-chunk 방식은 [`docs/avoidance-method.md`](docs/avoidance-method.md)에 정리했다.

이 저장소의 새 코드는 기존 비행·SLAM·경로계획·인식 구현을 대체하지 않는다. 기존 구현을 어댑터로 연결하고, 이 프로젝트가 새로 담당하는 부분은 다음으로 제한한다.

- 원격 인식 결과의 지연·순서·유효성 검사
- 사람별 위험 증거 융합과 불확실성 처리
- `NORMAL → CAUTION → ABORT → RECOVERY` 안전 상태기계
- 세 종류의 독립 실행 주기 관리
- 외부 플래너와 PX4 사이의 안전 명령 중재
- 종단간 로그와 재현 가능한 평가

## 기본 실행 주기

| 루프 | 위치 | 기본 주기 | 역할 |
|---|---|---:|---|
| 기본 비행 제어 | 기체/컴패니언 | 50 Hz | PX4 offboard 생존 신호와 안전 setpoint 유지 |
| 원격 탐지 | 원격 GPU 컴퓨터 | 2/5/10 Hz 가변 | 정상 2 Hz, 후보 5 Hz, `CAUTION`·`ABORT` 10 Hz |
| 실내 우회 중심경로 | 기체/컴패니언 | 5 Hz | known-free 2.5D 그래프에서 복도·문·벽 끝 우회 |
| 위험회피 계획 | 기체/컴패니언 | 30 Hz | 난수 action chunk 재검증·안전거리 확보·회복 |

PX4 내부 자세·각속도 제어기는 이보다 높은 자체 주기로 계속 실행된다. 원격 컴퓨터는 관측 결과만 보내며 비행 setpoint를 직접 생성하지 않는다.
사람 또는 물체 후보가 생기면 5 Hz로 즉시 올라가고, `CAUTION` 또는 `ABORT`에서는 10 Hz로 올라간다. `RECOVERY`에서는 5 Hz, 후보가 없는 `NORMAL`에서는 2 Hz로 내려간다. 위험 상태관리 자체는 50 Hz를 유지한다.

## 빠른 확인

GPU나 ROS 없이 핵심 안전 로직을 확인할 수 있다.

```bash
python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 scripts/demo_replay.py
```

이 명령들은 모델 학습을 수행하지 않는다.

전체 CPU 검증과 고정 외부 소스 확인은 `scripts/verify_cpu.sh`, ROS 2 Humble 빌드는 `scripts/build_ros2_in_docker.sh`로 반복할 수 있다.

PX4 v1.16.2 SIH와 ROS 2 전송 계층은 다음 순서로 재현한다. 마지막 시험은 실제 기체를 arm하지 않고 `VehicleStatus` 한 건만 수신한다.

```bash
scripts/build_px4_sitl.sh
scripts/build_xrce_agent_in_docker.sh
scripts/smoke_px4_sih_boot.sh
scripts/smoke_px4_ros2_transport.sh
scripts/smoke_px4_offboard_handshake.sh
scripts/smoke_px4_full_closed_loop.sh
```

결정론적 폐루프 시뮬레이션은 다음 명령으로 프로젝트 내부 보고서를 갱신한다.

```bash
PYTHONPATH=src python3 scripts/run_closed_loop_sim.py
```

초기 속도·위협 방위와 거리·지도 나이·지도 중단·실내 구조·난수 시드를 바꾸는
100회 회피 Monte Carlo는 다음 명령으로 재현한다.

```bash
PYTHONPATH=src python3 scripts/run_avoidance_monte_carlo.py \
  --trials 100 --required-successes 95 --workers 8 --duration-s 45
```

고정 캠페인 시드 `20260921`은 98/100, 조정에 쓰지 않은 홀드아웃 시드
`20261021`은 96/100으로 통과했다. 성공은 `ABORT` 진입, 4 m 단계의 90% 이상
이탈, 사람 6 m·장애물 2 m·지오펜스 준수, 위험 해제 후 기준점 0.35 m 이내
복귀와 `NORMAL` 전환을 모두 만족한 경우만 센다. 상세 조건과 실패도 각각
`logs/simulation/avoidance_monte_carlo_100.json`,
`logs/simulation/avoidance_monte_carlo_holdout_100.json`에 보존한다. 이는 최대
3.1 m/s 시뮬레이션 프로파일의 기구학 검증이지 실제 비행 또는 발사체 회피
성공률이 아니다.

현재 보고서 `logs/simulation/closed_loop_report.json`에서는 지속 위험과 정적 장애물 시나리오가 모두 `NORMAL → CAUTION → ABORT → RECOVERY → NORMAL`로 끝나며 보고서 자체의 검증 gate도 통과한다. 지도 중단 시 새 회피 명령은 차단되고 기체 프로파일의 제동 한도 안에서 관성 이동 후 정지하며, 원격 결과 중단만으로는 `ABORT`에 들어가지 않는다.

ManiSkill 3의 headless CPU 물리 장면은 별도 conda 환경에서 재현한다.

```bash
scripts/setup_maniskill_conda.sh
MPLCONFIGDIR=.cache/matplotlib PYTHONPATH=src \
  .conda/maniskill/bin/python scripts/run_maniskill_sim.py
```

결과는 `logs/simulation/maniskill_report.json`에 저장된다. UAV는 충돌체가 있는 kinematic 대리 모델이며, 회전익 공력은 기존 PX4 SIH 경로가 담당한다.

## 저장소 레이아웃

```text
config/             실행 주기·지연·위험 임계값
data/               원본·가공·합성 데이터와 주석
docs/               아키텍처·인터페이스·안전 설계
external/           고정 버전의 외부 공개 구현
logs/               비행·재생·평가 로그
models/             사전학습·학습·내보내기 모델
scripts/            재생, 검증, 외부 소스 준비 도구
src/omni_safety/    프레임워크 독립 핵심 안전 로직
tests/               CPU에서 실행 가능한 단위·통합 시험
```

모든 데이터, 모델, 외부 소스와 실행 결과는 프로젝트 루트 아래에만 저장한다. 절대경로는 `config/paths.json` 한 곳에서 결정하며 외부 경로는 기본적으로 거부한다.

## 현재 통합 방침

- 어안-관성 VIO: 실기체에서 검증한 단일 어안–IMU metric odometry를 표준 ROS `Odometry`로 연결
- 어안 Depth/Map: ROS 2 `temporal_fisheye_mapper`가 raw Mei 어안 특징과 capture-time odometry로 시간적 깊이 및 occupied/free/unknown rolling map 생성
- 카메라: 하부 단일 어안 드라이버와 실측 보정 도구 연결
- 경로계획: EGO-Planner 계열을 `PlannerPort` 뒤에서 연결
- 비행제어: PX4 v1.16 계열과 ROS 2 `px4_msgs` 연결
- 인식: 모델 종속 코드를 원격 perception service 어댑터로 격리

ROS 2 안전관리기·fallback 플래너·PX4 명령 가드는 구현되어 있고 Humble 컨테이너에서 빌드된다. PX4 SIH에서는 DDS 상태·odometry 수신, 운영자 승인 기반 비무장 Offboard handshake, 실제 SIH 상태를 사용한 전체 안전 상태 체인 및 PX4 uORB abort setpoint 수신까지 통과했다. D2SLAM/OAK/EGO-Planner 고정 소스는 ROS 1 catkin 기반이므로 실제 기체 연결에는 표준 `Odometry`/`PointCloud2` 브리지와 카메라 캡처 어댑터가 추가로 필요하다. 이 부분은 현재 완료된 것으로 간주하지 않는다.

## 현재 구현 경계

- 완료: 설정·경로 격리, 기체별 동역학 프로파일, raw Mei 어안의 광류·시간적 삼각측량과 occupied/free/unknown rolling map baseline, PointCloud2/odometry 센서시각 freshness, 현재 속도·가속도 및 p99 명령지연 rollout, 지도 나이 방향별 벽 여유, 5 Hz 2.5D ABORT·RECOVERY 실내 우회 중심경로, 난수 action chunk, 안전거리 달성 latch와 clear-hold, 회복 종단 포착, 전체 swept 경로 검증, 원격 HMAC+TLS 전송, 2/5/10 Hz 가변 탐지, 위험 융합, 상태기계, PX4 단일 명령 가드, CPU·ManiSkill·100회 Monte Carlo 폐루프 시험
- 데이터 준비: Firearm Actions v2, YouTube-GDD, SOHAS와 사전학습 가중치를 검증했으며, 탐지용 5,000장 8방위 어안 파생본을 `data/derived/youtube_gdd_fisheye_360/`에 생성·검증했다.
- GPU 인식 기준선: RTMDet-tiny 원근·360° 합성 어안 detector, ResNet-18 총기/유사물체 제안 검증기와 TSM 행동분류기의 학습·held-out 평가를 완료했다. 원근 detector mAP은 0.6393, 같은 모델의 360° 합성 어안 전이 mAP은 0.1701, 어안 직접학습 모델은 0.4412(+0.2711), 제안 검증기는 recall 0.9590·specificity 0.9953, 행동분류 top-1은 0.8119이다. 상세 결과는 [`logs/evaluation/openmmlab/evaluation_summary.md`](logs/evaluation/openmmlab/evaluation_summary.md)와 [`models/trained/firearm_verifier/metrics.json`](models/trained/firearm_verifier/metrics.json)에 있다. 동일 test 101개에서 1프레임 TSN과 8프레임 TSM을 비교한 결과 top-1은 0.3861→0.8119, macro-F1은 0.1191→0.5191로 개선됐고, 단순 휴대를 조준으로 오인한 비율은 46/47에서 1/47로 줄었다. 따라서 단일 프레임 모델은 절제실험으로만 보존하고 runtime에는 시간 모델을 유지한다. 상세 결과는 [`logs/evaluation/openmmlab/action_temporal_ablation.md`](logs/evaluation/openmmlab/action_temporal_ablation.md)에 있다. 시간적으로 동일한 등거리 어안 변환을 8프레임 전체에 적용해 30 epoch 미세조정한 후보도 8방위 합성 시험에서 평균 top-1 0.4493→0.4963, 조준 재현율 0.1579→0.7796으로 높아졌지만 비조준→조준 오탐이 15.08%→56.94%로 급증했고 원근 top-1도 0.8317→0.7921로 하락해 기각했다. 결과는 [`logs/evaluation/openmmlab/action_fisheye_augmentation_comparison.md`](logs/evaluation/openmmlab/action_fisheye_augmentation_comparison.md)에 있다. 960 fine-tune 후보는 중형 총기 성능은 개선했지만 소형 AP가 0이고 대형 총기 매칭과 640 총기 AR이 감소해 승격하지 않았다. 비교 결과는 [`logs/evaluation/openmmlab/fisheye_960_finetune_comparison.md`](logs/evaluation/openmmlab/fisheye_960_finetune_comparison.md)에 있다. 기본 runtime은 기존 360° 어안 640 모델과 제안 검증기를 유지한다. 실제 detector→verifier→pose→ByteTrack→행동 adapter GPU 스모크는 합성 어안 단일 시험 영상을 반복한 2D 실행 확인이며 실제 하부 카메라 성능을 뜻하지 않는다.
- 위험 gate 보정: runtime과 동일한 8프레임·CenterCrop TSM validation 출력으로 action 하한을 `0.626206`, entropy를 포함한 fused-danger 하한을 `0.468310`으로 보정했다. held-out의 `neutral/carrying/pointing_like` 61개는 강한 총기연결·UAV 정렬을 가정해도 ABORT 0건이었고 `aiming_like` ABORT는 기존 24/38에서 30/38로 늘었다. UAV 반대 조준 또는 검증된 총기 연결이 없는 counterfactual은 각각 0/101 ABORT였다. `unknown(PAH9)` 2개는 권총을 뻗어 이동하는 동작이므로 안전 음성으로 계산하지 않고 별도 보고했다. 결과는 [`logs/evaluation/openmmlab/action_risk_gate_calibration.md`](logs/evaluation/openmmlab/action_risk_gate_calibration.md)에 있다. 이는 실제 UAV 상대 3D 조준 라벨이 없는 공개 데이터 기준선이므로 실기체 validation으로 재보정해야 한다.
- 소형 객체 P2 절제: stride-4 P2 검출 레벨을 추가한 640 모델을 100 epoch 학습했다. held-out에서 중간 총기 IoU≥0.5 매칭은 32/60에서 34/60으로 늘었지만 작은 총기는 1/23으로 동일했고, 큰 총기는 510/517에서 503/517로 감소했다. 총기 AP/AR도 0.3425/0.5358에서 0.3338/0.5322로 낮아지고 실제 adapter p50은 31.21 ms에서 33.27 ms로 늘어 승격하지 않았다. 상세 비교는 [`logs/evaluation/openmmlab/fisheye_p2_comparison.md`](logs/evaluation/openmmlab/fisheye_p2_comparison.md)에 있다.
- 실제 비행 전 필수: 실제 리그 보정 파일, 검증된 단일 어안–IMU VIO, 자체 하부 어안 데이터, 실제 카메라·odometry 브리지, 실제 mapping p99 측정, 어안 미관측 상부 공간의 센서 보완 또는 운용 제한, 기체별 동역학 실측, PX4 임무동역학 SIL/HIL 및 통제 비행 검증
- 자체 하부 어안 촬영 형식과 안전·split 절차: [`docs/controlled-fisheye-collection.md`](docs/controlled-fisheye-collection.md)
- ABORT 이탈: 5 Hz로 현재 고도층의 연결된 known-free 공간을 검색해 벽을 돌아 위험원과 멀어지는 국소 중심경로를 만든다. 다음 line-of-sight waypoint 방향의 수직 평면에서 BLAKE2 키 기반 난수 목표 23개와 중심 fallback 1개를 생성한다. 우회 route가 없을 때는 공격자 좌표에서 ABORT 진입 위치를 통과하는 기존 직선 도주축 후보를 사용한다. 현재 관성·명령지연을 포함해 끝에서 정지 가능한 chunk 전체가 충돌·사람 거리·지오펜스·속도·가속도·제동·저크 검사를 통과해야 한다.
- RECOVERY 복귀: 4 m 단계의 90% 이상 이탈하기 전에는 위험이 사라져도 `RECOVERY`로 넘어가지 않는다. 안전거리 달성 뒤 위험 해제 확인 3초 동안은 추가 이탈 대신 hold한다. 이후 같은 known-free 그래프에서 저장한 ABORT 진입 위치를 향해 5 Hz로 국소 경로를 다시 찾는다. 기준점이 rolling map 밖이면 연결된 영역 안에서 가장 가까워지는 지점까지만 전진하며, 기준점 허용오차 안에 저속으로 들어오면 새 chunk를 중단하고 PX4 hold 상태에서 연속 안정화 시간을 확인한다.
- 금지 범위: 공격, 추격, 표적화, 위험원 접근, 발사체 탐지·추적·궤도예측·요격

외부 소스는 `external/sources.lock.json`의 커밋으로 고정한다. 라이선스와 연결 위치는 `docs/external-components.md`에 기록한다.

## 안전 범위

이 프로젝트는 연구용 위험경보·임무중단 시스템이다. 자동 공격, 사람 추격, 표적화 또는 무력 사용 기능을 포함하지 않으며 발사체 자체를 감지·예측·요격하지 않는다. 실제 비행 전에는 PX4 동역학 SIL/HIL, 지오펜스, 수동 개입, 비상정지와 별도의 시험 승인이 필요하다.
