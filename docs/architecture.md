# Architecture

## Deployment split

```text
ONBOARD / TRUSTED SAFETY DOMAIN                 REMOTE GPU COMPUTER

fisheye capture ── stamped frame ─────────────→ detector + pose
      │                      lossy/bounded       tracker + temporal action
      │                      network             direction estimator
      │                                            │
      │        observation, original stamp         │
      └────────────────────────────────────────────┘
                           ↓
                 freshness/order gate
                           ↓
fisheye-IMU VIO ──────────→ capture-time pose ─┐
raw fisheye ─→ temporal depth ─→ rolling map ──┴→ risk fusion → safety state machine
                    │              │
                    │              └→ operator alert/log
                    ↓
             EGO-Planner adapter
                    ↓
              command arbiter
                    ↓
              PX4 ROS 2 adapter
```

원격 노드는 비행 명령을 발행할 권한이 없다. 기체에서 생성한 `capture_monotonic_ns`를 응답에 그대로 돌려주며, 기체는 자신의 단조 시계로 종단간 결과 나이를 계산한다. 따라서 양쪽 wall clock이 조금 달라도 안전 판단은 영향을 받지 않는다.

## Directed-firearm threat gate

원격 인식과 기체 내 회피기는 `ThreatObservation`/`SafetyState` 경계로 분리한다.
인식 모델은 비행 궤적을 생성하지 않고, 회피기는 영상 모델을 직접 호출하지 않는다.

```text
RTMDet person/gun proposal
        ↓
SOHAS hard-negative firearm verifier
        ↓
gun ↔ wrist/person association ─────────┐
TSM temporal aiming-like probability ──┼→ conjunctive danger score
3D arm vector ↔ person-to-UAV vector ──┘
                                           ↓ sustained 600 ms
                                      CAUTION → ABORT
```

`danger_score`는 세 필수 증거의 기하평균 게이트를 가중 증거에 곱한다. 따라서
단순 휴대(action 없음), UAV가 아닌 방향으로의 조준(alignment 없음), 휴대폰 지시
(firearm association 없음)는 거리와 영상 품질이 높아도 위험 점수를 만들 수 없다.
상태기계는 점수 외에도 action `0.626206`, alignment `0.60`, association
`0.55`의 개별 하한을 다시 검사하고, fused danger가 `0.468310` 이상인 증거가
600 ms 지속되어야 `ABORT`에 들어간다. action/danger 값은 runtime과 같은
8프레임·CenterCrop validation 출력, 분류 entropy 및 `CAUTION < ABORT` 상태기
제약으로 보정했다. held-out의 알려진 안전 행동 61개에서는 ABORT 0건을
유지하면서 조준 행동은 이전 24/38에서 30/38로 늘었다. 순수
`pointing_like=1.0`의 행동 증거는 0.60이라 action 하한을 통과하지 못한다.
상세 재현 결과는 [`../logs/evaluation/openmmlab/action_risk_gate_calibration.md`](../logs/evaluation/openmmlab/action_risk_gate_calibration.md)에 있다. 불확실하거나 오래된 결과는 `CAUTION`을 올릴 수는 있지만 `ABORT` 증거가 되지 않는다. 이 값은 공개 데이터 기준선이며 실제 하부 어안 리그 validation으로 다시 보정해야 한다.

행동 모델의 합성 어안 적응은 프레임별 독립 변형이 아니라 한 8프레임 clip 전체에 동일한 등거리 투영과 방위 회전을 적용한다. 이 방식으로 미세조정한 후보는 8방위 평균 조준 재현율을 높였지만 비조준→조준 오탐을 15.08%에서 56.94%로 늘리고 원근 성능도 낮췄으므로 runtime에 승격하지 않았다. [`../logs/evaluation/openmmlab/action_fisheye_augmentation_comparison.md`](../logs/evaluation/openmmlab/action_fisheye_augmentation_comparison.md)에 조건별 결과를 보존했다. 이 합성 변환은 하부 어안의 실제 거리·고도차·블러·가림을 재현하지 않으므로 자체 리그 데이터가 들어오기 전에는 위험 임계값을 다시 보정하지 않는다.

## Three independent rates

### Base control — 50 Hz onboard

- PX4 `OffboardControlMode` 생존 신호와 마지막으로 검증된 setpoint를 보낸다.
- ROS 2 노드가 멈추거나 2 Hz 아래로 떨어질 때 PX4 자체 offboard-loss failsafe가 마지막 방어선이 된다.
- setpoint는 offboard 모드에서만 발행한다.
- PX4 입력 토픽은 `px4_command_guard` 하나만 소유한다. 정상 임무와 안전 플래너는 각각 검증된 후보 토픽으로만 제출하며 PX4에 직접 발행하지 않는다.
- 항법 odometry, 지도 또는 planner heartbeat가 설정된 TTL을 넘으면 건강 상태를 자동으로 해제한다. 실제 입력을 받기 전의 시작 상태는 `unhealthy`다.

### Remote detection — adaptive 2/5/10 Hz remote

- 후보 없는 `NORMAL`: 2 Hz
- 사람·물체 후보 또는 `RECOVERY`: 5 Hz
- `CAUTION`·`ABORT`: 10 Hz
- 더 빠른 단계로 전환할 때는 느린 주기의 잔여 시간을 기다리지 않고 즉시 한 프레임을 dispatch한다.

- 카메라 전체 속도와 분리해 최신 프레임만 선택한다. 밀린 프레임을 순차 처리하지 않는다.
- 목표 종단간 지연은 200 ms, 300 ms부터 `DEGRADED`, 500 ms 초과 결과는 폐기한다.
- 캡처가 송신 대기열에서 100 ms 이상 기다렸다면 원격으로 보내기 전 폐기한다.
- 같은 캡처의 여러 사람 결과는 동일 sequence와 capture ID를 사용한다.

### Avoidance planning — 30 Hz onboard

- `ABORT`와 `RECOVERY`에서만 궤적을 다시 계산한다.
- 정적 지도, 동적 사람, 최소거리와 충돌확률 제약을 통과한 후보만 PX4 어댑터로 전달한다.
- 유효 후보가 없으면 임의 이동 대신 `FAILSAFE_HOLD`를 요청한다.
- EGO-Planner 미응답 시 fallback은 5 Hz 2.5D known-free 그래프 검색으로 현재 rolling map 안의 복도·문·벽 끝을 따라 위험원과 멀어지는 ABORT 국소 중심경로를 만든다. 미확인 공간과 동적 여유로 팽창한 벽은 통과하지 않으며, 다음 line-of-sight waypoint 주변에서 난수 후보를 만든다. 연결된 우회 경로가 없을 때만 공격자 좌표에서 ABORT 진입 위치를 통과하는 기존 직선 도주축 후보를 사용한다. RECOVERY도 같은 그래프로 저장 기준점을 향한 연결 경로 또는 가장 많이 진행할 수 있는 국소 경로를 만든다.
- 선택한 ABORT action chunk를 1초 동안 유지하면서 30 Hz로 최신 지도에 재검증한다. 다음 chunk에서는 갱신된 실내 route의 다음 waypoint로 난수 평면을 옮긴다. 직선 fallback일 때만 현재 도주축 진행도보다 평면을 다시 4 m 앞에 둔다. RECOVERY는 방향전환이 완료되기 전에 궤적이 반복 초기화되지 않도록 2초 chunk를 사용한다.
- 4 m 안전거리 단계의 90%를 달성하기 전에는 `RECOVERY`를 허용하지 않는다. 달성 뒤 신선한 관측에서 위험이 해제되면 3초 clear 확인 동안 추가 이탈 대신 hold하고, 확인이 끝난 뒤에만 복귀한다.
- RECOVERY가 위치·속도 허용오차에 들어오면 새 chunk 발행을 중단해 command guard가 위치 hold를 담당하게 하고, 연속 안정화 시간이 충족된 뒤에만 `NORMAL`로 전환한다.
- 원시 난수를 setpoint에 직접 더하지 않는다. 합성한 전체 후보가 속도·가속도·저크를 포함한 동일 검증기를 통과한 뒤에만 발행된다.
- ROS 2 `safety_planner`는 이 fallback을 실행 가능한 기본 경로로 제공한다. 매 tick마다 최신 odometry와 점군으로 전체 후보를 다시 검증하고 현재 설정의 520 ms look-ahead 지점만 120 ms 동안 유효하게 만든다. 플래너 또는 검증 노드가 멈추면 기존 setpoint는 자동 만료된다.

PX4 내부 저수준 제어주기는 PX4 설정을 따르며 이 애플리케이션의 세 주기와 별개다.

## Data ownership

모든 파일은 프로젝트 루트에 저장한다. `ProjectPaths`는 `config/paths.json`의 상대경로가 루트 밖으로 벗어나면 시작 단계에서 거부한다. 대용량 파일은 Git에서 제외하더라도 실제 저장 위치는 `data/`, `models/`, `logs/`, `external/vendor/` 중 하나여야 한다.

## Existing component boundaries

- 검증된 단일 어안–IMU VIO는 metric pose와 odometry quality를 제공한다. 현재 D2SLAM bridge는 표준 `Odometry` 경계의 통합 기준선이며 단일 어안 VIO 자체로 간주하지 않는다.
- `temporal_fisheye_mapper`는 raw Mei 어안 특징과 capture-time pose로 temporal depth 및 occupied/free/unknown point cloud를 제공한다.
- MMDetection/MMPose/MMAction2/ByteTrack 조합은 원격 관측 메시지를 제공한다.
- EGO-Planner는 향후 후보 궤적만 제공하며 최종 최소거리 검사는 `PlannerPort` 뒤에서 다시 수행한다. 현재 실행 가능한 기본 경로는 ROS 2 fallback 안전 플래너다.
- PX4는 저수준 안정화와 기체 failsafe를 담당한다.
- 이 프로젝트는 네 시스템 사이의 시간·좌표·상태·안전 계약을 담당한다.

## Integration maturity

핵심 안전 로직과 ROS 2 노드는 CPU 단위시험, Humble 빌드 및 결정론적 ROS 2 폐루프 시험까지 검증했다. PX4 v1.16.2 SIH는 250 Hz로 기동했고 Micro XRCE-DDS Agent를 거쳐 ROS 2 상태·NED odometry를 실제 수신했다. 운영자 승인 전 출력 차단, heartbeat 선행 송출, 비무장 Offboard 진입, 진입 후 hold trajectory 발행도 실제 DDS 경로에서 통과했다. 실제 SIH 상태를 사용한 전체 ROS 2 폐루프에서도 안전 상태 체인과 PX4 uORB의 위험 반대방향 abort setpoint 수신을 확인했다. 원격 OpenMMLab adapter는 학습된 360° 합성 어안 RTMDet, SOHAS 하드 네거티브 제안 검증기, TSM 및 고정 RTMPose 체크포인트를 사용한 실제 GPU 10프레임 스모크에서 detector→verifier→pose→ByteTrack→시간 행동 경로를 통과했고, 첫 프레임 이후 지연은 p50 24.8 ms·p99 47.3 ms였다. 다만 단일 합성 어안 시험 영상을 반복한 2D 실행 확인이므로 실제 하부 카메라, metric depth, 3D 정렬 또는 종단간 네트워크 지연 검증으로 확대 해석하지 않는다. 단일 어안 시간적 깊이의 합성 기하와 ROS 빌드는 검증했지만 실제 카메라/VIO 입력의 정확도·recall·p99 지연, PX4 armed 임무동역학 SIL/HIL은 별도 실증 전 단계다. 따라서 현재 결과는 연구용 통합 기반이며 실제 비행 준비 완료 상태가 아니다.
