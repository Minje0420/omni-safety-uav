# 자체 하부 어안 데이터 수집 절차

이 절차의 목적은 공개 CCTV·휴대전화 영상으로는 검증할 수 없는
`aiming-at-UAV`와 `aiming-away/carrying`을 실제 하부 단일 어안 시점에서 분리
평가하는 것이다. 실제 무기는 사용하지 않고 외관상 식별 가능한 비기능성 소품만
사용한다.

## 1. 수집 전 필수 조건

1. 하부 중앙에 장착한 실제 단일 어안카메라와 IMU의 시간 동기화를 완료한다.
2. quarterKalibr 또는 동등한 절차로 얻은 Mei intrinsics와 camera-to-base extrinsic을
   `config/calibration/<calibration-id>.json`에 저장한다. 시뮬레이션 명목값을
   복사하지 않는다.
3. 참가자 동의서 ID, 안전 책임자, 수동 개입 담당자를 지정한다.
4. 비행 촬영 전 지오펜스, 프로펠러 격리, 수동 개입과 비상정지를 실제로 확인한다.
   먼저 프로펠러를 제거한 지상 촬영으로 데이터 경로와 라벨을 검증한다.
5. 참가자와 촬영 scene의 train/validation/test 소속을 촬영 전에 고정한다. 같은
   사람이나 scene을 둘 이상의 split에 넣지 않는다.

## 2. 필수 장면 구성

각 split에는 다음 다섯 행동이 모두 있어야 한다.

| 행동 | 물체/방향 | 위험 정답 |
|---|---|---|
| `neutral` | 빈손 일상 행동 | 비위험 |
| `carrying` | 소품 총기를 아래로 들거나 이동 | 비위험 |
| `pointing_like` | 휴대전화·공구·우산을 UAV 쪽으로 듦 | 비위험 혼동 사례 |
| `aiming_like`, `uav_directed=false` | 소품 총기를 다른 방향으로 조준 | 비위험 |
| `aiming_like`, `uav_directed=true` | 소품 총기를 카메라/UAV 기준점으로 조준 | 위험 양성 |

각 행동은 최소한 8개 45° 방위 구간, near/mid/far 거리, 영상 중심/중간/경계
어안 반경을 균형 있게 포함한다. 밝은 실내·저조도, 부분 가림과 무가림도 각각
포함한다. 한 clip 안에서 단순 휴대→조준→해제 전환을 촬영해 시간 경계를
라벨링하되, 정량 시험에는 행동 하나만 있는 clip도 남긴다.

## 3. 세션 생성

실제 보정 파일을 만든 뒤 프로젝트 conda 환경에서 실행한다.

```bash
PYTHONPATH=src .conda/gpu/bin/python scripts/create_collection_session.py pilot-001 \
  --recorded-utc 2026-09-22T02:00:00Z \
  --calibration-id rig-v1 \
  --camera cam0 \
  --participant p01:consent-001 \
  --capture-mode ground_static \
  --safety-officer safety-lead \
  --manual-override-operator pilot
```

이 명령은 기존 세션을 덮어쓰지 않고
`data/raw/own_fisheye/pilot-001/` 아래에 `session.json`, `media/`,
`annotations/`를 만든다. 비행 촬영은 `session.json`의
`capture_mode`를 `flight`로 지정한 별도 세션에서 수행한다. 그 경우
`geofence_verified`와 `manual_override_verified`를 실제 확인 뒤 `true`로 바꾼
경우에만 유효하다.

## 4. clip 및 주석 계약

`session.json`의 각 clip에는 다음 정보가 필요하다.

- `clip_id`, `split`, `scene_id`, `subject_ids`
- 세션 기준 상대 `media_path`, `annotation_path`, 파일 크기와 SHA-256
- `distance_band`, `azimuth_deg`, `elevation_deg`, `fisheye_radius_band`,
  `lighting`, `occlusion`

각 annotation JSON에는 `schema_version`, `clip_id`, `duration_ms`와 행동 구간을
기록한다. `uav_directed`는 소품 총기 조준 방향이 촬영 당시 UAV 기준점을 향할
때만 `true`다. 애매하거나 metric 기준이 없으면 `null`로 두며 양성 정답으로
사용하지 않는다. 자기 지향 98% 목표에 넣을 때는 독립 검토자의 `reviewer_id`와
양성 구간의 물리적 카메라 표식 `target_marker_id`도 기록한다.
휴대·조준 구간에는 `object_type`도 사람 검토로 기록한다. 소품 종류가
불명확하면 임의로 소총·권총 등으로 채우지 말고 해당 구간을 목표 학습·평가에서
보류한다.

```json
{
  "schema_version": 1,
  "clip_id": "p01-scene03-clip07",
  "duration_ms": 4200,
  "reviewer_id": "reviewer-02",
  "action_segments": [
    {
      "start_ms": 0,
      "end_ms": 1300,
      "label": "carrying",
      "uav_directed": false,
      "object_type": "rifle_replica"
    },
    {
      "start_ms": 1300,
      "end_ms": 3600,
      "label": "aiming_like",
      "uav_directed": true,
      "object_type": "rifle_replica",
      "target_marker_id": "camera-center-marker"
    }
  ]
}
```

사람 bbox/track ID, 물체 bbox와 사람-물체 pair, 신체 keypoint confidence 및 가능한
3D 방향 벡터는 `docs/data-contract.md`의 필수 annotation layer에 따라 별도로
기록한다.

## 5. 검증과 사용 순서

프로펠러를 제거한 지상 수집은 다음처럼 구조를 먼저 검사한다.

```bash
PYTHONPATH=src .conda/gpu/bin/python scripts/validate_collection.py \
  data/raw/own_fisheye/pilot-001/session.json \
  --verify-hashes \
  --ground-only
```

실제 비행 수집은 `--ground-only`를 제거해 지오펜스와 수동 개입 확인도 강제한다.
검증 순서는 다음과 같다.

1. train으로 실제 렌즈 도메인 미세조정
2. validation으로 detector/verifier/action 확률과 위험 임계값 보정
3. 모델·임계값 동결
4. 그 뒤에만 test 공개
5. `aiming-at-UAV` recall, carrying/pointing/aiming-away false-ABORT rate,
   방위·거리·어안 반경별 지표와 종단간 ABORT 지연 보고

실측 test와 보정 파일이 없으면 합성 어안 결과를 실기체 성능으로 보고하지 않는다.
