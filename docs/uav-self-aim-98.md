# 하부 단일 어안 UAV의 자기 지향 조준 인식: 98% 목표

목표는 **기체 하부에 장착한 단일 어안카메라를 향한 조준**을 휴대·타방향 조준·
휴대전화/도구 지시와 구분하는 것이다. 기존 고정 RGB 분류기의 84.95%와 방향
대리 모델의 80.90%는 이 목표의 성능이 아니다. 현재 실제 하부 어안 촬영
세션과 실측 보정값은 없어 목표 모델 학습 및 98% 검증은 아직 시작하지 못했다.

## 공개자료 확인 범위

아래 자료는 보조 사전학습 또는 혼동 음성 연구에는 검토할 수 있으나, 이 목표의
양성 정답이나 98% 독립 시험으로 바로 전용할 수 없다.

| 자료 | 확인된 제공 내용 | 이 목표에 부족한 정답 |
|---|---|---|
| [Dual-UAV Dataset](https://zenodo.org/records/18746168) | 정지한 두 UAV의 모형 소총·우산, 한 사람의 회전·거리·고도 | 카메라를 향한 조준 구간 라벨과 움직이는 하부 어안 시점 |
| [Faheem et al. (2025) UAV RGB/IR](https://www.sciencedirect.com/org/science/article/pii/S1941621025000052) | 드론 촬영 권총·총·칼 검출 자료가 논문에 기술됨. 원본은 보안상 승인된 법집행 기관에 요청 시 제공 가능하다고 명시 | 공개 다운로드 불가; 하부 단일 어안·기체 카메라 지향 조준 정답도 없음 |
| [UAV-Human](https://github.com/SUTDCV/UAV-Human) | UAV 어안 행동 영상과 `A131: threat someone with a gun` 행동 클래스 | 기체 카메라 지향 정답 및 소품 종류별 독립 성능; [공식 이용 조건](https://sutdcv.github.io/uav-human-web/)은 비상업 연구용·재배포 금지·허가 없는 파생 데이터셋 제작 금지 |
| [HRI drone pointing](https://sites.google.com/a/unizar.es/hri-drones) | 사람의 드론 길안내용 손가락 지시 방향 | 소품 총기 조준·카메라 자기 지향 정답 |
| [AGHRI](https://github.com/LCAS/AGHRI-dataset-tools) | 이동 지상로봇의 어안 사람 영상·위치 주석 | 공중 하부 어안과 조준 행동 정답 |
| [HABBOF](https://vip.bu.edu/projects/vsns/cossy/datasets/habbof/) | 천장 어안영상의 사람 경계상자 | 소품 및 조준 방향 주석 |

이는 확인한 공개 후보의 범위에 대한 판단이지, 전 세계에 해당 자료가 전혀
없다는 단정은 아니다. 확보한 정답과 실제 시점이 달라지면 다시 검토한다.
2026-09-28 재확인: 공개 검색에서 위 직접 목표에 맞는 독립 라벨 자료는
확인되지 않았다. UAV-Human의 제3자 미러에 표시된 일반 라이선스 태그를
공식 이용 조건보다 우선하지 않으며, 해당 미러를 목표 학습 자료로 자동 수집하지
않는다. 외부 보조자료만으로 실제 비행 중 하부 어안 자기 지향 성능을 증명할 수 없다.
같은 날 권총이 포함된 UAV RGB/IR 공개 논문도 확인했으나, 논문의 데이터 제공
조건이 승인 기관 요청 방식이어서 저장소에 다운로드하거나 학습에 투입하지 않았다.

2026-09-28: Dual-UAV 공개 `samples.rar`(2,530장: 모형 소총 1,310장·우산
1,220장)를
`data/raw/dual_uav/`에 내려받아 공개 MD5 및 로컬 SHA-256을 확인했다.
출처·라이선스·해시는 `data/datasets.lock.json`에 고정했다. 프레임은 일반 RGB
UAV 시점의 모형 소총 대 우산 자료이며 어안도, 카메라 지향 조준 정답도 아니다.
따라서 보조 도메인 점검에만 쓰고 목표의 양성 정답이나 98% 시험 사건으로
합산하지 않는다. 권총 및 발사기·발사체 유사 물체의 목표별 정답도 아직 없다.
현재 공통 데이터 도구의 `--verify`는 이 RAR 파일에 사용 가능하지만 `--extract`는
ZIP 전용이므로, RAR은 경로·파일 종류를 확인한 뒤 `bsdtar`로 별도 추출했다.

2026-09-28 보조 도메인 점검: 고정 RGB 3분류 모델을 **재학습·임계값 재설정 없이**
Dual-UAV 2,530장에 적용했다. `real`은 소총 모형 소지, `falso`는 우산 소지의
물체 존재 라벨이며 조준 방향 라벨이 아니다. 사전에 고정한 규칙
`평균(P(휴대)+P(조준유사)) ≥ 0.5`로 묶으면, 동기화된 두 드론 영상을 같은
각도·원본 폴더명으로 합친 131개 촬영 그룹에서 소총 모형 감지는 **4/70
(5.7%)**, 우산 오경보는 **2/61 (3.3%)**였다. 시점별 253개 clip에서는 소총
모형 감지 **21/131 (16.0%)**, 우산 오경보 **12/122 (9.8%)**였다. 사람
검출기는 2,094/2,530 프레임에서 사람을 찾았다. 이 자료는 한 명의 참여자와
반복 장면으로 구성되어 촬영 그룹도 독립 인물 시험은 아니다. 기존 RGB 모델을
하부 어안 목표 모델로 그대로 사용하면 안 된다는 도메인 차이의 증거로만 쓴다.
원본 추론·수정된 그룹 집계는
[`dual_uav_proxy_v1.json`](../logs/evaluation/dual_uav_proxy_v1.json),
[`dual_uav_proxy_v2.json`](../logs/evaluation/dual_uav_proxy_v2.json)에 남겼다.
v1의 원본 폴더명만 묶은 72그룹 집계는 서로 다른 각도 설정을 합칠 수 있어
판정에 쓰지 않는다. 재현 명령은 다음과 같다.

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src .conda/gpu/bin/python \
  scripts/evaluate_dual_uav_proxy.py --device cuda:0
```

기존 [`자체 하부 어안 수집 계약`](controlled-fisheye-collection.md)의 비기능성
소품·참가자 동의·비행 안전 절차를 따른다. `config/calibration/<id>.json`에
실측 Mei 보정값을 두고, 촬영 전에 사람·장면의 train/validation/test 소속을
고정한다. 한 사건 구간은 한 사람의 한 행동으로 라벨링한다. 한 영상에서 행동이나
표적 방향이 바뀌면 구간을 나눈다. 사람이 검토한 `reviewer_id`와 카메라 위치의
`target_marker_id`가 없는 양성 구간은 학습 정답으로 받지 않는다.
휴대·타방향 조준·카메라 조준 구간에는 독립 검토한 `object_type`도 기록한다.
예를 들어 `rifle_replica`, `pistol_replica`처럼 소품 종류를 식별하는 안정적인
영문 ID를 사용한다. 세 번째 발사체 관련 종류의 의미는 사용자 확인 전까지
확정하거나 기존 소총 정답으로 대체하지 않는다.

| 수집 행동 | 학습 라벨 |
|---|---|
| `neutral`, 휴대전화/도구의 `pointing_like` | `ordinary` (혼동 음성 포함) |
| 소품 총기의 `carrying` | `firearm_carrying` |
| `aiming_like`, `uav_directed=false` | `aim_elsewhere` |
| `aiming_like`, `uav_directed=true`, 카메라 표식 확인 | `aim_at_camera` |
| `unknown` 또는 방향 불명 | 제외 |

세션의 `capture_mode`는 `ground_static` 또는 `flight`로 명시한다. 지상 촬영은
데이터 경로와 예비 학습에 활용할 수 있지만, 움직이는 기체의 98% 독립 시험
근거가 아니다. 실제 비행 시험은 지오펜스·수동 개입 확인이 기록돼야 한다.

다음은 **실제 세션이 존재할 때만** 수행하는 명령이다. 경로는 프로젝트 내부에
고정하고 기존 산출물은 덮어쓰지 않는다.

```bash
PYTHONPATH=src .conda/gpu/bin/python scripts/export_uav_self_aim_annotations.py \
    --session data/raw/own_fisheye/train-001/session.json \
    --session data/raw/own_fisheye/validation-001/session.json \
    --session data/raw/own_fisheye/test-flight-001/session.json \
    --output data/annotations/uav_self_aim/clips.json

.conda/gpu/bin/python scripts/build_camera_target_manifest.py \
    --annotations data/annotations/uav_self_aim/clips.json \
    --output-root data/processed/uav_self_aim_v1 \
    --manifest data/annotations/uav_self_aim/manifest.json \
    --fps 2

CUDA_VISIBLE_DEVICES=0 .conda/gpu/bin/python scripts/train_security_camera_target.py \
    --manifest data/annotations/uav_self_aim/manifest.json \
    --output-dir models/security_rgb/uav_self_aim_fisheye_v1 \
    --epochs 30 --micro-batch-size 32 --image-size 448 --num-workers 8 \
    --required-object-type rifle_replica --required-object-type pistol_replica \
    --required-success-rate 0.98 --minimum-test-events-per-class 100 \
    --device cuda:0
```

학습기는 사람·세션·원본 영상·이미지 해시의 분리, 실제 보정·수집 파일의 SHA-256,
네 클래스 존재와 동일한 영상 시점 여부를 확인한다. 검증 세트로만 임계값을 정하고,
시험 사건에서 4분류 정확도·카메라 조준 분류 재현율·검토 경보 재현율을 각각
98% 이상, 세 음성 클래스의 카메라 조준 오경보율을 각각 5% 이하로 검사한다.
각 클래스 시험 사건은 최소 100개이고, 하부 어안 목표에서는 시험 전체가 실제
`flight` 촬영이어야 통과한다. 사람·카메라 설정별 결과, 실패 사건과 Wilson
95% 신뢰구간을 함께 보고한다. 이는 수집 조건의 관측 성능이지 다른 건물이나
기체 전체에 대한 무오류 보증이 아니다.
하부 어안 시험은 추가로 `--required-object-type`으로 선언한 각 종류와 실제로
관측된 모든 소품 종류별로 휴대·타방향 조준·카메라 조준 독립 사건을 각각
최소 100개 요구한다. 종류별 카메라 조준 분류 재현율과 검토 경보 재현율은
각각 98% 이상, 휴대·타방향 조준의 검토 경보 오탐률은 각각 5% 이하로 검사한다.
종류를 하나도 선언하지 않으면 목표
gate는 통과할 수 없다. 위 명령은 소총·권총의 예시이며 발사체 관련 범주가
확정되면 그 종류도 반드시 추가해야 전체 사용자 목표를 평가할 수 있다.
`--micro-batch-size`는 실제 GPU forward/backward에 올리는 수이며, 이 학습기는
현재 gradient accumulation이 없어 유효 배치 크기도 같은 값이다. 실제 촬영
자료가 들어오면 VRAM 여유로 가능한 큰 후보를 계산한 뒤 짧은 warm-up으로 검증한다.
