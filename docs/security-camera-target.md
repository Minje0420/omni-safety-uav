# 카메라 자신을 향한 조준 인식: 98% 검증 기준과 데이터

요청 목표는 RGB 보안카메라 화면에서 `aim_at_camera`를 구분하고 독립 시험에서
성공률 98% 이상을 검증하는 것이다. 기존 모델은 `aiming_like`까지 학습했으며,
조준 방향이나 카메라와 무기 축의 일치는 학습·검증하지 않았다.
현재 준비된 학습 코드는 고정 RGB 보안카메라용이다. 목표가 기체 하부 단일 어안
카메라라면 동일한 98% 판정 조건을 유지하되, 실제 하부 어안 촬영자료와 카메라
보정값·기체 운동 조건을 별도로 확보해야 한다. 고정 카메라 시험 성능을 드론의
자기 지향 성능으로 대신 보고하지 않는다.

## 확인한 정답의 한계

[Firearm Actions 원 논문](https://ruidera.uclm.es/server/api/core/bitstreams/ba394175-ea82-495e-ae6a-c47a4e342ac1/content)의
조준 세부 코드는 표적을 `Any`, `Floor`, `Forward`로 나눈다. `Forward`는 배우의 앞쪽을
뜻한다. 카메라별 상대 방위나 카메라를 실제 표적으로 삼았는지는 라벨에 없다.
현재 데이터의 `PAH6`, `PAW2` 등의 일부 영상을 직접 확인해도 총구가 카메라가 아닌
복도나 옆 벽 방향을 가리킨다. 따라서 기존 1,508장 시험 결과는 카메라 조준 성공률로
인용할 수 없다.

추가 공개자료도 목적 라벨을 확인한 뒤에만 사용한다. [총구가 카메라를 향하는지
주석한 연구](https://www.nature.com/articles/s41599-019-0330-x)는 해당 이미지를
공개하지 않고 윤리 협약을 체결한 연구자에게만 제공한다. [공개된 Dual-UAV
자료](https://zenodo.org/records/18746168)는 모형 소총과 우산 및 인물 회전
상황을 다루지만, 카메라를 표적으로 삼았는지의 정답은 제공하지 않는다. 두 자료의
존재만으로 목표 모델 학습이나 98% 성능을 주장하지 않는다.

방향 단서를 학습하기 위해 네 클래스 `ordinary`, `firearm_carrying`,
`aim_forward_proxy`, `aim_floor`의 별도 후보를 학습한다.
`aim_forward_proxy`는 카메라 조준 정답이 아니며 새로운 목표 성능의 분자·분모에
합산하지 않는다. 기존 조준 유사 모델의 운영자 검토 출력도 당분간 같은 의미다.

GPU 0에서 이 중간 모델을 24 epoch 학습했으며 선택된 epoch는 10이다.
시험 영상 89개에서 4분류 정확도는 80.90%, macro-F1은 0.6403이었다.
검증 영상에서 정한 앞쪽 조준 검토 기준을 시험에 적용하면 앞쪽 조준은 8/10개
잡았지만, 바닥 조준도 5/8개 잘못 경보했다. 일상 행동도 4/38개 잘못 경보했다.
따라서 [중간 실험 결과](../models/security_rgb/direction_proxy_v1/metrics.json)는
카메라 지향 인식기로 배치하지 않는다.

## 실제 목표 정답

안전한 모형 물체만 사용한 보안카메라 RGB 촬영에서 각 사건 구간을 아래 중 하나로
독립 확인한다.

| 클래스 | 확인할 관측 |
|---|---|
| `ordinary` | 무기가 없는 일상 행동. 휴대폰 촬영·팔 뻗기 등 혼동 장면 포함 |
| `firearm_carrying` | 모형 총기 또는 유사 물체를 들었으나 겨누지 않음 |
| `aim_elsewhere` | 모형 물체를 조준하지만 카메라 위치의 표식을 향하지 않음 |
| `aim_at_camera` | 모형 물체의 지향선이 촬영 카메라 위치의 표식을 향함 |

원본 영상에서 같은 행동이 변하는 경우 전환 전후를 서로 다른 사건 구간으로 자른다.
모호한 프레임은 네 클래스 중 하나로 강제하지 않고 수집 때 제외 사유를 기록한다.
영상별로 출연자, 촬영 세션, 카메라 설치 상태와 물체 종류를 남긴다. 사람·세션·원본
영상이 학습, 검증, 시험에 섞이지 않아야 한다. 여러 조명, 거리, 높이, 옷, 휴대폰
촬영 및 카메라 바깥 방향의 조준을 포함한다.

## 검토된 원본 영상에서 manifest 만들기

원본 영상은 `data/raw/camera_target/` 아래에 두고, 행동이 바뀌지 않는 사건 구간을
사람이 직접 검토해 `data/annotations/camera_target/clips.json`에 기록한다. 예를 들어
한 영상에서 휴대하다가 카메라를 향해 겨누면 두 사건으로 나누되 같은 원본 영상의
사건은 같은 분리에 둔다. `reviewer_id`와 `observed_target`은 자동 예측이나
기존 `Forward` 코드가 아니라 촬영 기록과 독립 육안 검토에 근거해야 한다.

```json
{
  "schema_version": 1,
  "task": "camera_target_clip_annotations",
  "clips": [
    {
      "video_path": "data/raw/camera_target/session_A/clip_001.mp4",
      "clip_id": "clip_001_event_1",
      "subject_id": "actor_001",
      "session_id": "session_A",
      "camera_setup_id": "setup_A",
      "camera_id": "camera_001",
      "reviewer_id": "reviewer_001",
      "split": "train",
      "label": "aim_at_camera",
      "observed_target": "camera_marker",
      "start_s": 1.0,
      "end_s": 3.0
    }
  ]
}
```

위 예시는 형식일 뿐 실제 촬영자료가 아니다. 모든 분리에 네 클래스가 채워지고
원본 영상·사람·세션이 분리되면 아래 명령으로 사건마다 2 fps 프레임을 추출한다.
영상과 프레임 해시를 기록하고 원본 영상 또는 동일 프레임이 다른 분리에 섞인 경우
거부한다. 출력은 기존 파일을 덮어쓰지 않는다.

```bash
.conda/gpu/bin/python scripts/build_camera_target_manifest.py \
    --annotations data/annotations/camera_target/clips.json \
    --output-root data/processed/camera_target_v1 \
    --manifest data/annotations/camera_target/manifest.json \
    --fps 2
```

새 manifest 행은 다음 필드를 갖는다. `path`는 프로젝트 `data/` 아래 RGB 이미지,
`sha256`은 해당 파일의 실제 SHA-256이다. `observed_target`은 이미지 파일명이나
기존 모델의 예측에서 가져오지 않고 촬영 기록과 독립 검토로 확정한다.

```json
{
  "schema_version": 1,
  "task": "camera_target_rgb_classification",
  "items": [
    {
      "path": "data/raw/camera_target/session_A/clip_001/frame_0001.jpg",
      "sha256": "<실제 이미지 SHA-256>",
      "split": "train",
      "label": "aim_at_camera",
      "observed_target": "camera_marker",
      "clip_id": "clip_001",
      "subject_id": "actor_001",
      "session_id": "session_A",
      "camera_id": "camera_001",
      "camera_setup_id": "setup_A",
      "reviewer_id": "reviewer_001"
    }
  ]
}
```

`observed_target` 대응은 코드의 `TARGETS`에 정의했다. 예시는 형식 설명이며 실제
데이터나 성능 결과가 아니다. 모든 분리에서 네 클래스가 채워지면 다음 명령으로
RGB 파일, 해시, 라벨 대응과 분리 누출을 확인한다.

```bash
.conda/gpu/bin/python scripts/validate_camera_aim_manifest.py \
    --manifest data/annotations/camera_target/manifest.json
```

## 성공 기준

`98%`는 같은 영상의 반복 프레임 비율로 판단하지 않는다. 독립 시험의 사건 구간에서
카메라 조준 분류 재현율·검토 경보 재현율과 전체 네 클래스 정확도가 각각 98%
이상이어야 한다. 각 클래스의 시험 사건이 최소 100개 있어야 하고,
`ordinary`, `firearm_carrying`, `aim_elsewhere` 각각에 대한 잘못된 카메라 조준
경보 비율은 5% 이하여야 한다. 전체 네 클래스 혼동행렬과 사람·카메라 설치
상태별 결과, 보류 비율도 별도로 보고한다. 임계값은 검증 집합에서 정하고 시험
집합에 맞춰 조정하지 않는다. 현장 운용을 말하려면 설치할 카메라의 새로운 촬영
자료로 다시 검증해야 한다. 사건 수와 Wilson 95% 신뢰구간을 함께 기록해 소수의
반복 영상으로 98%를 과장하지 않는다. 이는 관측된 시험 성능 기준이며 실제 현장
일반화의 보장은 아니다.

정답이 담긴 manifest와 RGB 파일이 준비되면 모델이 해시·분리 검증을 먼저 수행하고,
GPU 0에서 기존 RGB 체크포인트를 초기값으로 미세조정한다. 각 epoch의 남은 예상
시간은 `progress.json`에 기록한다. 아직 카메라 지향 정답 데이터가 없어 이 명령으로
실제 목표 학습을 완료했다고 주장할 수 없다.

```bash
CUDA_VISIBLE_DEVICES=0 .conda/gpu/bin/python scripts/train_security_camera_target.py \
    --manifest data/annotations/camera_target/manifest.json \
    --output-dir models/security_rgb/camera_target_v1 \
    --epochs 30 \
    --batch-size 32 \
    --image-size 448 \
    --num-workers 8 \
    --required-success-rate 0.98 \
    --minimum-test-events-per-class 100 \
    --device cuda:0
```

실제 카메라 지향 체크포인트가 학습된 **후에만**, 같은 사건의 RGB 프레임을 두 장 이상
묶어 검토한다. 현재는 체크포인트가 없으므로 아래 명령은 의도적으로 실행되지 않는다.
한 장의 이미지에 영상 단위 임계값을 그대로 적용하지 않는다.

```bash
CUDA_VISIBLE_DEVICES=0 .conda/gpu/bin/python scripts/predict_security_camera_target.py \
    --checkpoint models/security_rgb/camera_target_v1/model.pt \
    --frames data/processed/camera_target_v1/clip_001_event_1/000000.jpg \
             data/processed/camera_target_v1/clip_001_event_1/000001.jpg \
    --device cuda:0
```
