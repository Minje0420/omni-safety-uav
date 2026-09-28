# Local data root

모든 데이터셋은 이 디렉터리 아래에 둔다.

- `raw/`: 내려받거나 촬영한 변경 불가 원본
- `processed/`: 전처리·분할된 데이터
- `synthetic/`: 어안 변환과 시뮬레이션 데이터
- `annotations/`: 버전 관리 가능한 주석과 메타데이터

외부 데이터셋의 라이선스와 체크섬은 데이터셋별 `manifest.json`에 기록한다. 원본 파일을 프로젝트 밖 경로에서 참조하는 심볼릭 링크는 사용하지 않는다.

## Official dataset catalog

`datasets.lock.json`은 현재 사용하는 공식 배포처, 버전, 예상 크기와 공개된 체크섬을 고정한다.

```bash
PYTHONPATH=src python3 scripts/fetch_datasets.py
PYTHONPATH=src python3 scripts/fetch_datasets.py firearm_actions_v2 --download --verify --accept-license
PYTHONPATH=src python3 scripts/fetch_datasets.py youtube_gdd --download --verify --accept-license
PYTHONPATH=src python3 scripts/fetch_datasets.py firearm_actions_v2 youtube_gdd --extract --verify --accept-license
PYTHONPATH=src python3 scripts/prepare_datasets.py all
PYTHONPATH=src python3 scripts/prepare_model_inputs.py
```

다운로드는 `*.part`에서 재개되며 크기와 가능한 경우 게시자 SHA-256을 검증한 뒤에만 원래 파일명으로 바뀐다. `--extract`는 ZIP 경로 탈출과 심볼릭 링크를 거부한다. 데이터 수집은 모델 학습을 실행하지 않는다.

- `firearm_actions_v2`: 시간적 행동 사전학습·오프라인 평가용. **CC BY-NC 3.0**이므로 별도 허가 없는 상업적 사용을 금지한다.
- `youtube_gdd`: 사람·물체 검출 사전학습용이며 공중 어안 성능의 최종 근거로 사용하지 않는다. 저장소의 Apache-2.0과 별개로 원본 영상 권리 및 재배포 여부를 별도로 검토한다.

## Controlled fisheye collection

자체 데이터 세션은 `data/raw/own_fisheye/<session_id>/`에만 만든다. 생성기는 기존 세션을 덮어쓰지 않으며 참가자 동의 ID, 리그 보정 ID, 안전 책임자와 수동 개입 담당자를 먼저 기록한다.

```bash
PYTHONPATH=src python3 scripts/create_collection_session.py pilot-001 \
  --recorded-utc 2026-09-14T02:00:00Z \
  --calibration-id rig-v1 \
  --camera cam0 --camera cam1 --camera cam2 --camera cam3 \
  --participant p01:consent-001 \
  --safety-officer safety-lead \
  --manual-override-operator pilot
```

`session.json`의 `geofence_verified`와 `manual_override_verified`는 실제 점검 후에만 `true`로 바꾼다. 실제 무기는 허용하지 않으며 비기능성 모형만 사용한다. 각 clip에는 거리·방위·고도차·어안 반경·조명·가림 조건, 주체/scene 단위 split, 미디어와 주석 체크섬을 기록한다.

```bash
PYTHONPATH=src python3 scripts/validate_collection.py data/raw/own_fisheye/pilot-001/session.json --verify-hashes
```

세션 및 주석의 기계 판독 규격은 `schemas/fisheye-session.schema.json`과 `schemas/fisheye-annotation.schema.json`이다.

## Train-only fisheye synthesis

일반 투영 영상과 어안 학습의 절제실험을 위해 YouTube-GDD의 각 split을 결정론적 등거리 투영의 **파생 사본**으로 만들 수 있다. bbox 네 모서리만 옮기지 않고 각 변을 표본화해 비선형 변형을 보수적으로 감싸며, 원본·각도·출력 SHA-256을 프로젝트 안에 기록한다. 원본 검증·시험 영상은 수정하지 않고 일반/파생 평가를 각각 보고한다.

```bash
PYTHONPATH=src python3 scripts/synthesize_fisheye_detection.py
PYTHONPATH=src python3 scripts/validate_synthetic_detection.py --verify-hashes
```

이 CPU 전처리는 OpenCV가 설치된 환경에서 사용하며 출력은 `data/synthetic/youtube_gdd_fisheye/`에만 생성된다. 비교 학습 설정은 `models/configs/mmdetection/rtmdet_tiny_youtube_gdd_fisheye.py`, 파생 어안 평가 설정은 `rtmdet_tiny_youtube_gdd_fisheye_eval.py`다. 공개 데이터 파생 시험은 합성 도메인 강건성 비교용이며 최종 공중 어안 근거는 자체 held-out 시험셋이다.
