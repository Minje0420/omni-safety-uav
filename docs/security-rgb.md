# 보안 카메라 RGB 이미지 분류

현재 작업은 한 장의 RGB 영상에서 관측되는 행동을 분류하고 사람이 검토할
확률 출력을 만드는 독립 실험이다. 실행 코드는 `src/security_rgb/`에 있으며
비행·위치추정·경로계획 모듈을 가져오지 않는다.

학습을 마친 기본 체크포인트는 `models/security_rgb/resnet18_regions_v1/model.pt`다.
GPU 0에서 30 epoch를 학습했고 검증 점수로 epoch 13을 선택했다. 모델 학습·RGB
추론 구현을 제공하는 연구 결과이며, 실제 설치 장소의 오경보 성능을 검증한 제품은 아니다.

원본 RGB 시험 1,508장을 실제 추론 경로로 검사한 최종 정확도는 **84.95%**,
macro-F1은 **0.8441**이다. 고정 조준 검토 임계값에서는 조준 367/456장(80.48%)을
검출했고 일상 35/667장(5.25%)에 조준 경보를 냈다. 낮은 신뢰도로 보류한 입력은
217장(14.39%)이며 이들을 제외한 정확도만 전체 성능인 것처럼 보고하지 않는다.
일상 이미지의 전체 운영자 검토 요청은 388/667장으로 조준 오경보보다 훨씬 많다.
검출 실패·다인 장면·낮은 신뢰도도 검토 사유에 포함되기 때문이다.

## 바로 실행

현재 프로젝트의 conda 환경을 활성화하고 GPU 0으로 실행한다. 아래 `--image`는
저장소에 실제 존재하는 조준 유사 시험 이미지다. 기본 체크포인트와 사람 영역
전처리는 자동으로 선택된다.

```bash
conda activate /mnt/4TB_1/kimminje/Drone/.conda/gpu

CUDA_VISIBLE_DEVICES=0 python scripts/predict_security_rgb.py \
    --image data/processed/security_rgb_v1/images/PAH1_C2_P3_V2_HB_2/000099.jpg \
    --device cuda:0 \
    --output logs/security_rgb/example_aiming.json
```

프로젝트 루트에서 실행한다. 환경 활성화 없이 실행하려면 `python` 대신
`.conda/gpu/bin/python`을 사용한다. CPU는 `--device cpu`로 선택할 수 있다.
직접 촬영한 사진을 검사할 때에만 `--image`에 그 사진의 경로를 지정한다.
표준 출력과 `--output`에는 JSON을 기록하고 검출기 로딩 안내는 표준 오류로 보낸다.

## 출력 분류

| 클래스 | 학습 정답의 의미 |
|---|---|
| `ordinary` | 총기 없는 일상 행동, 걷기·달리기·휴대폰 확인/촬영·음료·물건 휴대 |
| `firearm_carrying` | 공개 행동 데이터의 총기 휴대 행동 |
| `aiming_like` | 공개 행동 데이터의 조준 유사 행동 |

외형으로 민간인/군인 신분이나 범행 의도를 분류하지 않는다. `ordinary`는
총기 없는 학습 분류를 뜻하며 모든 위험이 없다는 보장은 아니다. 낮은 신뢰도는
`uncertain`으로 표시한다. 기본 모델은 자동 검출한 주요 인물 한 명의 영역을 분류한다.
장면 속 모든 사람을 검사하는 모델은 아니다.

JSON에는 세 분류 확률, `label`, `top_class`, 실제 선택 영역, `review_reasons`가 있다.
신뢰도 0.65 미만은 `uncertain`이다. 총기 휴대·조준 후보, 낮은 신뢰도, 검출 실패 및
다인 검출은 운영자 검토 사유로 표시한다. `human_review_required`는 전체 검토 여부이고,
`aiming_review_requested`는 별도의 검증 임계값을 통과한 조준 후보 여부다.
둘을 같은 오경보 지표로 해석하지 않는다. `scene_cleared`는 항상 false로, 한 영역의
음성 결과로 장면 전체가 안전하다고 선언하지 않는다.

## 데이터와 분리

- [Firearm Actions v2](https://data.mendeley.com/datasets/bbzpxhd22j/2)의 원본 행동
  코드를 사용한다. 기존의 `carrying`은 일상 물건까지 포함하므로 재사용하지 않는다.
- **원 논문 p.4에서 `V1~V4`는 사람이고 `P1~P5`는 카메라 위치다.** 기존 프로젝트의
  `P` 기반 분리를 인물 분리라고 부른 설명은 잘못되어 이 실험에는 사용하지 않는다.
- V1을 학습, V3을 검증, V2/V4를 시험에 배정한다. 같은 사람이나 영상의 프레임이
  학습·검증·시험 사이에 섞이지 않는다. V3에는 권총 양성이 없어 검증 분포의 한계가
  있으며 시험 V2에는 권총이 포함된다.
- 클립 중앙 구간에서 RGB 12장을 추출한다. 총기 영상은 실제 물체 상자가 주석된
  프레임만 사용한다. 시퀀스 행동을 프레임에 옮긴 약한 라벨이므로 프레임별 의도
  정답으로 해석하지 않는다. 주석 없는 총기 영상은 제외 사유를 기록한다.
- SOHAS의 휴대폰·지갑·지폐·카드 이미지를 일상 음성 표본에 추가한다. 칼이나 총이
  함께 주석된 이미지는 제외한다. SOHAS는 원본 그룹을 분리하지만 사람 ID가 없으므로
  사람 분리라고 주장하지 않는다.
- SHA-256으로 동일 이미지가 분리 간에 중복되는 것을 차단한다. 같은 클립에서 나온
  프레임들이 독립 표본인 것처럼 보이지 않도록 이미지 지표와 클립 평균 지표를 구분한다.
- `PAH9` 재장전은 세 가지 분류에 강제로 끼우지 않고 별도 challenge로 남긴다.

Firearm Actions는 CC BY-NC 3.0이며 상업 사용은 제공자의 사전 허가가 필요하다.
SOHAS는 고정 커밋의 `License.md`가 CC BY 4.0, README가 CC BY-SA 4.0으로 서로 달라
두 고지를 함께 기록한다. 데이터나 파생 이미지를 외부에 재배포하지 않는다.

## 모델과 평가

ImageNet으로 사전학습한 ResNet-18을 세 분류로 미세조정한다. 종횡비를 유지한
320×320 입력을 사용하고, 선택 영역 전체를 패딩한다. 사람 검출 자체가 부정확하면
팔이나 물체가 영역 밖으로 잘릴 수 있으므로 보존이 보장되지는 않는다.
각 분류의 학습 비중과 일상 분류 내 두 데이터 출처의 비중을 균등하게 맞춘다.
밝기·작은 회전·저해상도·흐림 증강을 사용한다.

체크포인트 선택은 검증 행동 데이터 macro-F1과 일상→조준 오분류를 함께 사용한다.
그 뒤 검증 데이터만으로 temperature와 조준 검토 임계값을 정한다. 임계값은 전체
일상 표본, 총기 휴대 표본, 행동 데이터의 일상 표본 **각각**에서 오경보 1% 이하인
후보 중 조준 재현율이 가장 높은 값이다. 이것은 검증 표본의 조건이지 새 카메라에서
오경보가 1% 이하라는 보장이 아니다. 각 학습 실행 안에서 시험 데이터로 epoch나
확률·임계값 보정 상수를 정하지 않는다. 기준선 시험 결과를 확인한 뒤 후속 전처리
후보를 개발했으므로 두 실험 간 비교까지 완전히 독립된 최종 시험이라고 주장하지 않는다.

입력은 일반 RGB다. 실제 어안 렌즈, 거리에 따른 식별 범위, 혼잡한 다인 장면의 성능은
이 실험으로 증명하지 않는다. 보정된 분류 확률도 폭력 발생 확률은 아니다.

## 첫 실험과 사람 영역 후보

전체 프레임 기준선은 30 epoch 학습 후 시험 이미지 정확도 85.28%, macro-F1
0.8529를 얻었다. 그러나 인물 V2의 정확도는 95.39%이고 V4는 41.33%였다.
일상 이미지 667장 중 121장을 최대 확률 기준으로 조준으로 오인했다. 검증에서
음성 오경보 1% 조건을 강제하면 조준 재현율이 0%가 되어 유효한 경보 운영점을
찾지 못했다. 이 모델의 첫 결과는 `models/security_rgb/resnet18_v1/evaluation.md`에
보존하며, 높은 전체 정확도만으로 운영 준비가 되었다고 판단하지 않는다.

이 실패를 확인한 뒤 동일한 사람 분리를 유지한 채 자동 사람 영역 전처리 후보를
추가했다. 고정 RTMDet의 `person` 출력으로 가장 큰 주요 인물을 선택하고, 팔과
물체가 잘리지 않도록 좌우 25%·위아래 10% 여유를 둔다. 학습 정답이나 총기
상자를 사람 영역 선택에 사용하지 않는다. 사람 검출이 없으면 원본 이미지를 쓴다.
여러 사람이 검출된 입력의 출력 범위는 선택된 한 사람이고, 사람이 검토하도록 표시한다.
이 검출기는 YouTube-GDD 기반 기존 가중치를 사용하며 원본 미디어 사용 조건도 적용된다.

사람 영역 후보는 `data/processed/security_rgb_regions_v1/manifest.json`,
`models/security_rgb/resnet18_regions_v1/`에 저장한다. 시험 집합을 이미 관측한
뒤 진행한 개발 실험이므로 후속 비교는 탐색적 결과이며 새로운 현장 시험을 대체하지 않는다.

이 후보는 검증 행동 macro-F1 0.7822로 전체 영상 기준선보다 좋아 기본 모델로
선택했다. 저장된 영역 이미지의 시험 정확도는 84.42%, macro-F1 0.8390이다.
일상→조준 최대 확률 오류는 55/667장으로, 전체 영상 기준선의 121/667장보다 줄었다.
검증으로 고정한 조준 경보 기준에서는 일상 36/667장(5.40%)을 잘못 경보하고
실제 조준 361/456장(79.17%)을 검출했다. **시험에서 오경보 1% 목표를 달성하지 못했다.**
인물 V2/V4의 정확도도 각각 83.75%/75.67%로 다르다.

실제 CLI는 JPEG로 저장한 영역을 재사용하지 않고 원본 RGB에서 다시 검출한다.
이 전처리 차이를 포함한 1,508장 전체 경로 평가를 `end_to_end_test.json`에 별도로
기록한다. 아래 최종 [평가 보고서](../models/security_rgb/resnet18_regions_v1/evaluation.md)는
이 원본 입력 평가가 존재하면 그 수치를 우선 표시한다. 임계값을 시험 결과에 맞춰
다시 조정하지 않는다.

검출기가 의자를 사람으로 잘못 선택한 실제 사례가 있어 한 영역 분류 결과를 장면
전체의 판정으로 취급할 수 없다. 새 카메라·다인 장면·가림·작은 물체의 일반화와
재장전 등 학습 분류 밖 행동의 불확실성 검출도 입증되지 않았다.

## 학습 재현

이미 학습된 모델을 사용하는 데 아래 준비·학습 명령을 다시 실행할 필요는 없다.
원본 자료가 있는 현재 작업 공간에서 사용하는 재현 명령이다.

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src \
  .conda/gpu/bin/python scripts/prepare_security_rgb_regions.py --device cuda:0

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src \
  .conda/gpu/bin/python scripts/train_security_rgb.py \
    --manifest data/processed/security_rgb_regions_v1/manifest.json \
    --output-dir models/security_rgb/resnet18_regions_v1 \
    --epochs 30 \
    --batch-size 64 \
    --image-size 320 \
    --num-workers 8 \
    --device cuda:0
```

사람 영역 모델을 추론할 때는 전처리가 체크포인트 명세에 따라 자동 실행된다.
이 경우에도 입력 파일은 잘라진 이미지가 아니라 원본 RGB 이미지다.
MMDetection을 사용하며 현재 conda 환경에 설치되어 있다. 추론 코드는 검출기
SHA-256을 확인한 뒤 구형 체크포인트 로딩
호환 설정을 그 로딩 구간에만 적용하고 원래 환경값을 복원한다.

## 전체 영상 기준선 재현

프로젝트 루트에서 conda 환경의 Python을 직접 사용한다.

```bash
PYTHONPATH=src .conda/gpu/bin/python scripts/prepare_security_rgb.py \
    --frames-per-video 12 \
    --workers 8

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src .conda/gpu/bin/python scripts/train_security_rgb.py \
    --epochs 30 \
    --batch-size 64 \
    --image-size 320 \
    --num-workers 8 \
    --device cuda:0

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src .conda/gpu/bin/python scripts/predict_security_rgb.py \
    --image /absolute/path/to/image.jpg \
    --checkpoint models/security_rgb/resnet18_v1/model.pt \
    --device cuda:0
```

학습 출력을 이미 가진 디렉터리는 실수로 덮어쓰지 않는다. 중단된 학습은 동일한
인자에 `--resume`을 추가한다. 데이터 manifest가 이미 있으면 데이터 준비는 생략한다.
새 학습 비교는 기존 결과를 덮어쓰지 않도록 `--output-dir models/security_rgb/새_실험명`으로
실행한다. 기준선은 검증 오경보 조건에서 조준 재현율이 0이므로 기본 추론에 사용하지 않는다.

`progress.json`에 에폭 시간, 남은 예상 시간과 예상 종료 UTC가 기록된다. 공유 GPU의
사용률은 시작 조건으로 삼지 않으며 VRAM 여유를 확인한다. 첫 에폭의 ETA를 확보한
뒤 예상 종료 시점에 확인하고, 계속 실행 중이면 새 ETA로 다음 확인을 정한다.

## 결과 경로

- 원본 RGB manifest: `data/processed/security_rgb_v1/manifest.json`
- 사람 영역 manifest: `data/processed/security_rgb_regions_v1/manifest.json`
- 기본 체크포인트: `models/security_rgb/resnet18_regions_v1/model.pt`와 SHA-256 sidecar
- 기본 모델 평가: 같은 디렉터리의 `metrics.json`, `evaluation.md`
- 원본 입력 전체 추론: 같은 디렉터리의 `end_to_end_test.json`
- 학습·검증·무결성 감사: 같은 디렉터리의 `audit.json`
- 저장 영역 예측: 같은 디렉터리의 `validation_predictions.*`, `test_predictions.*`
- 재장전 분석: 같은 디렉터리의 `challenge_predictions.json`
- 사용한 환경: `.conda/gpu`; 실제 패키지 버전은 `audit.json`의 `package_versions`

새 환경을 준비할 때는 기존 `scripts/setup_remote_gpu_env.sh`를 참고한다. 현재 환경은
Python 3.10, PyTorch 2.7.1+cu128, torchvision 0.22.1+cu128, MMDetection 3.3.0,
MMCV 2.1.0, MMEngine 0.10.7을 사용한다. Blackwell용 MMCV 연산자가 포함되므로
일반 pip 환경만 새로 만들면 동일하게 실행된다고 가정하지 않는다.

## 검증 재현

```bash
PYTHONPATH=src .conda/gpu/bin/python -m unittest discover -s tests -p test_security_rgb.py -v

CUDA_VISIBLE_DEVICES=0 .conda/gpu/bin/python scripts/audit_security_rgb.py \
    --device cuda:0

.conda/gpu/bin/python scripts/report_security_rgb.py
```

`scripts/evaluate_security_rgb.py`는 원본 시험 영상 전체 경로를 평가한다. 기존
`end_to_end_test.json`을 덮어쓰지 않는다. 단일 이미지의 `cold_start_total_ms`에는
가중치 로딩이 포함되고 `model_forward_ms`는 분류기만의 시간이다. 전체 영상 처리
속도는 원본 평가 파일의 `per_image_pipeline_timing_ms`를 확인한다.

이 문서에 성능 수치를 기록할 때는 완료된 평가 파일을 근거로 사용한다.
