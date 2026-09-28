# Local model root

- `pretrained/`: 공개 사전학습 가중치
- `trained/`: 이 프로젝트에서 학습한 체크포인트
- `exported/`: ONNX/TensorRT 등 배포용 변환 결과

각 모델에는 출처, 라이선스, 학습 데이터 버전, 입력 형식과 체크섬을 기록한 동명 `.json` 메타데이터를 둔다.

`configs/mmdetection/rtmdet_tiny_youtube_gdd.py`와 `configs/mmaction2/tsm_r50_firearm_actions.py`는 고정된 MMDetection RTMDet-tiny와 MMAction2 TSM 구현을 상속한다. 입력 인덱스는 다음 CPU 명령으로 만든다.

```bash
PYTHONPATH=src python3 scripts/prepare_model_inputs.py
```

이 단계는 학습이나 GPU 실행을 하지 않는다. 출력과 사전학습 가중치는 각각 `trained/`, `pretrained/` 안에만 둔다.

공식 초기 가중치는 `pretrained.lock.json`으로 출처·크기·SHA-256을 고정하고 다음 명령으로 받는다.

```bash
PYTHONPATH=src python3 scripts/fetch_pretrained.py cspnext_tiny_imagenet_600e tsm_r50_kinetics400 rtmpose_m_humanart --verify
```

학습 후 MMEngine이 만든 `best_*.pth`가 모델 디렉터리에 정확히 하나 있을 때 다음 CPU 도구로 안정적인 런타임 경로 `best.pth`를 만든다. 원본 체크포인트, 크기, SHA-256은 `best.pth.json`에 기록된다.

```bash
PYTHONPATH=src python3 scripts/promote_best_checkpoint.py detector
PYTHONPATH=src python3 scripts/promote_best_checkpoint.py action
PYTHONPATH=src python3 scripts/check_perception_ready.py \
  --skip-module-check --models-only
```

실제 학습은 이 문서의 준비 단계와 분리한다. 체크포인트가 없는 상태에서 런타임은 빈 결과를 안전으로 오인하지 않고 시작을 거부한다.

원격 컴퓨터에서 학습 전에 다음 비학습 점검을 실행해 Python/OpenMMLab/PyTorch/CUDA 상태를 `logs/environment/remote_environment.json`으로 남긴다.

```bash
PYTHONPATH=src:external/vendor/mmdetection:external/vendor/mmpose:external/vendor/mmaction2 \
  python3 scripts/inspect_remote_environment.py
```

## 원격 GPU 인계

로컬 CPU 환경에서는 아래 명령을 실행하지 않는다. 프로젝트 폴더 전체를 NVIDIA GPU 컴퓨터에 둔 뒤 Python 3.10 conda 환경을 프로젝트 내부 `.conda/gpu/`에 만들고, 핵심 detector/action 모델을 학습한다.

```bash
cd /path/to/Drone
CUDA_VISIBLE_DEVICES=0 GPU_COUNT=1 ./scripts/run_remote_gpu_pipeline.sh core
```

여러 GPU를 사용할 때는 `GPU_COUNT=4`처럼 지정하면 같은 설정으로 분산 학습한다. 중단된 work directory를 이어갈 때는 `RESUME=1`을 함께 지정한다. 합성 어안 절제실험까지 연속 실행하려면 학습과 평가 모두 `core` 대신 `all`을 사용한다. 평가는 원근 시험, 원근 학습 모델의 어안 전이, 행동 시험을 기본으로 기록하고 `all`에서는 어안 학습 모델의 어안 시험을 추가한다.

환경은 Python 3.10, PyTorch 2.7.1/CUDA 12.8과 MMCV 2.1.0으로 고정한다. Blackwell GPU를 지원하면서 기존 MMDetection 3.3 구성과 호환하기 위해 MMCV의 CUDA 연산은 프로젝트 conda 환경의 CUDA 12.8 컴파일러로 빌드한다. conda 환경과 캐시는 각각 `.conda/gpu/`, `external/cache/conda-gpu/`, `external/cache/pip-gpu/`, 학습 결과는 `models/trained/` 아래에만 기록한다.

## 현재 GPU 기준선

2026-09-22 기준 원근·360° 합성 어안 detector 각 100 epoch, action 50 epoch, 총기/유사물체 ResNet-18 제안 검증기 20 epoch 학습 및 checkpoint 승격을 완료했다. detector/action의 `best.pth.json`은 원본 best checkpoint·크기·SHA-256을, 제안 검증기의 sidecar는 구조·클래스 순서·크기·SHA-256을 고정한다. 8방위 어안 직접학습 모델은 현재 합성 어안 test에서 mAP 0.4412로 원근 모델 직접 전이의 0.1701보다 0.2711 높아 기본 runtime detector로 선택했다. 제안 검증기는 장면 분리 시험에서 recall 0.9590·specificity 0.9953을 기록했다. 같은 train/validation/test와 5개 클래스에서 학습한 단일 중앙 프레임 TSN은 test top-1 0.3861·macro-F1 0.1191에 그쳤고 비조준 61/63, 단순 휴대 46/47을 `aiming_like`로 오인했다. 8프레임 TSM은 top-1 0.8119·macro-F1 0.5191이며 같은 오탐을 각각 4/63, 1/47로 줄였으므로 runtime 모델을 변경하지 않았다. 8프레임에 동일한 등거리 어안 변환을 적용해 30 epoch 미세조정한 별도 후보는 합성 8방위 평균 top-1을 0.4493에서 0.4963으로 높였으나 비조준→조준 오탐이 15.08%에서 56.94%로 늘고 원근 top-1이 0.8317에서 0.7921로 낮아져 승격하지 않았다. runtime-equivalent validation 확률로 action/fused-danger 하한을 0.626206/0.468310으로 보정한 뒤 알려진 안전 행동 held-out ABORT 0/61을 유지하면서 조준 ABORT를 24/38에서 30/38로 높였다. 추가 960 fine-tune 후보는 소형 AP 0과 총기 recall/대형 총기 매칭 저하 때문에 승격하지 않았다. stride-4 P2 후보도 중간 총기 매칭은 32/60에서 34/60으로 늘었지만 작은 총기는 1/23으로 동일했고 총기 AP/AR·큰 총기 coverage·런타임이 모두 불리해 승격하지 않았다. full-frame+tile NMS의 0.05/0.10/0.25 threshold sweep도 small AP를 개선하지 못하고 전체 mAP를 0.2762–0.2780으로 낮춰 기각했다. held-out 지표는 [`../logs/evaluation/openmmlab/evaluation_summary.md`](../logs/evaluation/openmmlab/evaluation_summary.md), [`../logs/evaluation/openmmlab/action_temporal_ablation.md`](../logs/evaluation/openmmlab/action_temporal_ablation.md), [`../logs/evaluation/openmmlab/action_fisheye_augmentation_comparison.md`](../logs/evaluation/openmmlab/action_fisheye_augmentation_comparison.md), [`../logs/evaluation/openmmlab/action_risk_gate_calibration.md`](../logs/evaluation/openmmlab/action_risk_gate_calibration.md), [`../logs/evaluation/openmmlab/fisheye_960_finetune_comparison.md`](../logs/evaluation/openmmlab/fisheye_960_finetune_comparison.md), [`../logs/evaluation/openmmlab/fisheye_p2_comparison.md`](../logs/evaluation/openmmlab/fisheye_p2_comparison.md), [`../logs/evaluation/openmmlab/fisheye_tiled_threshold_sweep.md`](../logs/evaluation/openmmlab/fisheye_tiled_threshold_sweep.md), [`trained/firearm_verifier/metrics.json`](trained/firearm_verifier/metrics.json), 실제 adapter 실행 지연은 [`../logs/evaluation/openmmlab/runtime_smoke_360_verified.json`](../logs/evaluation/openmmlab/runtime_smoke_360_verified.json)에 기록되어 있다.

시간 절제 보고서는 다음 CPU 명령으로 두 prediction dump에서 다시 생성한다.

```bash
PYTHONPATH=src TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
  .conda/gpu/bin/python scripts/compare_action_temporal_ablation.py

PYTHONPATH=src:scripts TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
  .conda/gpu/bin/python scripts/compare_action_fisheye_augmentation.py

PYTHONPATH=src TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
  .conda/gpu/bin/python scripts/calibrate_action_risk_gate.py
```

PyTorch 2.6 이후 MMEngine 0.10 checkpoint 호환 로딩은 런타임이 세 checkpoint의 sidecar 크기와 SHA-256을 먼저 확인한 뒤 모델 초기화 구간에서만 허용하고 즉시 환경을 복구한다. 외부에서 받은 임의 checkpoint를 이 경로에 넣어 실행해서는 안 된다.
