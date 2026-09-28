# Local log root

재생, 시뮬레이션, HIL 및 통제 비행 로그를 이 디렉터리 아래에 저장한다. 각 실행은 UTC 시각과 실험 ID를 포함한 별도 디렉터리를 사용한다.

- `simulation/closed_loop_report.json`: CPU 결정론적 상태전환·고장주입 결과
- `simulation/maniskill_report.json`: ManiSkill/SAPIEN 물리 장면의 가변 인식·충돌방지·회복 결과
- `simulation/avoidance_monte_carlo_100.json`: 조정 캠페인 100회 상세 조건·판정·진단(98/100)
- `simulation/avoidance_monte_carlo_holdout_100.json`: 별도 시드 홀드아웃 100회 상세 결과(96/100)
- `evaluation/`: held-out 인식 결과와 조건별 보고서
- `evaluation/openmmlab/evaluation_summary.{json,md}`: checkpoint 해시, 표본 수, detector 클래스별 AP/AR, 행동 클래스별 F1·혼동행렬·ECE·Brier를 포함한 GPU 평가 요약
- `evaluation/openmmlab/runtime_smoke.json`: 실제 detector→pose→ByteTrack→행동 adapter의 GPU 초기화·프레임 지연과 통과 조건. 2D 실행 확인이며 metric depth·3D backend 평가는 포함하지 않는다.

인식 평가 입력은 `schemas/prediction-record.schema.json`을 따르는 JSONL이며 다음 명령으로 action macro-F1/혼동행렬/ECE/Brier, UAV 지향 ROC-AUC·각도오차, 종단간 지연·행동 시작 후 안정 판정 지연 percentile과 조건별 결과를 생성한다.

```bash
PYTHONPATH=src python3 scripts/evaluate_predictions.py data/processed/<run>/predictions.jsonl \
  --output logs/evaluation/<run>.json
```

OpenMMLab held-out 결과 요약과 실제 adapter 스모크는 GPU conda 환경에서 각각 다음과 같이 재현한다.

```bash
CUDA_VISIBLE_DEVICES=0 ./scripts/evaluate_remote_models.sh core
CUDA_VISIBLE_DEVICES=0 \
  PYTHONPATH=src:external/vendor/mmdetection:external/vendor/mmpose:external/vendor/mmaction2 \
  .conda/gpu/bin/python scripts/smoke_openmmlab_runtime.py --frames 10
```
