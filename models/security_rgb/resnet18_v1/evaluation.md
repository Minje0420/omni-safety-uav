# 보안 카메라 RGB 이미지 분류 결과

모델: `torchvision.resnet18`, 입력 320×320, 학습 30 epoch, 검증 선택 epoch 10.

분류는 관측된 영상 행동이며 민간인/군인 신분 또는 실제 위해 의도를 의미하지 않는다.

## 데이터

| 분리 | 이미지 | 일상 | 총기 휴대 | 조준 유사 | 행동 영상 수 |
|---|---:|---:|---:|---:|---:|
| train | 4733 | 2477 | 1092 | 1164 | 257 |
| validation | 511 | 343 | 84 | 84 | 25 |
| test | 1508 | 667 | 385 | 456 | 109 |

Firearm Actions의 사람(V)별 분리와 SOHAS의 원본 그룹 분리를 적용했다. 반복 프레임은 서로 독립된 사람/장면 표본이 아니다.

## 모델 선택과 평가

validation action-dataset macro-F1 minus 0.5 * validation ordinary-as-aiming rate; test never used for selection

시험 이미지 정확도: **85.28%**, macro-F1: **0.8529**.
행동 영상별 평균 확률 정확도: 87.16% (109개 영상), macro-F1: 0.8740.

| 분류 | Precision | Recall | F1 | 시험 이미지 |
|---|---:|---:|---:|---:|
| ordinary | 0.9655 | 0.7961 | 0.8726 | 667 |
| firearm_carrying | 0.8838 | 0.8494 | 0.8662 | 385 |
| aiming_like | 0.7279 | 0.9386 | 0.8199 | 456 |

최대 확률 분류에서 일상→조준 오류: 121/667; 일상→총기휴대 또는 조준 오류: 136/667.

## 보정된 조준 검토 경보

검증 데이터로 정한 temperature=2.351096, 검토 임계값=0.73749443.

이 값은 사람의 검토 대상을 고르는 기준이다. 고정 임계값의 시험 결과:

| 실제 분류 | 조준 검토 요청 | 전체 | 비율 |
|---|---:|---:|---:|
| ordinary | 2 | 667 | 0.30% |
| firearm_carrying | 0 | 385 | 0.00% |
| aiming_like | 98 | 456 | 21.49% |

검증 오경보 목표를 만족해도 시험/현장 성능은 다를 수 있다. 임계값을 올려 오경보를 줄이면 조준을 놓칠 수 있으므로 위 재현율을 함께 확인해야 한다.

## 데이터 출처별 시험

| 출처 | 이미지 | 정확도 | 일상→조준 분류 오류 |
|---|---:|---:|---:|
| firearm_actions_v2 | 1297 | 82.88% | 121 |
| sohas_everyday | 211 | 100.00% | 0 |

## 한계

- V3 has no handgun clips; firearm validation positives are long guns. Test V2 includes handguns, V4 adds an independent long-gun performer.
- Clip action labels transferred to central RGB frames; visible annotated firearms required for armed clips. No per-frame intent labels.
- Frame counts are correlated within videos; clip-mean metrics are reported separately.
- SOHAS groups are source-separated, not proven person-separated. Only four actors are available in the action source.
- No real fisheye, deployment-camera, or multi-person calibration; softmax cannot guarantee detection of out-of-distribution images.
- ordinary is an observed no-firearm training class, not civilian identity or a guarantee of safety.
- Firearm Actions data is CC BY-NC 3.0; commercial use requires the owner's permission.

[입력·실행·라이선스 명세](../../../docs/security-rgb.md).
