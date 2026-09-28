# 보안 카메라 RGB 이미지 분류 결과

모델: `torchvision.resnet18`, 입력 320×320, 학습 30 epoch, 검증 선택 epoch 13.

분류는 관측된 영상 행동이며 민간인/군인 신분 또는 실제 위해 의도를 의미하지 않는다.

평가 경로: 원본 RGB → 자동 사람 영역 추출 → 분류. 단일 이미지 CLI와 같은 추론 코드를 사용했다.

## 데이터

| 분리 | 이미지 | 일상 | 총기 휴대 | 조준 유사 | 행동 영상 수 |
|---|---:|---:|---:|---:|---:|
| train | 4733 | 2477 | 1092 | 1164 | 257 |
| validation | 511 | 343 | 84 | 84 | 25 |
| test | 1508 | 667 | 385 | 456 | 109 |

Firearm Actions의 사람(V)별 분리와 SOHAS의 원본 그룹 분리를 적용했다. 반복 프레임은 서로 독립된 사람/장면 표본이 아니다.

## 모델 선택과 평가

각 학습 실행 안의 체크포인트 선택 규칙: validation action-dataset macro-F1 minus 0.5 * validation ordinary-as-aiming rate; test never used for selection

시험 이미지 정확도: **84.95%**, macro-F1: **0.8441**.
행동 영상별 평균 확률 정확도: 89.91% (109개 영상), macro-F1: 0.9002.

| 분류 | Precision | Recall | F1 | 시험 이미지 |
|---|---:|---:|---:|---:|
| ordinary | 0.8555 | 0.8786 | 0.8669 | 667 |
| firearm_carrying | 0.8580 | 0.7688 | 0.8110 | 385 |
| aiming_like | 0.8347 | 0.8750 | 0.8544 | 456 |

추론 명령의 신뢰도 하한 0.65 적용 시 분류 출력 1291장, uncertain 217장 (분류 coverage 85.61%). 분류된 표본의 정확도: 89.85%.
신뢰도 하한을 통과한 일상→조준 출력: 31장. 불확실 표본을 제외한 정확도를 전체 정확도로 해석하지 않는다.

최대 확률 분류에서 일상→조준 오류: 56/667; 일상→총기휴대 또는 조준 오류: 81/667.

## 보정된 조준 검토 경보

검증 데이터로 정한 temperature=0.831238, 검토 임계값=0.61592410.

이 값은 사람의 검토 대상을 고르는 기준이다. 고정 임계값의 시험 결과:

| 실제 분류 | 조준 검토 요청 | 전체 | 비율 |
|---|---:|---:|---:|
| ordinary | 35 | 667 | 5.25% |
| firearm_carrying | 9 | 385 | 2.34% |
| aiming_like | 367 | 456 | 80.48% |

검증 오경보 목표를 만족해도 시험/현장 성능은 다를 수 있다. 임계값을 올려 오경보를 줄이면 조준을 놓칠 수 있으므로 위 재현율을 함께 확인해야 한다.

검증에서의 조준 재현율: 66.67%. 새 카메라에서의 오경보 목표 달성 또는 범행 의도 판정은 검증되지 않았다.

## 데이터 출처별 시험

| 출처 | 이미지 | 정확도 | 일상→조준 분류 오류 |
|---|---:|---:|---:|
| firearm_actions_v2 | 1297 | 82.50% | 56 |
| sohas_everyday | 211 | 100.00% | 0 |

## 실제 추론·운영자 검토

조준 임계값 이외에 총기 휴대, 낮은 분류 신뢰도, 사람 검출 실패, 다인 검출도 검토 사유다. 따라서 아래 전체 검토 비율과 조준 경보 오탐률은 다른 지표다.

| 실제 분류 | 전체 검토 요청 | uncertain | 전체 이미지 |
|---|---:|---:|---:|
| ordinary | 388 | 83 | 667 |
| firearm_carrying | 368 | 73 | 385 |
| aiming_like | 441 | 61 | 456 |

모델을 한 번 로드한 뒤 원본 읽기·사람 검출·분류의 p50=49.5 ms, p95=100.5 ms. 첫 이미지와 모델 로딩은 제외했다. 공유 GPU 실측이며 지연 보장이 아니다.
저장된 JPEG 영역 평가와 원본 직접 추론의 최대 확률 분류 차이: 61/1508장.

단일 이미지 CLI를 매번 실행하면 모델 로딩 시간이 추가된다. 상세 원본 예측은 `end_to_end_test.json`, 데이터·체크포인트 감사는 `audit.json`에 있다.

## 한계

- V3 has no handgun clips; firearm validation positives are long guns. Test V2 includes handguns, V4 adds an independent long-gun performer.
- Clip action labels transferred to central RGB frames; visible annotated firearms required for armed clips. No per-frame intent labels.
- Frame counts are correlated within videos; clip-mean metrics are reported separately.
- SOHAS groups are source-separated, not proven person-separated. Only four actors are available in the action source.
- No real fisheye, deployment-camera, or multi-person calibration; softmax cannot guarantee detection of out-of-distribution images.
- ordinary is an observed no-firearm training class, not civilian identity or a guarantee of safety.
- Firearm Actions data is CC BY-NC 3.0; commercial use requires the owner's permission.
- 사람 영역 모델은 최대 area×confidence의 한 영역만 분류한다. 다른 사람을 놓칠 수 있고, 의자 등 잘못된 영역을 사람으로 선택할 수도 있다.
- 기준선 시험 결과를 본 뒤 전처리 후보를 개발했으므로 실험 간 비교는 탐색적이다. 실제 설치 카메라의 새로운 인물·장면 평가가 필요하다.

[입력·실행·라이선스 명세](../../../docs/security-rgb.md).
