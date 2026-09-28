# 위험행동 인식 데이터 결정

기준일은 2026-09-22이다. 공개 데이터만으로는 **하부 단일 어안카메라를 향해
총을 조준하는 행동**의 정답을 직접 제공하는 완전한 세트가 없다. 따라서 물체,
행동, 공중 시점, 실제 UAV 지향성을 분리해 사용하며, 실제 지향성 최종 평가는
비기능성 모형을 사용한 자체 하부 어안 데이터로 수행한다.

## 채택

| 데이터 | 역할 | 사용 범위 | 라이선스/제약 |
|---|---|---|---|
| Firearm Actions v2 | 시간 행동 | `neutral`, 일상 물체/총기 `carrying`, 휴대폰 `pointing-like`, 총기 `aiming-like` | CC BY-NC 3.0, 별도 허가 없는 상업 사용 금지 |
| YouTube-GDD | 1차 사람·총 검출 및 총기 crop | 사람/총 RTMDet와 2차 검증기의 총기 양성 표본 | 저장소 Apache-2.0, 원 영상 권리는 별도 검토 필요 |
| SOHAS weapons and similar handled objects | 총기 제안 하드 네거티브 | 휴대폰·칼·지갑·지폐·카드를 총기로 오인하는 사례 억제; pistol 양성도 사용 | CC BY 4.0 |
| 자체 하부 어안 데이터 | 실제 도메인 미세조정·최종 시험 | 모형 물체, 0–360° 방위, 거리·어안 반경·조명·가림, UAV 지향/비지향 | 동의·비식별화·안전절차 필요 |

`data/datasets.lock.json`은 세 공개 데이터의 버전, 라이선스와 출처를 고정한다.
SOHAS는 커밋 `48860b990e4d4f57fe100248887fceb248475dc8`의 필요한 검출 폴더만
sparse checkout한다.

## 분리 또는 보류

- VisDrone은 공중 시점 사람 검출·추적 평가에는 유용하지만 라벨 온톨로지에
  무기가 없다. 따라서 사람 상자에 무기 라벨이 없다는 이유만으로 `총기 없음`
  정답으로 사용하지 않는다. 별도 수동 검수 전에는 총기 검증기의 음성 표본에
  섞지 않는다.
- Dual-UAV Dataset for Detection and Localization of Armed Individuals
  (Zenodo DOI `10.5281/zenodo.18746168`)는 UAV 시점의 소총 모형과 우산을
  포함해 관련성이 높다. 그러나 2026-09-21 현재 레코드의 Rights/License가
  비어 있으므로 저자에게 사용 조건을 확인하기 전에는 내려받거나 학습하지 않는다.
- Roboflow Universe의 사용자 업로드 세트는 버전·원저작권·중복 출처를 각각
  확인하기 전에는 기준 학습 세트로 사용하지 않는다.

## 현재 학습 구성

1. RTMDet-tiny가 `person`과 `gun` 후보를 검출한다.
2. 총 후보 crop은 ResNet-18 2차 검증기가 `firearm`과 `lookalike`를 구분한다.
   학습 인덱스는 `data/annotations/firearm_verifier/manifest.json`이며 장면 단위
   split을 사용한다.
3. 사람 crop의 TSM이 시간 행동을 분류한다. 단순 휴대와 일상 물체 지시는
   `ABORT` 증거가 아니다.
4. 3D 팔 방향과 사람→UAV 벡터의 정렬을 계산한다. 실제 metric depth와 실측
   어안 보정이 없으면 이 단계는 위험 확정값을 만들지 않는다.
5. `총-사람 연결`, `aiming-like`, `UAV 방향 정렬`이 모두 임계값을 넘고 600 ms
   지속될 때만 `ABORT`를 허용한다.

## 어안 360° 처리의 의미

하부 200° 어안 한 대는 전 구면 카메라가 아니라 하방 반구와 수평선 주변의
0–360° 방위각을 원형 영상으로 본다. 파생 학습 세트는 원근 영상을 등거리 어안으로
변환한 뒤 광축 기준 0–360° 회전을 적용한다. train/validation/test 각각에 대해
45° 단위 8개 방위 구간이 모두 존재하는지 구조 검사한다. 이 변환은 회전·왜곡
절제 실험용이며, 공중 하향 시점 자체를 만들어내지는 않으므로 실제 하부 어안
수집을 대체하지 않는다.

## 현재 공개·합성 기준선

- 360° 합성 어안 detector: held-out 381장, mAP 0.4412, mAP50 0.6884.
  동일 시험에서 원근 detector 직접 전이는 mAP 0.1701이므로 직접학습 이득은
  +0.2711이다.
- 45° 단위 8방위의 mAP 범위는 0.4137–0.5601이며 모든 구간에 시험 표본이 있다.
- 총기/유사물체 제안 검증기: 장면 분리 시험 1,184 crop에서 recall 0.9590,
  specificity 0.9953, precision 0.9972, F1 0.9777이다.
- 시간 행동 모델: 사람 분리 시험 101 clip에서 top-1 0.8119, macro-F1 0.5191,
  `aiming_like` precision 0.8919, recall 0.8684, F1 0.8800이다.
- 결정론적 융합 시험에서는 일반인, 휴대폰 지시, 총기 휴대, UAV 반대 조준은
  `NORMAL`을 유지하고 총기 연결·조준·UAV 정렬이 모두 지속된 경우만 `ABORT`한다.

원시 지표는 `logs/evaluation/openmmlab/evaluation_summary.json`,
`models/trained/firearm_verifier/metrics.json`,
`logs/evaluation/threat_gate_matrix.json`에 기록한다.
실측 수집 형식과 안전 절차는 `docs/controlled-fisheye-collection.md`에 고정한다.

## 현재 한계

- 공개 행동 데이터는 CCTV/휴대전화 시점이며 UAV를 실제 표적으로 지정한 3D
  지향 라벨이 없다.
- 합성 어안은 렌즈 왜곡·방위 회전만 모사하며 고도에 따른 사람 외형과 실제
  광학 특성은 모사하지 못한다.
- 최종 임계값은 자체 하부 어안 validation에서 `aiming-at-UAV` recall과
  `carrying/not-directed` false-abort rate를 함께 보고한 뒤 동결해야 한다.
- 실제 보정 파일과 metric depth가 없으므로 현재 공개 데이터 성능만으로 실기체
  위험 판정을 승인할 수 없다.
