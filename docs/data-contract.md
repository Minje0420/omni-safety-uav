# Dataset contract

모든 데이터셋은 `data/` 안에 원본 파일과 `manifest.json`을 함께 둔다. manifest에는 출처, 버전, 라이선스, 라벨, 파일별 split·subject·scene·미디어/주석 경로·SHA-256을 기록한다.

## Split invariant

- 같은 사람은 학습·검증·시험 중 하나에만 속한다.
- 같은 촬영 scene 역시 하나의 split에만 속한다.
- 공개 CCTV 데이터는 `pretraining` 용도로 별도 manifest를 사용하고, 공중 어안 시험 성능의 근거로 사용하지 않는다.
- 인물 신원을 제공하지 않는 YouTube-GDD는 원본 영상 ID를 보수적인 그룹 대리값으로 사용한다. 이는 동일 영상 프레임 누수를 막지만 서로 다른 영상에 등장하는 동일 인물까지 보장하지 못하므로 최종 시험 자료로 사용하지 않는다.
- 자체 데이터의 시험 split은 모델과 임계값을 고정하기 전까지 열어보지 않는다.

## Public label mapping

- 행동 데이터의 논문 코드 `PCH*`/`PCW*`는 `carrying`, `PAH*`/`PAW*`는 `aiming_like`로 매핑한다.
- `N8`/`N9` 휴대전화 촬영은 위험물체가 아닌 `pointing_like` 혼동 음성으로 사용한다.
- `PAH9` 재장전처럼 UAV 지향성을 직접 뜻하지 않는 동작은 `unknown`으로 보존한다.
- 공개 행동 데이터는 참가자 다섯 명뿐이므로 `P1/P2/P5=train`, `P4=validation`, `P3=test`로 고정한다. 이 조합은 주체 누수를 막으면서 희귀 `unknown`을 세 split 모두에 남긴다. 임계값 확정에는 별도의 공중 어안·주체 분리 자체 데이터가 필요하다.

## Required annotation layers

1. 영상/카메라 ID와 시간 범위
2. 사람 bbox, track ID, visible/occluded 플래그
3. 손에 든 물체 bbox, 클래스, 사람-물체 pair ID
4. 신체 keypoint와 confidence
5. 행동 구간: `neutral`, `carrying`, `pointing_like`, `aiming_like`, `unknown`
6. UAV 지향 여부와 가능한 경우 3D 방향 벡터
7. 거리·방위·어안 반경·조명·가림 조건 태그

## Validation

`scripts/validate_dataset.py`는 루트 밖 경로, 라이선스 미정, 필수 라벨 누락, 파일 누락, subject/scene split 누수 및 선택적 SHA-256 불일치를 거부한다.
