# Camera calibration registry

실제 기체에서 quarterKalibr/OmniNxt로 얻은 rig 보정값을 이 디렉터리에 저장한다. 파일 이름은 capture envelope의 `calibration_id`와 동일한 `<calibration_id>.json`을 사용한다.

임의의 예제 수치를 실제 보정값처럼 사용하지 않도록 운영용 보정 파일은 기본 제공하지 않는다. 원격 인식 backend는 요청의 보정 파일과 동기화된 metric depth가 모두 없으면 UAV 지향 확률 및 거리를 신뢰값으로 만들지 않는다.

기준 하드웨어 배치는 기체 하부 중앙 장착형 단일 어안카메라다. `base_link`는 FLU(x 전방, y 좌측, z 상방), 카메라는 ROS optical convention을 사용한다. 따라서 실제 카메라 원점은 기본적으로 `base_link` 아래(z<0)에 있고 광축은 아래를 향해야 한다. 시뮬레이션의 명목 배치는 `config/simulation/maniskill_underbody_rig.json`에 있으며, 그 수치는 장면 구성용일 뿐 실제 보정값으로 사용하지 않는다.

`temporal_fisheye_mapper`는 이 파일의 Mei intrinsics, distortion,
`rotation_camera_to_base`, `translation_camera_in_base_m`를 그대로 사용한다. 실제
보정 파일이 없으면 노드는 시작을 거부하며 명목 수치로 지도를 생성하지 않는다.
