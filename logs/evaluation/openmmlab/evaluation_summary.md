# OpenMMLab held-out evaluation

Generated: `2026-09-22T01:38:41.455534+00:00`

| Evaluation | Samples | Primary metric | Value |
|---|---:|---|---:|
| Perspective detector | 381 | bbox mAP 50:95 | 0.6393 |
| Perspective detector on fisheye | 381 | bbox mAP 50:95 | 0.1701 |
| TSM action classifier | 101 | top-1 accuracy | 0.8119 |
| TSM action classifier | 101 | macro-F1 | 0.5191 |
| Fisheye-trained detector on fisheye | 381 | bbox mAP 50:95 | 0.4412 |

## Detector class metrics

| Training/evaluation domain | Class | AP 50:95 | AP 50 | AR 50:95 max100 |
|---|---|---:|---:|---:|
| perspective → perspective | person | 0.7751 | 0.9093 | 0.8488 |
| perspective → perspective | gun | 0.5035 | 0.7560 | 0.6311 |
| perspective → fisheye | person | 0.2138 | 0.4898 | 0.4049 |
| perspective → fisheye | gun | 0.1264 | 0.3023 | 0.2768 |
| fisheye → fisheye | person | 0.5399 | 0.8053 | 0.7267 |
| fisheye → fisheye | gun | 0.3425 | 0.5716 | 0.5358 |

## Action class metrics

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| neutral | 0.5000 | 0.1250 | 0.2000 | 8 |
| carrying | 0.7627 | 0.9574 | 0.8491 | 47 |
| pointing_like | 1.0000 | 0.5000 | 0.6667 | 6 |
| aiming_like | 0.8919 | 0.8684 | 0.8800 | 38 |
| unknown | 0.0000 | 0.0000 | 0.0000 | 2 |

Confusion-matrix rows are truth labels and columns are predicted labels in this order: `neutral`, `carrying`, `pointing_like`, `aiming_like`, `unknown`.

```text
1 7 0 0 0
1 45 0 1 0
0 2 3 1 0
0 5 0 33 0
0 0 0 2 0
```

## Interpretation

The perspective-trained detector loses substantial accuracy on the deterministic fisheye transform. A direct synthetic-fisheye training comparison is included, but real underbody-camera data remain required.

Research baseline only; this report does not establish real-flight readiness.
