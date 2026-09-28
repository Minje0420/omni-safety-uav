# TSM synthetic-fisheye augmentation comparison

Generated: `2026-09-22T06:06:10.903079+00:00`

Eight deterministic 45-degree azimuth-center transforms at a 76-degree equidistant half-FOV, plus the unchanged runtime-equivalent perspective test.

## Eight-azimuth synthetic-fisheye test

| Metric | Deployed baseline | Fine-tune candidate |
|---|---:|---:|
| Top-1, mean (min–max) | 0.4493 (0.2673–0.6337) | 0.4963 (0.3564–0.7624) |
| Macro-F1, mean (min–max) | 0.1548 (0.1161–0.2660) | 0.2218 (0.1080–0.4223) |
| Aiming recall, mean (min–max) | 0.1579 (0.0000–0.4474) | 0.7796 (0.3684–0.9737) |
| Aiming F1, mean (min–max) | 0.1941 (0.0000–0.6071) | 0.5797 (0.3556–0.8506) |
| Non-aiming → aiming | 15.08% (76/504) | 56.94% (287/504) |
| Carrying → aiming | 16.22% (61/376) | 56.91% (214/376) |

| Azimuth center | Baseline top-1 | Candidate top-1 | Baseline aiming recall | Candidate aiming recall | Baseline safe→aim | Candidate safe→aim |
|---:|---:|---:|---:|---:|---:|---:|
| 22.5° | 0.6337 | 0.7624 | 0.4474 | 0.9737 | 1/63 | 12/63 |
| 67.5° | 0.4059 | 0.3762 | 0.2105 | 0.9737 | 17/63 | 62/63 |
| 112.5° | 0.2673 | 0.3663 | 0.3684 | 0.9737 | 43/63 | 62/63 |
| 157.5° | 0.4653 | 0.4356 | 0.0000 | 0.3684 | 0/63 | 25/63 |
| 202.5° | 0.4950 | 0.5842 | 0.0789 | 0.9474 | 0/63 | 30/63 |
| 247.5° | 0.4455 | 0.3663 | 0.0263 | 0.4211 | 4/63 | 36/63 |
| 292.5° | 0.4059 | 0.3564 | 0.1053 | 0.8684 | 10/63 | 55/63 |
| 337.5° | 0.4752 | 0.7228 | 0.0263 | 0.7105 | 1/63 | 5/63 |

## Runtime-equivalent perspective test

| Metric | Deployed baseline | Fine-tune candidate |
|---|---:|---:|
| Top-1 | 0.8317 | 0.7921 |
| Macro-F1 | 0.5825 | 0.5203 |
| Aiming F1 | 0.8919 | 0.8395 |
| Non-aiming → aiming | 4.76% (3/63) | 14.29% (9/63) |

## Decision

Candidate rejected: augmentation increases mean synthetic-fisheye recall but sharply increases safe-action false triggers and regresses the runtime-equivalent perspective test.
The deployed runtime checkpoint and calibrated risk thresholds are unchanged.

## Limitations

- The warp is generated from perspective public videos and is not real underbody-fisheye footage.
- Square resize followed by a global equidistant warp approximates distortion but not aerial viewpoint, range, blur, or occlusion.
- The same 101 held-out clips are reused at eight rotations, so rotated samples are not independent observations.
- The action classifier remains only one gate; verified firearm association, UAV direction, persistence, freshness, and uncertainty remain mandatory.
