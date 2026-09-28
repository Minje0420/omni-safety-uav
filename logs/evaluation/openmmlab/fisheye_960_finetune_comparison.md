# 960 fine-tune candidate comparison

Generated: `2026-09-22T02:42:45+00:00`

The 30-epoch 960 fine-tune candidate was **not promoted**. The stable 640 runtime remains selected.

| Model / inference size | mAP 50:95 | mAP 50 | medium AP | gun AP | gun AR | gun medium IoU≥0.5 | gun large IoU≥0.5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| stable / 640 | 0.4412 | 0.6884 | 0.0027 | 0.3425 | 0.5358 | 32/60 | 510/517 |
| candidate / 640 | 0.4456 | 0.6870 | 0.0184 | 0.3513 | 0.5113 | 37/60 | 503/517 |
| candidate / 960 | 0.4458 | 0.6839 | 0.0022 | 0.3440 | 0.5362 | 38/60 | 498/517 |

Small-object AP remained `0.0` in all three evaluations; all three matched only `1/23` small firearm annotations at IoU≥0.5. The candidate improves medium-firearm localization but loses seven large-firearm matches at 640 and twelve at 960. At 640 its firearm AR drops from `0.5358` to `0.5113`.

On the same image and 20-frame full adapter smoke, steady p50/p95 latency was `31.2/39.7 ms` for the stable 640 runtime and `34.3/42.4 ms` for the candidate at 960. Both smoke tests passed.

For the safety runtime, the slight mAP increase does not justify the firearm-recall regression. The candidate and its reports remain quarantined under `models/experiments/` and `logs/evaluation/openmmlab/`; `config/perception.json` and the promoted stable checkpoint were not changed.

These values come from a deterministic synthetic-fisheye test set. They do not establish performance on the physical underbody camera, and the small-object subset is too small for a deployment claim.
