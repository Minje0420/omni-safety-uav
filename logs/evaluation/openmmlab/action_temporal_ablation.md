# Single-frame vs temporal action ablation

Generated: `2026-09-22T05:13:14.595125+00:00`

Identical Firearm Actions v2 held-out clips and class map; the TSN baseline sees one deterministic center frame while TSM sees eight sampled frames.

| Metric | One-frame TSN | Eight-frame TSM | TSM − TSN |
|---|---:|---:|---:|
| Top-1 accuracy | 0.3861 | 0.8119 | +0.4257 |
| Macro-F1 | 0.1191 | 0.5191 | +0.4000 |
| `aiming_like` precision | 0.3838 | 0.8919 | +0.5081 |
| `aiming_like` recall | 1.0000 | 0.8684 | -0.1316 |
| `aiming_like` F1 | 0.5547 | 0.8800 | +0.3253 |
| Non-aiming → aiming false-trigger rate | 96.83% (61/63) | 6.35% (4/63) | -90.48% |
| Carrying → aiming false-trigger rate | 97.87% (46/47) | 2.13% (1/47) | -95.74% |

The one-frame model predicts `aiming_like` for 99/101 test clips. It therefore reaches perfect aiming recall by treating almost every non-aiming clip as a threat. The temporal model removes 57 of 61 non-aiming false triggers and 45 of 46 carrying false triggers, while retaining 33/38 aiming clips.

Decision: keep the eight-frame TSM runtime model. The one-frame TSN is an ablation only and is not promoted.

## Limitations

- This is a public-dataset ablation, not a real underbody-fisheye validation.
- The split is small and class-imbalanced; subject-separated rig data remains required.
- The classifier output alone never triggers flight; weapon association, UAV direction, persistence, freshness, and uncertainty gates remain mandatory.
