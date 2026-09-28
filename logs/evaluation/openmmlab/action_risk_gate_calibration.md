# Runtime-equivalent action/risk gate calibration

Generated: `2026-09-22T05:31:28.136705+00:00`

Status: **passed**

The TSM is evaluated with the same eight-frame, single-CenterCrop preprocessing used by the runtime adapter. `unknown` is reported separately and is not assumed safe.
The requested 0.95 fused-danger validation recall is infeasible without crossing the state machine's CAUTION boundary; the reported danger floor is the highest threshold with the maximum feasible recall under that constraint.

| Threshold | Previous | Calibrated | Validation recall | Validation specificity |
|---|---:|---:|---:|---:|
| Action evidence | 0.650000 | 0.626206 | 1.0000 | 1.0000 |
| Fused danger | 0.750000 | 0.468310 | 0.9412 | 1.0000 |

| Held-out directed-firearm replay | Previous ABORT | Calibrated ABORT | Clips |
|---|---:|---:|---:|
| `neutral` | 0 | 0 | 8 |
| `carrying` | 0 | 0 | 47 |
| `pointing_like` | 0 | 0 | 6 |
| `aiming_like` | 24 | 30 | 38 |
| `unknown` | 2 | 2 | 2 |

Known-safe ABORTs remain **0/61**. Aiming ABORTs increase from **24/38** to **30/38**. Both `aiming_away` and `no_verified_firearm` counterfactuals produce 0/101 ABORTs.

A pure `pointing_like=1.0` output contributes only 0.60 action evidence, below the calibrated 0.626206 floor.

## Limitations

- Thresholds are a public-dataset baseline, not real underbody-fisheye calibration.
- The validation split contains only 17 aiming clips; rig-data recalibration is required.
- The directed context is standardized because this dataset has no UAV-relative 3D aim labels.
- ABORT still requires sustained fresh evidence plus independent alignment and verified-firearm gates.
