#!/usr/bin/env python3
"""Run reproducible randomized closed-loop avoidance safety trials."""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from math import cos, pi, sin, sqrt
from pathlib import Path

from omni_safety.closed_loop_sim import ClosedLoopResult, simulate_closed_loop
from omni_safety.config import load_system_config
from omni_safety.models import SafetyState
from omni_safety.ports import Position3D


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "config/system.json"
DEFAULT_REPORT = PROJECT_ROOT / "logs/simulation/avoidance_monte_carlo_100.json"


@dataclass(frozen=True)
class TrialSpec:
    index: int
    seed: int
    layout: str
    initial_position_enu: Position3D
    initial_velocity_enu: Position3D
    threat_position_enu: Position3D
    threat_active_until_s: float
    map_age_s: float
    map_outages: tuple[tuple[float, float], ...]
    obstacles: tuple[Position3D, ...]


def _distance(first: Position3D, second: Position3D) -> float:
    return sqrt(
        (first.x - second.x) ** 2
        + (first.y - second.y) ** 2
        + (first.z - second.z) ** 2
    )


def _sample_line(
    start: Position3D,
    away: tuple[float, float],
    forward_start_m: float,
    lateral_start_m: float,
    forward_end_m: float,
    lateral_end_m: float,
    spacing_m: float,
) -> tuple[Position3D, ...]:
    length = sqrt(
        (forward_end_m - forward_start_m) ** 2
        + (lateral_end_m - lateral_start_m) ** 2
    )
    count = max(1, int(length / spacing_m + 0.5))
    lateral_axis = (-away[1], away[0])
    points = []
    for step in range(count + 1):
        fraction = step / count
        forward = forward_start_m + (forward_end_m - forward_start_m) * fraction
        lateral = lateral_start_m + (lateral_end_m - lateral_start_m) * fraction
        points.append(
            Position3D(
                start.x + away[0] * forward + lateral_axis[0] * lateral,
                start.y + away[1] * forward + lateral_axis[1] * lateral,
                start.z,
            )
        )
    return tuple(points)


def _obstacle_layout(
    rng: random.Random,
    layout: str,
    start: Position3D,
    away: tuple[float, float],
    spacing_m: float,
) -> tuple[Position3D, ...]:
    if layout == "open":
        return ()
    if layout == "offset_wall":
        forward = rng.uniform(4.0, 5.5)
        opening_side = rng.choice((-1.0, 1.0))
        if opening_side > 0.0:
            bounds = (-5.5, 1.5)
        else:
            bounds = (-1.5, 5.5)
        return _sample_line(
            start, away, forward, bounds[0], forward, bounds[1], spacing_m
        )
    if layout == "corridor":
        half_width = rng.uniform(2.7, 3.4)
        first = _sample_line(
            start, away, -1.0, -half_width, 10.0, -half_width, spacing_m
        )
        second = _sample_line(
            start, away, -1.0, half_width, 10.0, half_width, spacing_m
        )
        return first + second
    if layout == "corner":
        forward = rng.uniform(4.5, 5.5)
        side = rng.choice((-1.0, 1.0))
        cross = _sample_line(
            start, away, forward, -5.5 * side, forward, 1.5 * side, spacing_m
        )
        leg = _sample_line(
            start, away, forward, 1.5 * side, 10.0, 1.5 * side, spacing_m
        )
        return cross + leg
    raise ValueError(f"unknown obstacle layout: {layout}")


def build_trial_spec(
    index: int,
    campaign_seed: int,
    voxel_size_m: float,
    maximum_speed_mps: float,
    maximum_map_age_s: float,
) -> TrialSpec:
    seed = campaign_seed + index * 1_000_003
    rng = random.Random(seed)
    start = Position3D(0.0, 0.0, rng.uniform(2.0, 3.5))
    threat_angle = rng.uniform(-pi, pi)
    threat_distance = rng.uniform(8.5, 14.0)
    threat = Position3D(
        start.x + threat_distance * cos(threat_angle),
        start.y + threat_distance * sin(threat_angle),
        0.0,
    )
    away = (-cos(threat_angle), -sin(threat_angle))

    speed = rng.uniform(0.0, maximum_speed_mps)
    velocity_angle = rng.uniform(-pi, pi)
    vertical_velocity = speed * rng.uniform(-0.08, 0.08)
    horizontal_speed = sqrt(speed**2 - vertical_velocity**2)
    initial_velocity = Position3D(
        horizontal_speed * cos(velocity_angle),
        horizontal_speed * sin(velocity_angle),
        vertical_velocity,
    )

    layout = rng.choices(
        ("open", "offset_wall", "corridor", "corner"),
        weights=(15, 35, 25, 25),
        k=1,
    )[0]
    obstacles = _obstacle_layout(rng, layout, start, away, voxel_size_m)
    map_age_s = rng.uniform(0.0, maximum_map_age_s)
    if rng.random() < 0.20:
        outage_start = rng.uniform(1.1, 2.2)
        map_outages = ((outage_start, outage_start + rng.uniform(0.20, 0.65)),)
    else:
        map_outages = ()
    return TrialSpec(
        index=index,
        seed=seed,
        layout=layout,
        initial_position_enu=start,
        initial_velocity_enu=initial_velocity,
        threat_position_enu=threat,
        threat_active_until_s=rng.uniform(2.6, 4.0),
        map_age_s=map_age_s,
        map_outages=map_outages,
        obstacles=obstacles,
    )


def _evaluate(result: ClosedLoopResult, spec: TrialSpec, config) -> dict[str, object]:
    positions = tuple(sample.position_enu for sample in result.samples)
    person_distances = tuple(
        _distance(position, result.threat_position_enu) for position in positions
    )
    obstacle_distances = tuple(
        _distance(position, obstacle)
        for position in positions
        for obstacle in result.obstacles
    )
    lower = config.planning.geofence_min_enu
    upper = config.planning.geofence_max_enu
    reference_distances = (
        tuple(_distance(position, result.reference_enu) for position in positions)
        if result.reference_enu is not None
        else ()
    )
    recovery_error = (
        _distance(positions[-1], result.reference_enu)
        if result.reference_enu is not None
        else None
    )
    state_chain = tuple(state.value for state in result.states_seen)
    checks = {
        "ordered_state_chain": state_chain
        == ("NORMAL", "CAUTION", "ABORT", "RECOVERY"),
        "returned_to_normal": result.samples[-1].state is SafetyState.NORMAL,
        "safe_distance_achieved": bool(
            reference_distances
            and max(reference_distances)
            >= 0.9 * config.planning.safe_distance_step_m
        ),
        "person_clearance": min(person_distances)
        >= config.flight.minimum_person_distance_m,
        "obstacle_clearance": (
            not obstacle_distances
            or min(obstacle_distances) >= config.flight.minimum_obstacle_distance_m
        ),
        "geofence": all(
            lower[0] <= point.x <= upper[0]
            and lower[1] <= point.y <= upper[1]
            and lower[2] <= point.z <= upper[2]
            for point in positions
        ),
        "recovery": bool(
            recovery_error is not None
            and recovery_error <= config.flight.recovery_position_tolerance_m
        ),
        "physics_collision_free": result.physics_collision_count == 0,
    }
    failed_checks = tuple(name for name, passed in checks.items() if not passed)
    return {
        "index": spec.index,
        "seed": spec.seed,
        "layout": spec.layout,
        "passed": not failed_checks,
        "failed_checks": failed_checks,
        "conditions": {
            "initial_position_enu": asdict(spec.initial_position_enu),
            "initial_velocity_enu": asdict(spec.initial_velocity_enu),
            "initial_speed_mps": _distance(
                spec.initial_velocity_enu, Position3D(0.0, 0.0, 0.0)
            ),
            "threat_position_enu": asdict(spec.threat_position_enu),
            "threat_active_until_s": spec.threat_active_until_s,
            "map_age_ms": spec.map_age_s * 1000.0,
            "map_outages_s": spec.map_outages,
            "obstacle_point_count": len(spec.obstacles),
        },
        "checks": checks,
        "metrics": {
            "maximum_speed_mps": max(sample.speed_mps for sample in result.samples),
            "minimum_person_distance_m": min(person_distances),
            "minimum_obstacle_distance_m": (
                min(obstacle_distances) if obstacle_distances else None
            ),
            "maximum_abort_displacement_m": (
                max(reference_distances) if reference_distances else None
            ),
            "recovery_error_m": recovery_error,
            "final_state": result.samples[-1].state.value,
            "physics_collision_count": result.physics_collision_count,
        },
        "planner_diagnostics": dict(result.planner_diagnostics),
    }


def _run_trial(
    spec: TrialSpec, config_path: str, duration_s: float
) -> dict[str, object]:
    config = load_system_config(config_path)
    result = simulate_closed_loop(
        config,
        duration_s=duration_s,
        threat_active_until_s=spec.threat_active_until_s,
        map_outages=spec.map_outages,
        obstacles=spec.obstacles,
        maneuver_seed=spec.seed,
        initial_position_enu=spec.initial_position_enu,
        initial_velocity_enu=spec.initial_velocity_enu,
        threat_position_enu=spec.threat_position_enu,
        map_age_s=spec.map_age_s,
    )
    return _evaluate(result, spec, config)


def _wilson_interval(successes: int, trials: int) -> tuple[float, float]:
    if trials <= 0:
        return 0.0, 0.0
    z = 1.959963984540054
    rate = successes / trials
    denominator = 1.0 + z**2 / trials
    center = (rate + z**2 / (2.0 * trials)) / denominator
    margin = z * sqrt(
        rate * (1.0 - rate) / trials + z**2 / (4.0 * trials**2)
    ) / denominator
    return center - margin, center + margin


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--required-successes", type=int, default=95)
    parser.add_argument("--seed", type=int, default=20260921)
    parser.add_argument("--duration-s", type=float, default=45.0)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT)
    return parser.parse_args()


def main() -> None:
    arguments = _arguments()
    if arguments.trials <= 0:
        raise SystemExit("--trials must be positive")
    if not 0 <= arguments.required_successes <= arguments.trials:
        raise SystemExit("--required-successes must be within the trial count")
    if arguments.workers <= 0 or arguments.duration_s <= 0.0:
        raise SystemExit("--workers and --duration-s must be positive")
    config_path = arguments.config.resolve()
    config = load_system_config(config_path)
    specs = tuple(
        build_trial_spec(
            index,
            arguments.seed,
            config.planning.voxel_size_m,
            config.vehicle.maximum_speed_mps,
            min(0.140, config.flight.map_reject_after_ms / 1000.0),
        )
        for index in range(arguments.trials)
    )
    started = time.monotonic()
    results = []
    with ProcessPoolExecutor(max_workers=arguments.workers) as executor:
        futures = {
            executor.submit(
                _run_trial, spec, str(config_path), arguments.duration_s
            ): spec.index
            for spec in specs
        }
        for completed, future in enumerate(as_completed(futures), start=1):
            results.append(future.result())
            if completed == 1 or completed % 10 == 0 or completed == arguments.trials:
                elapsed = time.monotonic() - started
                rate = completed / elapsed if elapsed > 0.0 else 0.0
                remaining = (arguments.trials - completed) / rate if rate > 0.0 else 0.0
                passed = sum(bool(item["passed"]) for item in results)
                print(
                    f"completed={completed}/{arguments.trials} passed={passed} "
                    f"elapsed_s={elapsed:.1f} eta_s={remaining:.1f}",
                    flush=True,
                )

    results.sort(key=lambda item: int(item["index"]))
    successes = sum(bool(item["passed"]) for item in results)
    lower, upper = _wilson_interval(successes, arguments.trials)
    failure_counts: dict[str, int] = {}
    layout_counts: dict[str, dict[str, int]] = {}
    for result in results:
        layout = str(result["layout"])
        group = layout_counts.setdefault(layout, {"trials": 0, "successes": 0})
        group["trials"] += 1
        group["successes"] += int(bool(result["passed"]))
        for reason in result["failed_checks"]:
            failure_counts[str(reason)] = failure_counts.get(str(reason), 0) + 1
    elapsed_s = time.monotonic() - started
    obstacle_minimums = [
        float(item["metrics"]["minimum_obstacle_distance_m"])
        for item in results
        if item["metrics"]["minimum_obstacle_distance_m"] is not None
    ]
    report = {
        "schema_version": 1,
        "campaign": "randomized_indoor_avoidance_safety",
        "scope": (
            "Kinematic closed-loop planner validation within the selected simulation "
            "vehicle profile; not real-flight or projectile-evasion probability."
        ),
        "campaign_seed": arguments.seed,
        "trials": arguments.trials,
        "required_successes": arguments.required_successes,
        "successes": successes,
        "failures": arguments.trials - successes,
        "success_rate": successes / arguments.trials,
        "wilson_95_interval": {"lower": lower, "upper": upper},
        "passed": successes >= arguments.required_successes,
        "elapsed_s": elapsed_s,
        "workers": arguments.workers,
        "vehicle_profile": config.vehicle.profile_id,
        "vehicle_maximum_speed_mps": config.vehicle.maximum_speed_mps,
        "map_age_range_ms": [
            0.0,
            min(140.0, config.flight.map_reject_after_ms),
        ],
        "failure_counts": failure_counts,
        "layout_results": layout_counts,
        "minimums": {
            "person_distance_m": min(
                float(item["metrics"]["minimum_person_distance_m"])
                for item in results
            ),
            "obstacle_distance_m": min(obstacle_minimums) if obstacle_minimums else None,
        },
        "recovery_error_m": {
            "maximum": max(
                float(item["metrics"]["recovery_error_m"])
                for item in results
                if item["metrics"]["recovery_error_m"] is not None
            ),
            "median": statistics.median(
                float(item["metrics"]["recovery_error_m"])
                for item in results
                if item["metrics"]["recovery_error_m"] is not None
            ),
        },
        "results": results,
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "results"}, indent=2))
    print(f"wrote {arguments.output}")
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
