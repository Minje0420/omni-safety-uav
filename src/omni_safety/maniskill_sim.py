from __future__ import annotations

"""ManiSkill/SAPIEN physics-world adapter for the safety closed loop.

The UAV is deliberately represented as a kinematic collision body. PX4 remains
the flight-dynamics authority in the project's SIH path; this adapter verifies
the safety-state, trajectory-clearance, and recovery behavior in an independent
physics scene without pretending to model rotor aerodynamics.
"""

from math import sqrt
from typing import Sequence

from .ports import Position3D


class ManiSkillUnavailable(RuntimeError):
    pass


class ManiSkillWorld:
    name = "ManiSkill-3.0.1/SAPIEN-3.0.3"

    def __init__(self, *, control_hz: float = 50.0) -> None:
        try:
            import gymnasium as gym
            import mani_skill.envs  # noqa: F401 - registers Empty-v1
            import sapien
        except ImportError as exc:
            raise ManiSkillUnavailable(
                "ManiSkill is not installed; run scripts/setup_maniskill_conda.sh"
            ) from exc

        sim_hz = 200
        if control_hz <= 0 or sim_hz % int(control_hz) != 0:
            raise ValueError("ManiSkill control_hz must be a positive divisor of 200")
        self._sapien = sapien
        self._env = gym.make(
            "Empty-v1",
            num_envs=1,
            obs_mode="none",
            render_mode=None,
            sim_backend="cpu",
            render_backend="none",
            sim_config={"sim_freq": sim_hz, "control_freq": int(control_hz)},
        )
        self._env.reset(seed=0)
        self._scene = self._env.unwrapped.scene
        self._uav = None
        self._threat = None
        self._obstacles = []
        self.collision_count = 0
        self._contact_active = False

    def _box(
        self,
        name: str,
        half_sizes: tuple[float, float, float],
        position: Position3D,
        *,
        body_type: str,
    ):
        builder = self._scene.create_actor_builder()
        builder.add_box_collision(half_size=half_sizes)
        builder.set_initial_pose(
            self._sapien.Pose([position.x, position.y, position.z])
        )
        if body_type == "kinematic":
            return builder.build_kinematic(name=name)
        if body_type == "static":
            return builder.build_static(name=name)
        raise ValueError(f"unsupported body type: {body_type}")

    def reset(
        self,
        uav_position: Position3D,
        threat_position: Position3D,
        obstacles: Sequence[Position3D],
    ) -> None:
        if self._uav is not None:
            raise RuntimeError("ManiSkillWorld instances run exactly one scenario")
        self._uav = self._box(
            "omni_safety_uav",
            (0.25, 0.25, 0.10),
            uav_position,
            body_type="kinematic",
        )
        self._threat = self._box(
            "person_safety_volume",
            (0.30, 0.30, 0.90),
            threat_position,
            body_type="static",
        )
        self._obstacles = [
            self._box(
                f"obstacle_{index}",
                (0.30, 0.30, 0.75),
                position,
                body_type="static",
            )
            for index, position in enumerate(obstacles)
        ]

    def _is_contacting(self) -> bool:
        import torch

        assert self._uav is not None and self._threat is not None
        other_actors = [self._threat, *self._obstacles]
        return any(
            float(
                torch.linalg.norm(
                    self._scene.get_pairwise_contact_forces(self._uav, actor)
                ).item()
            )
            > 1e-6
            for actor in other_actors
        )

    def advance(self, commanded_position: Position3D) -> Position3D:
        if self._uav is None:
            raise RuntimeError("reset must be called before advance")
        self._uav.set_pose(
            self._sapien.Pose(
                [commanded_position.x, commanded_position.y, commanded_position.z]
            )
        )
        self._env.step(None)
        contact = self._is_contacting()
        if contact and not self._contact_active:
            self.collision_count += 1
        self._contact_active = contact
        values = self._uav.pose.p[0].detach().cpu().tolist()
        actual = Position3D(*(float(value) for value in values))
        if any(not (-1e6 < value < 1e6) for value in values):
            raise RuntimeError("ManiSkill returned a non-finite UAV pose")
        return actual

    def close(self) -> None:
        self._env.close()

    def __enter__(self) -> "ManiSkillWorld":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()


def euclidean_distance(first: Position3D, second: Position3D) -> float:
    return sqrt(
        (first.x - second.x) ** 2
        + (first.y - second.y) ** 2
        + (first.z - second.z) ** 2
    )
