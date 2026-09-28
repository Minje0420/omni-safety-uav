import json
import tempfile
import unittest
from pathlib import Path

from omni_safety.config import load_system_config
from omni_safety.paths import ProjectPaths


ROOT = Path(__file__).resolve().parents[1]


class ConfigAndPathsTests(unittest.TestCase):
    def test_default_config_has_three_distinct_rates(self) -> None:
        config = load_system_config(ROOT / "config" / "system.json")
        self.assertEqual(config.loops.base_control_hz, 50.0)
        self.assertEqual(config.loops.detection_normal_hz, 2.0)
        self.assertEqual(config.loops.detection_candidate_hz, 5.0)
        self.assertEqual(config.loops.detection_threat_hz, 10.0)
        self.assertEqual(config.loops.avoidance_hz, 30.0)
        self.assertEqual(config.mapping.target_local_map_hz, 30.0)
        self.assertEqual(
            config.planning.maximum_speed_mps,
            config.vehicle.maximum_speed_mps,
        )
        self.assertEqual(
            config.planning.maximum_acceleration_mps2,
            config.vehicle.maximum_acceleration_mps2,
        )
        self.assertEqual(
            len(
                {
                    config.loops.base_control_hz,
                    config.loops.detection_normal_hz,
                    config.loops.avoidance_hz,
                }
            ),
            3,
        )

    def test_unmeasured_high_speed_template_cannot_be_activated(self) -> None:
        source = json.loads((ROOT / "config/system.json").read_text())
        source["vehicle_profile"] = "vehicles/high_speed_40mps.template.json"
        with tempfile.TemporaryDirectory() as temporary:
            config_root = Path(temporary)
            (config_root / "vehicles").mkdir()
            (config_root / "system.json").write_text(json.dumps(source))
            (config_root / "vehicles/high_speed_40mps.template.json").write_text(
                (ROOT / "config/vehicles/high_speed_40mps.template.json").read_text()
            )
            with self.assertRaisesRegex(ValueError, "unmeasured numeric fields"):
                load_system_config(config_root / "system.json")

    def test_unmeasured_indoor_30_mps_template_cannot_be_activated(self) -> None:
        source = json.loads((ROOT / "config/system.json").read_text())
        source["vehicle_profile"] = "vehicles/indoor_30mps.template.json"
        with tempfile.TemporaryDirectory() as temporary:
            config_root = Path(temporary)
            (config_root / "vehicles").mkdir()
            (config_root / "system.json").write_text(json.dumps(source))
            (config_root / "vehicles/indoor_30mps.template.json").write_text(
                (ROOT / "config/vehicles/indoor_30mps.template.json").read_text()
            )
            with self.assertRaisesRegex(ValueError, "unmeasured numeric fields"):
                load_system_config(config_root / "system.json")

    def test_all_default_artifact_paths_are_inside_project(self) -> None:
        paths = ProjectPaths(ROOT)
        for name in ("raw_data", "trained_models", "log_root", "external_root"):
            self.assertTrue(paths[name].is_relative_to(ROOT.resolve()))

    def test_escape_path_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "config").mkdir()
            (root / "config" / "paths.json").write_text(
                json.dumps({"schema_version": 1, "data_root": "../outside"}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "escapes project root"):
                ProjectPaths(root)


if __name__ == "__main__":
    unittest.main()
