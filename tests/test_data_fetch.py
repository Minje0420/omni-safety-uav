import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from omni_safety.data_fetch import (
    DatasetSource,
    extract_archive,
    file_sha256,
    load_dataset_sources,
    verify_archive,
)
from omni_safety.data_prepare import (
    firearm_action_label,
    sohas_source_group,
    stable_group_splits,
    youtube_video_id,
)


def source_for(root: Path, archive: Path, extract_to: Path) -> DatasetSource:
    return DatasetSource(
        dataset_id="sample",
        name="sample",
        version="1",
        purpose="test",
        license="test",
        license_url="https://example.test/license",
        source_page="https://example.test",
        archive=archive,
        extract_to=extract_to,
        size_bytes=archive.stat().st_size,
        sha256=file_sha256(archive),
        download_url="https://example.test/archive.zip",
        metadata_url=None,
        remote_filename=None,
        non_commercial_only=False,
        repository_url=None,
        repository_commit=None,
        repository_path=None,
    )


class DataFetchTests(unittest.TestCase):
    def test_public_action_code_mapping_keeps_ambiguous_actions_unknown(self) -> None:
        self.assertEqual(firearm_action_label("PCH2"), "carrying")
        self.assertEqual(firearm_action_label("PAW7"), "aiming_like")
        self.assertEqual(firearm_action_label("N8"), "pointing_like")
        self.assertEqual(firearm_action_label("PAH9"), "unknown")

    def test_group_split_is_stable_and_disjoint(self) -> None:
        first = stable_group_splits([f"g{i}" for i in range(20)])
        second = stable_group_splits(reversed([f"g{i}" for i in range(20)]))
        self.assertEqual(first, second)
        self.assertEqual(list(first.values()).count("train"), 16)
        self.assertEqual(list(first.values()).count("validation"), 2)
        self.assertEqual(list(first.values()).count("test"), 2)

    def test_youtube_video_id_handles_ids_with_url_suffixes(self) -> None:
        self.assertEqual(
            youtube_video_id("IV0TpHM3TOU&t=1s_30_60_000115.jpg"),
            "IV0TpHM3TOU&t=1s",
        )

    def test_sohas_video_frames_share_a_group_but_stills_do_not(self) -> None:
        self.assertEqual(sohas_source_group("ABbframe00145"), "sequence:ABbframe")
        self.assertEqual(
            sohas_source_group("KravMagaTraining4614"),
            "sequence:KravMagaTraining",
        )
        self.assertNotEqual(
            sohas_source_group("pistol_0001"), sohas_source_group("pistol_0002")
        )

    def test_lock_rejects_archive_outside_data(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "data").mkdir()
            lock = root / "data" / "lock.json"
            lock.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "datasets": [
                            {
                                "id": "bad",
                                "name": "bad",
                                "version": "1",
                                "purpose": "test",
                                "license": "test",
                                "license_url": "https://example.test/license",
                                "source_page": "https://example.test",
                                "download_url": "https://example.test/x.zip",
                                "archive": "outside.zip",
                                "extract_to": "data/raw/bad",
                                "size_bytes": 1,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "inside data"):
                load_dataset_sources(lock, root)

    def test_verify_checks_size_and_hash(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "sample.zip"
            archive.write_bytes(b"abc")
            source = source_for(root, archive, root / "out")
            self.assertEqual(verify_archive(source), file_sha256(archive))
            archive.write_bytes(b"changed")
            with self.assertRaisesRegex(RuntimeError, "size mismatch"):
                verify_archive(source)

    def test_safe_extract_and_completion_marker(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "sample.zip"
            with zipfile.ZipFile(archive, "w") as output:
                output.writestr("folder/item.txt", "ok")
            source = source_for(root, archive, root / "out")
            extract_archive(source)
            self.assertEqual((root / "out/folder/item.txt").read_text(), "ok")
            extract_archive(source)

    def test_zip_traversal_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "unsafe.zip"
            with zipfile.ZipFile(archive, "w") as output:
                output.writestr("../escape.txt", "bad")
            source = source_for(root, archive, root / "out")
            with self.assertRaisesRegex(RuntimeError, "unsafe ZIP"):
                extract_archive(source)
            self.assertFalse((root / "escape.txt").exists())


if __name__ == "__main__":
    unittest.main()
