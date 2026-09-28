from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping


class ExperimentLogger:
    """Append-only JSONL logger rooted in the project log directory."""

    def __init__(
        self,
        log_root: str | Path,
        experiment_id: str,
        metadata: Mapping[str, object],
    ) -> None:
        log_root = Path(log_root).resolve()
        if not experiment_id or any(char not in "-_.abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789" for char in experiment_id):
            raise ValueError("experiment_id contains unsafe characters")
        self.directory = (log_root / experiment_id).resolve()
        if not self.directory.is_relative_to(log_root):
            raise ValueError("experiment log path escapes log root")
        self.directory.mkdir(parents=True, exist_ok=False)
        self.events_path = self.directory / "events.jsonl"
        payload = dict(metadata)
        payload["experiment_id"] = experiment_id
        payload["created_utc"] = datetime.now(timezone.utc).isoformat()
        self._atomic_json(self.directory / "metadata.json", payload)

    def append(self, event_type: str, monotonic_ns: int, payload: Mapping[str, object]) -> None:
        record = {
            "event_type": event_type,
            "monotonic_ns": monotonic_ns,
            "payload": dict(payload),
        }
        encoded = json.dumps(record, separators=(",", ":"), sort_keys=True) + "\n"
        with self.events_path.open("a", encoding="utf-8") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())

    def write_summary(self, summary: Mapping[str, object]) -> None:
        self._atomic_json(self.directory / "summary.json", dict(summary))

    @staticmethod
    def _atomic_json(path: Path, payload: Mapping[str, object]) -> None:
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)


def configuration_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

