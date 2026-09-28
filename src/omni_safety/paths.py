from __future__ import annotations

import json
from pathlib import Path


class ProjectPaths:
    """Resolve artifact directories while preventing path escape."""

    def __init__(self, project_root: str | Path, config_path: str | Path = "config/paths.json"):
        self.root = Path(project_root).resolve()
        raw = json.loads(self._inside(config_path).read_text(encoding="utf-8"))
        if raw.get("schema_version") != 1:
            raise ValueError("unsupported path configuration schema")
        self._entries = {
            key: self._inside(value)
            for key, value in raw.items()
            if key != "schema_version"
        }

    def _inside(self, value: str | Path) -> Path:
        candidate = (self.root / value).resolve()
        if not candidate.is_relative_to(self.root):
            raise ValueError(f"path escapes project root: {value}")
        return candidate

    def __getitem__(self, name: str) -> Path:
        return self._entries[name]

    def create_all(self) -> None:
        for path in self._entries.values():
            path.mkdir(parents=True, exist_ok=True)

