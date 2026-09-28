from __future__ import annotations

import os
import secrets
from pathlib import Path


def create_remote_shared_key(
    project_root: str | Path,
    destination: str | Path = "config/secrets/remote_perception.key",
) -> Path:
    """Create a 256-bit HMAC key inside the project without overwriting one."""

    root = Path(project_root).resolve()
    path = (root / destination).resolve()
    if not path.is_relative_to(root):
        raise ValueError("remote key path escapes project root")
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    descriptor = os.open(path, flags, 0o600)
    try:
        with os.fdopen(descriptor, "w", encoding="ascii") as output:
            output.write(secrets.token_hex(32) + "\n")
    except Exception:
        path.unlink(missing_ok=True)
        raise
    return path
