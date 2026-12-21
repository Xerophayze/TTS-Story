"""External API policy and stable references for locally designed voices."""

import re
from pathlib import Path


DESIGNED_VOICE_PREFIX = "designed_"

_VOICE_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")


def voice_metadata(entry):
    metadata = entry.get("voice_design") if isinstance(entry, dict) else None
    if isinstance(metadata, dict) and metadata.get("engine") in ("qwen3_voice_design", "voxcpm_voice_design"):
        return metadata
    return None


def voice_status(entry):
    status = (voice_metadata(entry) or {}).get("approval_status")
    return status if status in ("approved", "rejected") else "pending"


def voice_id(value):
    value = str(value or "").removeprefix(DESIGNED_VOICE_PREFIX)
    return value if _VOICE_ID.fullmatch(value) else ""


def sample_file(root, entry):
    """Only serve a regular WAV within the application's voice prompt directory."""
    name = entry.get("file_name")
    if not isinstance(name, str) or not name or "/" in name or "\\" in name:
        return None
    try:
        directory = Path(root).resolve(strict=True)
        path = (directory / name).resolve(strict=True)
        return path if path.parent == directory and path.suffix.lower() == ".wav" and path.is_file() else None
    except (OSError, RuntimeError, ValueError):
        return None
