"""Standalone RGB image classification for human-reviewed security alerts."""

CLASSES = ("ordinary", "firearm_carrying", "aiming_like")

# V identifies the performer; P identifies camera position (dataset paper p. 4).
SUBJECT_SPLITS = {"V1": "train", "V3": "validation", "V2": "test", "V4": "test"}


def action_class(code: str) -> str | None:
    if code in {f"N{i}" for i in range(1, 13)}:
        return "ordinary"
    if code in {f"PCH{i}" for i in range(1, 8)} or code in {
        "PCW1", "PCW2", "PCW4", "PCW5", "PCW7", "PCW8", "PCW9"
    }:
        return "firearm_carrying"
    if code in {f"PAH{i}" for i in range(1, 9)} or code in {
        "PAW1", "PAW2", "PAW4", "PAW5", "PAW6", "PAW7", "PAW8"
    }:
        return "aiming_like"
    # PAH9 is reload, not an aiming or carrying label. Keep it out of training.
    return None
