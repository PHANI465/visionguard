from pathlib import Path

from backend.core.rules import RuleProfile


def load_builtin_profiles(rules_dir: Path | str) -> dict[str, RuleProfile]:
    profiles = {}
    for path in sorted(Path(rules_dir).glob("*.json")):
        profile = RuleProfile.model_validate_json(path.read_bytes())
        if profile.name != path.stem:
            raise ValueError(f"{path}: expected profile name {path.stem!r}, got {profile.name!r}")
        profiles[profile.name] = profile
    return profiles
