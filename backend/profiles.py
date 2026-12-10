"""User profiles: allergens, dislikes and likes.

profiles.json holds the demo profiles and is tracked in git. Profiles created or edited through the app are saved to
profiles.local.json, which is gitignored, so testing never changes a tracked file. A local profile with the same id
replaces the demo one."""
import json
from pathlib import Path

from pydantic import BaseModel

PROFILES_FILE = Path(__file__).with_name("profiles.json")
LOCAL_FILE = Path(__file__).with_name("profiles.local.json")


class Profile(BaseModel):
    id: str
    name: str
    allergens: list[str] = []  # EU allergen families, named as in Marius's taxonomy
    dislikes: list[str] = []
    likes: list[str] = []


def _read(path):
    return [Profile(**p) for p in json.loads(path.read_text(encoding="utf-8"))] if path.exists() else []


def list_profiles() -> list[Profile]:
    local = _read(LOCAL_FILE)
    local_ids = {p.id for p in local}
    return [p for p in _read(PROFILES_FILE) if p.id not in local_ids] + local


def load_profile(profile_id: str) -> Profile:
    for p in list_profiles():
        if p.id == profile_id:
            return p
    raise KeyError(f"No profile with id {profile_id!r}")


def save_profile(profile: Profile) -> None:
    """Add the profile to profiles.local.json, or replace the one with the same id."""
    profiles = [p for p in _read(LOCAL_FILE) if p.id != profile.id] + [profile]
    LOCAL_FILE.write_text(json.dumps([p.model_dump() for p in profiles], indent=2, ensure_ascii=False) + "\n",
                             encoding="utf-8")
