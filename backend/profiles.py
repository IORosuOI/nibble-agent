"""User profiles: allergens, dislikes and likes. Stored in a JSON file for now."""
import json
from pathlib import Path

from pydantic import BaseModel

PROFILES_FILE = Path(__file__).with_name("profiles.json")


class Profile(BaseModel):
    id: str
    name: str
    allergens: list[str] = []  # EU allergen families, named as in Marius's taxonomy
    dislikes: list[str] = []
    likes: list[str] = []


def list_profiles() -> list[Profile]:
    return [Profile(**p) for p in json.loads(PROFILES_FILE.read_text(encoding="utf-8"))]


def load_profile(profile_id: str) -> Profile:
    for p in list_profiles():
        if p.id == profile_id:
            return p
    raise KeyError(f"No profile with id {profile_id!r}")


def save_profile(profile: Profile) -> None:
    """Add the profile, or replace the one with the same id."""
    profiles = [p for p in list_profiles() if p.id != profile.id] + [profile]
    PROFILES_FILE.write_text(json.dumps([p.model_dump() for p in profiles], indent=2, ensure_ascii=False) + "\n",
                             encoding="utf-8")
