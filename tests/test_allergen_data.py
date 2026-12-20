"""Fails when data/allergen_map.json (or the matcher) and the generated allergen data disagree (issue #42).

Fix a failure with:  python scripts/add_pool_fields.py
Takes a few minutes: it recomputes every recipe of the pool.
"""
import json
import unittest
from pathlib import Path

from recipe_eval.allergens import recipe_allergens

DATA = Path(__file__).resolve().parent.parent / "data"
POOL = DATA / "recipes_merged.jsonl"


@unittest.skipUnless(POOL.exists(), "data/recipes_merged.jsonl not present (python scripts/download_data.py)")
class TestAllergenData(unittest.TestCase):
    def test_pool_and_allergen_file_match_the_map(self):
        stored = json.loads((DATA / "recipe_allergens.json").read_text(encoding="utf8"))
        stale, unsafe, count = [], [], 0
        with open(POOL, encoding="utf8") as f:
            for line in f:
                r = json.loads(line)
                count += 1
                now = recipe_allergens(r["ingredients"], r["directions"])
                kept = stored.get(r["recipe_id"], {})
                if any(sorted(x.get(k, [])) != now[k] or k not in x for x in (r, kept) for k in ("allergens", "steps_only")) \
                        or r.get("allergen_status") != kept.get("allergen_status"):
                    stale.append(r["recipe_id"])
                if now["steps_only"] and r.get("allergen_status") != "unverified":
                    unsafe.append(r["recipe_id"])
        self.assertEqual(stale[:5], [], f"{len(stale)} recipes are out of date")
        self.assertEqual(unsafe[:5], [], f"{len(unsafe)} recipes with a steps-only allergen are marked verified")
        self.assertEqual(len(stored), count)


if __name__ == "__main__":
    unittest.main()
